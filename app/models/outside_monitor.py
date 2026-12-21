from __future__ import annotations

from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass
import math
import time

import cv2
import numpy as np

try:
    import torch
    import torchvision  # noqa: F401 - pre-import avoids lazy import-lock contention across worker threads
except ImportError:  # pragma: no cover
    torch = None

_INFERENCE_CTX = torch.inference_mode if torch is not None else nullcontext

from app.config import Settings
from app.core.state import OutsideState
from ultralytics import YOLO


VEHICLE_CLASS_IDS = {2, 3, 5, 7}
VRU_CLASS_IDS = {0, 1}
SIGNAL_CLASS_IDS = {9, 11}
ALL_OUTSIDE_CLASS_IDS = VEHICLE_CLASS_IDS | VRU_CLASS_IDS | SIGNAL_CLASS_IDS

CLASS_NAMES = {
    0: "Pedestrian",
    1: "Cyclist",
    2: "Car",
    3: "Bike",
    5: "Bus",
    7: "Truck",
    9: "Traffic Light",
    11: "Stop Sign",
}


@dataclass(slots=True)
class OutsideResult:
    state: OutsideState
    frame: np.ndarray


class OutsideMonitor:
    _accepts_draw_annotations = True
    _accepts_env_metrics = True

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model = None
        self.load_error = ""
        self._frame_index = 0
        self._track_memory: dict[int, dict[str, int]] = {}
        self._track_area_history: dict[int, deque[tuple[float, float]]] = {}
        self._track_area_ema: dict[int, float] = {}
        self._last_weather_condition: str = "Clear Daylight"
        self._last_lap_var: float = 120.0
        window = max(settings.outside_smoothing_window, 1)
        self._vehicle_count_history: deque[int] = deque(maxlen=window)
        self._close_count_history: deque[int] = deque(maxlen=window)
        self._proximity_history: deque[float] = deque(maxlen=window)
        self._lane_offset_history: deque[float] = deque(maxlen=window)
        self._long_lane_offset_history: deque[float] = deque(maxlen=60)
        self._lane_corridor_ema: tuple[float, float, float, float] | None = None
        self._last_overlay: dict | None = None
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        try:
            self.model = YOLO(settings.yolo_model)
        except Exception as exc:
            self.load_error = str(exc)

    def reset(self) -> None:
        self._frame_index = 0
        self._track_memory.clear()
        self._track_area_history.clear()
        self._track_area_ema.clear()
        self._last_weather_condition = "Clear Daylight"
        self._last_lap_var = 120.0
        self._vehicle_count_history.clear()
        self._close_count_history.clear()
        self._proximity_history.clear()
        self._lane_offset_history.clear()
        self._long_lane_offset_history.clear()
        self._last_overlay = None
        self._lane_corridor_ema = None
        if self.model is not None:
            predictor = getattr(self.model, "predictor", None)
            trackers = getattr(predictor, "trackers", None) if predictor is not None else None
            if isinstance(trackers, list):
                for trk in trackers:
                    if hasattr(trk, "reset"):
                        try:
                            trk.reset()
                        except Exception:
                            pass

    @staticmethod
    def _mean_int(values: deque[int]) -> int:
        if not values:
            return 0
        return int(round(sum(values) / len(values)))

    @staticmethod
    def _mean_float(values: deque[float]) -> float:
        if not values:
            return 0.0
        return sum(values) / len(values)

    def _compute_approach_rate(self, track_id: int, area: float, timestamp: float) -> float:
        """Relative box-area growth per second; not a speed or calibrated TTC."""
        history = self._track_area_history.setdefault(track_id, deque(maxlen=5))
        if history and (timestamp <= history[-1][0] or timestamp - history[-1][0] > 2.0):
            history.clear()
        history.append((timestamp, area))
        if len(history) < 3:
            return 0.0
        initial_time, initial_area = history[0]
        elapsed = timestamp - initial_time
        if initial_area <= 1e-5 or elapsed < 0.05:
            return 0.0
        return round((area - initial_area) / initial_area / elapsed, 3)

    def _detect_lanes(
        self, frame: np.ndarray, gray: np.ndarray | None = None
    ) -> tuple[bool, str, float, tuple | None]:
        if not self.settings.lane_detection_enabled:
            return False, "Disabled", 0.0, None

        height, width = frame.shape[:2]
        roi_y = min(max(int(height * 0.52), 0), max(height - 32, 0))
        strip = frame[roi_y:, :]
        strip_h = max(height - roi_y, 1)

        if width > 480:
            target_w = 480
            scale_x = target_w / float(width)
            target_h = max(int(round(strip_h * scale_x)), 32)
            scale_y = target_h / float(strip_h)
            proc = cv2.resize(strip, (target_w, target_h), interpolation=cv2.INTER_AREA)
            proc_gray = cv2.cvtColor(proc, cv2.COLOR_BGR2GRAY)
            blur_ksize = (3, 3)
        else:
            target_w = width
            target_h = strip_h
            scale_x = 1.0
            scale_y = 1.0
            proc = strip
            if gray is not None and gray.shape[:2] == (height, width):
                proc_gray = gray[roi_y:, :]
            else:
                proc_gray = cv2.cvtColor(proc, cv2.COLOR_BGR2GRAY)
            blur_ksize = (5, 5)

        roi_top_y = max(0, int(round((int(height * 0.58) - roi_y) * scale_y)))
        roi_vertices = np.array(
            [
                [
                    (int(target_w * 0.08), target_h),
                    (int(target_w * 0.40), roi_top_y),
                    (int(target_w * 0.60), roi_top_y),
                    (int(target_w * 0.92), target_h),
                ]
            ],
            dtype=np.int32,
        )

        clahe = getattr(self, "_clahe", None) or cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(proc_gray)
        blur = cv2.GaussianBlur(enhanced, blur_ksize, 0)
        edges = cv2.Canny(blur, 45, 135)

        hls = cv2.cvtColor(proc, cv2.COLOR_BGR2HLS)
        white_mask = (hls[:, :, 1] >= 195) & (hls[:, :, 2] <= 75)
        yellow_mask = (hls[:, :, 0] >= 14) & (hls[:, :, 0] <= 36) & (hls[:, :, 2] >= 75) & (hls[:, :, 1] >= 75)
        color_edges = cv2.Canny(((white_mask | yellow_mask).astype(np.uint8) * 255), 50, 150)
        edges = cv2.bitwise_or(edges, color_edges)

        mask = np.zeros_like(edges)
        cv2.fillPoly(mask, roi_vertices, 255)
        masked_edges = cv2.bitwise_and(edges, mask)

        min_len = max(14, int(round(35 * scale_x)))
        max_gap = max(10, int(round(25 * scale_x)))
        hough_thresh = max(20, int(round(32 * min(1.0, scale_x * 1.35))))
        lines = cv2.HoughLinesP(
            masked_edges,
            1,
            np.pi / 180,
            threshold=hough_thresh,
            minLineLength=min_len,
            maxLineGap=max_gap,
        )

        if lines is None:
            return False, "Unmarked", 0.0, None

        left_pts = []
        right_pts = []
        mid_x = width // 2

        for line in lines:
            lx1, ly1, lx2, ly2 = line[0]
            x1 = int(round(lx1 / scale_x))
            y1 = roi_y + int(round(ly1 / scale_y))
            x2 = int(round(lx2 / scale_x))
            y2 = roi_y + int(round(ly2 / scale_y))
            dx = x2 - x1
            dy = y2 - y1
            if abs(dx) < 1e-5:
                continue
            slope = dy / dx
            angle = math.atan2(abs(dy), abs(dx)) * 180.0 / math.pi
            if 22 <= angle <= 82:
                if slope > 0 and (x1 < mid_x or x2 < mid_x + 50):
                    left_pts.extend([(x1, y1), (x2, y2)])
                elif slope < 0 and (x1 > mid_x - 50 or x2 > mid_x):
                    right_pts.extend([(x1, y1), (x2, y2)])

        if not left_pts and not right_pts:
            return False, "Unmarked", 0.0, None

        y_bottom = height
        y_top = int(height * 0.65)

        if len(left_pts) >= 2:
            vx, vy, x0, y0 = cv2.fitLine(np.array(left_pts), cv2.DIST_L2, 0, 0.01, 0.01)
            vx, vy, x0, y0 = float(vx), float(vy), float(x0), float(y0)
            if abs(vy) > 1e-5:
                left_bottom_x = int(x0 + (y_bottom - y0) * (vx / vy))
                left_top_x = int(x0 + (y_top - y0) * (vx / vy))
            else:
                left_bottom_x = int(width * 0.20)
                left_top_x = int(width * 0.42)
        else:
            left_bottom_x = int(width * 0.20)
            left_top_x = int(width * 0.42)

        if len(right_pts) >= 2:
            vx, vy, x0, y0 = cv2.fitLine(np.array(right_pts), cv2.DIST_L2, 0, 0.01, 0.01)
            vx, vy, x0, y0 = float(vx), float(vy), float(x0), float(y0)
            if abs(vy) > 1e-5:
                right_bottom_x = int(x0 + (y_bottom - y0) * (vx / vy))
                right_top_x = int(x0 + (y_top - y0) * (vx / vy))
            else:
                right_bottom_x = int(width * 0.80)
                right_top_x = int(width * 0.58)
        else:
            right_bottom_x = int(width * 0.80)
            right_top_x = int(width * 0.58)

        has_both = len(left_pts) >= 2 and len(right_pts) >= 2
        if has_both:
            prev_ema = getattr(self, "_lane_corridor_ema", None)
            if prev_ema is not None:
                a = 0.35
                left_bottom_x = int(a * left_bottom_x + (1 - a) * prev_ema[0])
                left_top_x = int(a * left_top_x + (1 - a) * prev_ema[1])
                right_bottom_x = int(a * right_bottom_x + (1 - a) * prev_ema[2])
                right_top_x = int(a * right_top_x + (1 - a) * prev_ema[3])
            self._lane_corridor_ema = (float(left_bottom_x), float(left_top_x), float(right_bottom_x), float(right_top_x))

        corridor = (
            (left_bottom_x, y_bottom),
            (left_top_x, y_top),
            (right_top_x, y_top),
            (right_bottom_x, y_bottom),
        )

        lane_center_x = (left_bottom_x + right_bottom_x) / 2.0
        ego_center_x = width / 2.0
        deviation = (ego_center_x - lane_center_x) / width
        thresh = self.settings.lane_drift_threshold
        if has_both:
            if deviation > thresh:
                status = "Drifting Right"
            elif deviation < -thresh:
                status = "Drifting Left"
            else:
                status = "Centered"
        else:
            status = "Tracking"

        return True, status, round(deviation, 3), corridor

    def _update_track_streak(self, track_id: int) -> int:
        entry = self._track_memory.get(track_id, {"streak": 0, "last_seen": -99})
        if entry["last_seen"] == self._frame_index - 1:
            entry["streak"] += 1
        else:
            entry["streak"] = 1
        entry["last_seen"] = self._frame_index
        self._track_memory[track_id] = entry
        return entry["streak"]

    def _prune_tracks(self) -> None:
        stale_ids = [
            track_id
            for track_id, entry in self._track_memory.items()
            if self._frame_index - entry["last_seen"] > 10
        ]
        for track_id in stale_ids:
            self._track_memory.pop(track_id, None)
            self._track_area_history.pop(track_id, None)
            self._track_area_ema.pop(track_id, None)

    def annotate_cached(self, frame: np.ndarray) -> np.ndarray:
        annotated = frame.copy()
        overlay = getattr(self, "_last_overlay", None)
        if overlay is not None:
            self._draw_overlay(annotated, overlay)
        return annotated

    @staticmethod
    def _draw_overlay(annotated: np.ndarray, overlay: dict) -> None:
        height, width = annotated.shape[:2]
        close_zone = overlay["close_zone"]
        cv2.rectangle(annotated, (close_zone[0], close_zone[1]), (close_zone[2], close_zone[3]), (255, 215, 0), 2)
        cv2.putText(
            annotated,
            "Front Risk Zone",
            (close_zone[0], max(close_zone[1] - 12, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 215, 0),
            2,
        )

        for x1, y1, x2, y2, color, thickness, caption, center in overlay.get("items", ()):
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)
            if center is not None:
                cv2.circle(annotated, center, 4, color, -1)
            cv2.putText(
                annotated,
                caption,
                (x1, max(y1 - 8, 18)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55 if center is None else 0.58,
                color,
                2,
            )

        corridor = overlay.get("corridor")
        lane_status = overlay.get("lane_status", "Unmarked")
        if corridor is not None:
            cor_top = max(0, min(height - 1, min(p[1] for p in corridor)))
            cor_bot = max(cor_top + 1, min(height, max(p[1] for p in corridor)))
            strip_overlay = annotated[cor_top:cor_bot, :].copy()
            shifted_poly = np.array([(px, py - cor_top) for px, py in corridor], dtype=np.int32)
            corridor_color = (0, 200, 100) if lane_status == "Centered" else (0, 80, 255)
            cv2.fillPoly(strip_overlay, [shifted_poly], corridor_color)
            cv2.addWeighted(strip_overlay, 0.25, annotated[cor_top:cor_bot, :], 0.75, 0, annotated[cor_top:cor_bot, :])
            border_color = (0, 255, 128) if lane_status == "Centered" else (0, 120, 255)
            cv2.line(annotated, corridor[0], corridor[1], border_color, 2)
            cv2.line(annotated, corridor[3], corridor[2], border_color, 2)

        hud_h = min(62, height)
        hud_overlay = annotated[:hud_h, :].copy()
        cv2.rectangle(hud_overlay, (0, 0), (width, hud_h), (14, 20, 32), -1)
        cv2.addWeighted(hud_overlay, 0.72, annotated[:hud_h, :], 0.28, 0, annotated[:hud_h, :])
        cv2.putText(annotated, overlay["top_line"], (16, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (248, 250, 252), 2)
        cv2.putText(annotated, overlay["sub_line"], (16, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.50, overlay["lane_color"], 1)

        alert_y = 92
        for alert_msg in overlay.get("alerts", ()):
            cv2.putText(annotated, alert_msg, (16, alert_y), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (0, 0, 255), 2)
            alert_y += 28

    def analyze(
        self,
        frame: np.ndarray,
        timestamp: float | None = None,
        draw_annotations: bool = True,
        env_metrics: tuple[float, float] | None = None,
    ) -> OutsideResult:
        timestamp = time.monotonic() if timestamp is None else timestamp
        annotated = frame.copy() if draw_annotations else frame
        height, width = frame.shape[:2]
        self._frame_index += 1

        if self.model is None:
            if draw_annotations:
                cv2.putText(
                    annotated,
                    "YOLO weights unavailable",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 140, 255),
                    2,
                )
            note = "Vehicle detector not ready"
            if self.load_error:
                note = f"Vehicle detector load failed: {self.load_error[:80]}"
            state = OutsideState(
                available=False,
                vehicle_count=0,
                pedestrian_count=0,
                cyclist_count=0,
                vru_risk=False,
                tracked_count=0,
                close_vehicle=False,
                ttc_seconds=None,
                ttc_warning=False,
                traffic_signal="NONE",
                stop_sign_detected=False,
                weather_condition="Clear Daylight",
                traffic_level="Unknown",
                confidence_note=note,
            )
            return OutsideResult(state=state, frame=annotated)

        # Environmental Visibility & Weather Assessment: reuse precomputed feed-health luminance/sharpness when supplied
        if self.settings.weather_analysis_enabled:
            if env_metrics is not None:
                mean_lum, lap_var = float(env_metrics[0]), float(env_metrics[1])
                recompute_weather = True
            else:
                recompute_weather = (self._frame_index == 1) or (self._frame_index % 15 == 0)
                if recompute_weather:
                    gray_env = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    mean_lum = float(np.mean(gray_env[::4, ::4]))
                    lap_var = float(cv2.Laplacian(gray_env[::2, ::2], cv2.CV_64F).var())
                else:
                    lap_var = getattr(self, "_last_lap_var", 120.0)
            if recompute_weather:
                if mean_lum < 42.0:
                    weather_condition = "Night / Low Light"
                elif lap_var < 52.0 and mean_lum < 160.0:
                    weather_condition = "Fog / Low Visibility"
                elif mean_lum > 225.0:
                    weather_condition = "High Sun Glare"
                else:
                    weather_condition = "Clear Daylight"
                self._last_weather_condition = weather_condition
                self._last_lap_var = lap_var
            else:
                weather_condition = getattr(self, "_last_weather_condition", "Clear Daylight")
        else:
            lap_var = 120.0
            weather_condition = "Clear Daylight"

        classes_to_track = list(ALL_OUTSIDE_CLASS_IDS) if (self.settings.vru_detection_enabled or self.settings.traffic_signals_enabled) else list(VEHICLE_CLASS_IDS)
        with _INFERENCE_CTX():
            inference = self.model.track(
                source=frame,
                conf=self.settings.yolo_confidence,
                iou=self.settings.yolo_iou,
                imgsz=self.settings.yolo_imgsz,
                tracker=self.settings.yolo_tracker,
                persist=True,
                device=self.settings.yolo_device,
                half=self.settings.yolo_half and self.settings.yolo_device != "cpu",
                verbose=False,
                classes=classes_to_track,
            )

        result = inference[0]
        boxes = result.boxes

        close_zone = (
            int(width * 0.30),
            int(height * 0.42),
            int(width * 0.70),
            int(height * 0.98),
        )
        draw_items: list[tuple[int, int, int, int, tuple[int, int, int], int, str, tuple[int, int] | None]] = []

        active_ids: set[int] = set()
        close_vehicle = False
        close_vehicle_count = 0
        rapid_approach = False
        max_approach_rate = 0.0
        class_counts: dict[str, int] = {}
        proximity_score = 0.0
        pedestrian_count = 0
        cyclist_count = 0
        vru_risk = False
        traffic_signal = "NONE"
        stop_sign_detected = False
        vru_trajectory_intersect = False

        edge_margin_x = int(width * self.settings.edge_ignore_ratio)
        edge_margin_y = int(height * self.settings.edge_ignore_ratio)
        frame_area = max(width * height, 1)

        if boxes is not None and len(boxes) > 0:
            track_ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(boxes)
            class_ids = boxes.cls.int().cpu().tolist() if boxes.cls is not None else [0] * len(boxes)
            confidences = boxes.conf.cpu().tolist() if boxes.conf is not None else [0.0] * len(boxes)
            xyxy_values = boxes.xyxy.int().cpu().tolist() if boxes.xyxy is not None else []

            for track_id, cls_id, confidence, (x1, y1, x2, y2) in zip(track_ids, class_ids, confidences, xyxy_values):
                box_area = max((x2 - x1), 0) * max((y2 - y1), 0)
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                # Vulnerable Road Users (Pedestrians & Cyclists)
                if cls_id in VRU_CLASS_IDS:
                    if box_area < 350:
                        continue
                    if cls_id == 0:
                        pedestrian_count += 1
                        label = "Pedestrian"
                    else:
                        cyclist_count += 1
                        label = "Cyclist"
                    in_close_corridor = (close_zone[0] - 50 <= cx <= close_zone[2] + 50) and (cy >= int(height * 0.40))
                    if in_close_corridor:
                        vru_risk = True
                        vru_trajectory_intersect = True
                    vru_color = (0, 0, 255) if in_close_corridor else (255, 0, 255)
                    draw_items.append((x1, y1, x2, y2, vru_color, 2, f"{label} {confidence:.2f}", None))
                    continue

                # Traffic Signals & Stop Signs
                if cls_id in SIGNAL_CLASS_IDS:
                    if cls_id == 9:
                        tx1, ty1, tx2, ty2 = max(x1, 0), max(y1, 0), min(x2, width), min(y2, height)
                        light_crop = frame[ty1:ty2, tx1:tx2]
                        detected_sig = "UNKNOWN"
                        if light_crop.size > 20:
                            hsv = cv2.cvtColor(light_crop, cv2.COLOR_BGR2HSV)
                            lh, lw = light_crop.shape[:2]
                            sat_val = (hsv[:, :, 1] > 75) & (hsv[:, :, 2] > 110)
                            mask_r = ((hsv[:, :, 0] < 10) | (hsv[:, :, 0] > 165)) & sat_val
                            mask_g = (hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 88) & sat_val
                            mask_y = (hsv[:, :, 0] >= 15) & (hsv[:, :, 0] <= 32) & sat_val
                            if lh >= lw and lh >= 12:
                                r_zone = mask_r[: max(int(lh * 0.45), 1), :]
                                y_zone = mask_y[int(lh * 0.28): max(int(lh * 0.72), 1), :]
                                g_zone = mask_g[int(lh * 0.55):, :]
                                r_cnt = int(np.sum(r_zone)) * 2 + int(np.sum(mask_r))
                                y_cnt = int(np.sum(y_zone)) * 2 + int(np.sum(mask_y))
                                g_cnt = int(np.sum(g_zone)) * 2 + int(np.sum(mask_g))
                            else:
                                r_cnt, g_cnt, y_cnt = int(np.sum(mask_r)), int(np.sum(mask_g)), int(np.sum(mask_y))
                            if r_cnt > 12 and r_cnt >= g_cnt and r_cnt >= y_cnt:
                                detected_sig = "RED"
                            elif g_cnt > 12 and g_cnt >= r_cnt and g_cnt >= y_cnt:
                                detected_sig = "GREEN"
                            elif y_cnt > 10:
                                detected_sig = "YELLOW"
                        if detected_sig == "RED" or (detected_sig != "UNKNOWN" and traffic_signal == "NONE"):
                            traffic_signal = detected_sig
                        sig_color = (0, 0, 255) if detected_sig == "RED" else ((0, 255, 0) if detected_sig == "GREEN" else (0, 255, 255))
                        draw_items.append((x1, y1, x2, y2, sig_color, 2, f"Signal: {detected_sig}", None))
                    elif cls_id == 11:
                        stop_sign_detected = True
                        draw_items.append((x1, y1, x2, y2, (0, 0, 255), 2, "STOP SIGN", None))
                    continue

                if cls_id not in VEHICLE_CLASS_IDS:
                    continue

                frame_area = max(width * height, 1)
                min_box_area = min(self.settings.min_vehicle_box_area, max(250, int(frame_area * 0.0006)))
                if box_area < min_box_area:
                    continue

                area_ratio = box_area / frame_area
                touches_edge = (
                    x1 <= edge_margin_x
                    or x2 >= width - edge_margin_x
                    or y1 <= edge_margin_y
                )
                if touches_edge and area_ratio < 0.03 and confidence < self.settings.yolo_confidence + 0.12:
                    continue

                streak = 1
                if track_id is not None:
                    streak = self._update_track_streak(track_id)

                confirmed = (
                    streak >= self.settings.min_track_confirmations
                    or confidence >= self.settings.yolo_confidence + 0.16
                    or area_ratio >= 0.045
                )
                if not confirmed:
                    continue

                active_ids.add(track_id if track_id is not None else -(len(active_ids) + 1))
                in_zone = close_zone[0] <= cx <= close_zone[2] and close_zone[1] <= cy <= close_zone[3]
                label = CLASS_NAMES.get(cls_id, "Vehicle")
                class_counts[label] = class_counts.get(label, 0) + 1
                proximity_score = max(proximity_score, area_ratio)
                bottom_anchor = y2 >= int(height * 0.62)
                close_candidate = in_zone and (
                    area_ratio >= self.settings.min_close_box_area_ratio or bottom_anchor
                )
                if close_candidate:
                    close_vehicle = True
                    close_vehicle_count += 1

                approach_rate = 0.0
                if track_id is not None:
                    prev_area_ema = self._track_area_ema.get(track_id)
                    smoothed_ratio = area_ratio if prev_area_ema is None else (0.55 * area_ratio + 0.45 * prev_area_ema)
                    self._track_area_ema[track_id] = smoothed_ratio
                    approach_rate = self._compute_approach_rate(track_id, smoothed_ratio, timestamp)

                is_rapid_approach = in_zone and approach_rate >= self.settings.rapid_approach_threshold
                if is_rapid_approach:
                    rapid_approach = True
                    max_approach_rate = max(max_approach_rate, approach_rate)

                color = (0, 0, 255) if (close_candidate or is_rapid_approach) else (0, 200, 0)
                id_text = f"#{track_id}" if track_id is not None else "#?"
                if is_rapid_approach:
                    caption = f"{label} {id_text} GROWING (+{int(approach_rate*100)}%/s)"
                else:
                    caption = f"{label} {id_text} {confidence:.2f}"
                draw_items.append((x1, y1, x2, y2, color, 3 if is_rapid_approach else 2, caption, (cx, cy)))

        self._prune_tracks()
        vehicle_count_now = len(active_ids)
        self._vehicle_count_history.append(vehicle_count_now)
        self._close_count_history.append(close_vehicle_count)
        self._proximity_history.append(proximity_score)

        stable_vehicle_count = self._mean_int(self._vehicle_count_history)
        stable_close_count = self._mean_int(self._close_count_history)
        stable_proximity = self._mean_float(self._proximity_history)
        close_vehicle = stable_close_count > 0

        # Lane Detection on cropped lower road ROI; record offset only when both lane boundaries hold
        lane_detected, lane_status, lane_offset, corridor = self._detect_lanes(frame)
        if lane_detected and lane_status in {"Centered", "Drifting Left", "Drifting Right"}:
            self._lane_offset_history.append(lane_offset)
            self._long_lane_offset_history.append(lane_offset)
        stable_lane_offset = self._mean_float(self._lane_offset_history) if lane_detected else 0.0

        sudden_lane_change = False
        weaving_detected = False
        if lane_detected and lane_status in {"Centered", "Drifting Left", "Drifting Right"} and len(self._long_lane_offset_history) >= 12:
            recent_delta = abs(self._long_lane_offset_history[-1] - self._long_lane_offset_history[-10])
            if recent_delta >= 0.14:
                sudden_lane_change = True

            offsets = list(self._long_lane_offset_history)[-30:]
            if len(offsets) >= 12:
                smoothed = [sum(offsets[max(0, i - 2): i + 1]) / (i - max(0, i - 2) + 1) for i in range(len(offsets))]
                diffs = [smoothed[i] - smoothed[i - 1] for i in range(1, len(smoothed))]
                sign_reversals = sum(1 for i in range(1, len(diffs)) if (diffs[i] * diffs[i - 1] < -1e-4 and abs(diffs[i]) > 0.025))
                spread = max(smoothed) - min(smoothed)
                if sign_reversals >= 4 and spread >= 0.09 and max(abs(x) for x in smoothed) > 0.055:
                    weaving_detected = True

        if weaving_detected:
            lane_status = "Repeated Weaving"
        elif sudden_lane_change:
            lane_status = "Sudden Lane Change"

        # Monocular bounding boxes do not establish absolute speed or calibrated TTC.
        relative_speed_estimate = "Unavailable (uncalibrated)"
        speed_estimate_label = "Unavailable (uncalibrated)"
        estimated_speed_kmh = None
        speed_limit_kmh = None
        overspeed_detected = False
        speed_status = "UNAVAILABLE"
        ttc_seconds = None  # Unknown, not zero or safe.
        ttc_warning = False

        # Aggressive driving risk calculation (P2-FR08)
        agg_score = 0
        if weaving_detected:
            agg_score += 35
        if sudden_lane_change:
            agg_score += 30
        if close_vehicle:
            agg_score += 25
        if rapid_approach:
            agg_score += 25
        aggressive_driving_score = min(agg_score, 100)
        aggressive_driving_detected = aggressive_driving_score >= 50

        if stable_vehicle_count >= 8:
            traffic_level = "High"
        elif stable_vehicle_count >= 4:
            traffic_level = "Medium"
        elif stable_vehicle_count > 0:
            traffic_level = "Low"
        else:
            traffic_level = "Clear"

        class_summary = " | ".join(
            f"{label}:{count}" for label, count in sorted(class_counts.items(), key=lambda item: item[0])
        ) or "No vehicles"

        top_line = f"Traffic: {traffic_level} ({stable_vehicle_count} veh, {stable_close_count} close) | Env: {weather_condition}"
        lane_color = (0, 255, 128) if lane_status == "Centered" else ((0, 120, 255) if ("Drift" in lane_status or "Weaving" in lane_status or "Sudden" in lane_status) else (203, 213, 225))
        sub_line = (
            f"Lane: {lane_status} ({stable_lane_offset:+.2f}) | Agg: {aggressive_driving_score}/100 | "
            f"VRU: {pedestrian_count}P/{cyclist_count}C"
        )
        alerts: list[str] = []
        if vru_risk:
            alerts.append("VRU ALERT: Pedestrian/Bike Ahead")
        if rapid_approach:
            alerts.append(f"RAPID APPROACH: +{int(max_approach_rate * 100)}%/s")
        if stop_sign_detected or traffic_signal == "RED":
            alerts.append("STOP SIGN" if stop_sign_detected else "RED SIGNAL")

        self._last_overlay = {
            "close_zone": close_zone,
            "items": draw_items,
            "corridor": corridor,
            "lane_status": lane_status,
            "top_line": top_line,
            "sub_line": sub_line,
            "lane_color": lane_color,
            "alerts": alerts,
        }
        if draw_annotations:
            self._draw_overlay(annotated, self._last_overlay)

        state = OutsideState(
            available=True,
            vehicle_count=stable_vehicle_count,
            pedestrian_count=pedestrian_count,
            cyclist_count=cyclist_count,
            vru_risk=vru_risk,
            tracked_count=vehicle_count_now,
            close_vehicle=close_vehicle,
            close_vehicle_count=stable_close_count,
            proximity_score=round(stable_proximity, 3),
            class_counts=class_counts,
            traffic_level=traffic_level,
            lane_detected=lane_detected,
            lane_status=lane_status,
            lane_offset=round(stable_lane_offset, 3),
            sudden_lane_change=sudden_lane_change,
            weaving_detected=weaving_detected,
            rapid_approach=rapid_approach,
            approach_rate=round(max_approach_rate, 3),
            ttc_seconds=ttc_seconds,
            ttc_warning=ttc_warning,
            relative_speed_estimate=relative_speed_estimate,
            speed_estimate_label=speed_estimate_label,
            estimated_speed_kmh=estimated_speed_kmh,
            speed_limit_kmh=speed_limit_kmh,
            overspeed_detected=overspeed_detected,
            speed_status=speed_status,
            traffic_signal=traffic_signal,
            stop_sign_detected=stop_sign_detected,
            weather_condition=weather_condition,
            aggressive_driving_score=aggressive_driving_score,
            aggressive_driving_detected=aggressive_driving_detected,
            vru_trajectory_intersect=vru_trajectory_intersect,
            traffic_light_color=traffic_signal,
            environmental_quality_score=min(max(round(lap_var / 120.0, 2), 0.1), 1.0),
            confidence_note=f"{class_summary} | Lane {lane_status} | {weather_condition}",
        )
        return OutsideResult(state=state, frame=annotated)

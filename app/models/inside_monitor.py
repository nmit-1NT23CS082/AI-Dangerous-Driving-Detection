from __future__ import annotations

from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass
import math
from math import dist
import os
import time
from pathlib import Path

import cv2

try:
    import torch
    import torchvision  # noqa: F401 - pre-import avoids lazy import-lock contention across worker threads
except ImportError:  # pragma: no cover
    torch = None

_INFERENCE_CTX = torch.inference_mode if torch is not None else nullcontext

# Quiet MediaPipe / TensorFlow Lite runtime noise in the terminal.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel", "2")
if "YOLO_CONFIG_DIR" not in os.environ:
    _default_yolo_dir = Path("data/ultralytics")
    try:
        _default_yolo_dir.mkdir(parents=True, exist_ok=True)
        os.environ["YOLO_CONFIG_DIR"] = str(_default_yolo_dir.resolve())
    except Exception:
        _tmp_yolo = Path("/tmp/ultralytics")
        _tmp_yolo.mkdir(parents=True, exist_ok=True)
        os.environ["YOLO_CONFIG_DIR"] = str(_tmp_yolo)

import mediapipe as mp
import numpy as np
from ultralytics import YOLO

from app.config import Settings
from app.core.state import InsideState


LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH = [78, 81, 13, 308, 311, 14, 82, 87, 312, 317]
NOSE_TIP = 1
FOREHEAD = 10
LEFT_CHEEK = 234
RIGHT_CHEEK = 454
CHIN = 152
PHONE_CLASS_ID = 67
BOTTLE_CLASS_ID = 39
CUP_CLASS_ID = 41


@dataclass(slots=True)
class InsideResult:
    state: InsideState
    frame: np.ndarray


class InsideMonitor:
    _accepts_draw_annotations = True

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._frame_index = 0
        self._drowsy_counter = 0
        self._yawn_counter = 0
        self._distraction_counter = 0
        self._phone_counter = 0
        self._phone_started_at: float | None = None
        self._phone_last_at: float | None = None
        self._last_phone_detected = False
        self._last_phone_confidence = 0.0
        self._last_phone_box: tuple[int, int, int, int] | None = None
        self._last_drinking_detected = False
        self._last_drinking_box: tuple[int, int, int, int] | None = None
        self._drinking_counter = 0
        self._microsleep_counter = 0
        self._seatbelt_counter = 0
        self._seatbelt_off_counter = 0
        self._last_seatbelt_detected = False
        self._last_seatbelt_status = "Unknown"
        self._last_seatbelt_line: tuple[int, int, int, int] | None = None
        self._last_torso_box: tuple[int, int, int, int] | None = None
        self._last_overlay: dict | None = None
        window = max(settings.inside_smoothing_window, 1)
        self._ear_history: deque[float] = deque(maxlen=window)
        self._mar_history: deque[float] = deque(maxlen=window)
        self._head_offset_history: deque[float] = deque(maxlen=window)
        self._perclos_history: deque[float] = deque(maxlen=90)
        self._ear_baseline: float | None = None
        self._mar_baseline: float | None = None
        self._head_baseline: float | None = None
        self._pitch_offset: float = 0.0
        self._yaw_offset: float = 0.0
        self._calibration_samples: list[tuple[float, float, float, float, float]] = []
        self._calibration_target: int = 0
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self._face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._hands = None
        try:
            self._hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=2,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        except Exception:
            self._hands = None
        self._phone_detector = None
        self._phone_load_error = ""
        try:
            self._phone_detector = YOLO(settings.inside_phone_model)
        except Exception as exc:
            self._phone_load_error = str(exc)

    def start_calibration(self, frames: int = 20) -> None:
        self._calibration_samples.clear()
        self._calibration_target = max(int(frames), 5)

    def reset(self) -> None:
        self._calibration_samples.clear()
        self._calibration_target = 0
        self._frame_index = 0
        self._drowsy_counter = 0
        self._yawn_counter = 0
        self._distraction_counter = 0
        self._phone_counter = 0
        self._phone_started_at = None
        self._phone_last_at = None
        self._last_phone_detected = False
        self._last_phone_confidence = 0.0
        self._last_phone_box = None
        self._last_drinking_detected = False
        self._last_drinking_box = None
        self._drinking_counter = 0
        self._microsleep_counter = 0
        self._seatbelt_counter = 0
        self._seatbelt_off_counter = 0
        self._last_seatbelt_detected = False
        self._last_seatbelt_status = "Unknown"
        self._last_seatbelt_line = None
        self._last_torso_box = None
        self._last_overlay = None
        self._ear_history.clear()
        self._mar_history.clear()
        self._head_offset_history.clear()
        self._perclos_history.clear()
        self._ear_baseline = None
        self._mar_baseline = None
        self._head_baseline = None
        self._pitch_offset = 0.0
        self._yaw_offset = 0.0

    @staticmethod
    def _eye_aspect_ratio(points: list[tuple[int, int]]) -> float:
        p1, p2, p3, p4, p5, p6 = points
        vertical_1 = dist(p2, p6)
        vertical_2 = dist(p3, p5)
        horizontal = max(dist(p1, p4), 1e-6)
        return (vertical_1 + vertical_2) / (2.0 * horizontal)

    @staticmethod
    def _mouth_aspect_ratio(points: list[tuple[int, int]]) -> float:
        left_corner, upper_1, top_center, right_corner, upper_2, lower_center, upper_3, lower_1, upper_4, lower_2 = points
        vertical_1 = dist(top_center, lower_center)
        vertical_2 = dist(upper_1, lower_1)
        vertical_3 = dist(upper_2, lower_2)
        vertical_4 = dist(upper_3, upper_4)
        horizontal = max(dist(left_corner, right_corner), 1e-6)
        return (vertical_1 + vertical_2 + vertical_3 + vertical_4) / (4.0 * horizontal)

    @staticmethod
    def _extract_points(landmarks, indices: list[int], width: int, height: int) -> list[tuple[int, int]]:
        return [
            (int(landmarks[idx].x * width), int(landmarks[idx].y * height))
            for idx in indices
        ]

    @staticmethod
    def _average_point(points: list[tuple[int, int]]) -> tuple[int, int]:
        count = max(len(points), 1)
        return (sum(point[0] for point in points) // count, sum(point[1] for point in points) // count)

    @staticmethod
    def _eye_width(points: list[tuple[int, int]]) -> float:
        return max(dist(points[0], points[3]), 1e-6)

    @staticmethod
    def _mean(values: deque[float]) -> float:
        if not values:
            return 0.0
        return sum(values) / len(values)

    @staticmethod
    def _ema(current: float | None, value: float, alpha: float) -> float:
        if current is None:
            return value
        return current + alpha * (value - current)

    @staticmethod
    def _classify_head_pose_direction(
        nose: tuple[int, int],
        chin_y: int,
        forehead_y: int,
        left_cheek: tuple[int, int],
        right_cheek: tuple[int, int],
        reliable_face: bool,
    ) -> str:
        if not reliable_face:
            return "Unavailable"

        face_width = max(abs(right_cheek[0] - left_cheek[0]), 1)
        mid_cheek_x = (left_cheek[0] + right_cheek[0]) / 2.0
        yaw_ratio = (nose[0] - mid_cheek_x) / face_width

        nose_to_chin = abs(chin_y - nose[1])
        forehead_to_nose = max(abs(nose[1] - forehead_y), 1)
        pitch_down_ratio = nose_to_chin / forehead_to_nose

        if pitch_down_ratio < 0.65:
            return "Down"
        if yaw_ratio > 0.13:
            return "Right"
        elif yaw_ratio < -0.13:
            return "Left"
        return "Forward"

    def _apply_clahe_if_needed(self, frame: np.ndarray) -> np.ndarray:
        """Enhances low-light or uneven cabin illumination using CLAHE on luminance."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if float(np.mean(gray[::4, ::4])) < 75.0:
            ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
            y, cr, cb = cv2.split(ycrcb)
            clahe = getattr(self, "_clahe", None) or cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            y_enh = clahe.apply(y)
            return cv2.cvtColor(cv2.merge([y_enh, cr, cb]), cv2.COLOR_YCrCb2BGR)
        return frame

    @staticmethod
    def _compute_solve_pnp_head_pose(
        landmarks, width: int, height: int
    ) -> tuple[float, float, float, str]:
        """
        3D Perspective-n-Point (solvePnP) head pose estimation.
        Uses OpenCV camera-space axes (Y-down, Z-into-head) so frontal poses
        stay centered near (0, 0, 0) instead of flipping ±180 deg.
        Returns: (pitch_deg, yaw_deg, roll_deg, direction)
        """
        model_points = np.array(
            [
                (0.0, 0.0, 0.0),          # Nose tip
                (0.0, 330.0, 65.0),       # Chin
                (-225.0, -170.0, 135.0),  # Left eye outer corner
                (225.0, -170.0, 135.0),   # Right eye outer corner
                (-150.0, 150.0, 125.0),   # Left mouth corner
                (150.0, 150.0, 125.0),    # Right mouth corner
            ],
            dtype=np.float64,
        )
        image_points = np.array(
            [
                (landmarks[1].x * width, landmarks[1].y * height),
                (landmarks[152].x * width, landmarks[152].y * height),
                (landmarks[33].x * width, landmarks[33].y * height),
                (landmarks[263].x * width, landmarks[263].y * height),
                (landmarks[61].x * width, landmarks[61].y * height),
                (landmarks[291].x * width, landmarks[291].y * height),
            ],
            dtype=np.float64,
        )
        focal_length = float(width)
        center = (width / 2.0, height / 2.0)
        camera_matrix = np.array(
            [
                [focal_length, 0.0, center[0]],
                [0.0, focal_length, center[1]],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)
        success, rvec, tvec = cv2.solvePnP(
            model_points, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not success or float(tvec[2][0]) <= 0.0:
            return 0.0, 0.0, 0.0, "Forward"

        rmat, _ = cv2.Rodrigues(rvec)
        angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
        # Convert to human convention:
        # pitch > 0 = Up, pitch < 0 = Down; yaw > 0 = Right, yaw < 0 = Left
        pitch = -float(angles[0])
        yaw = -float(angles[1])
        roll = float(angles[2])

        # Guard against ±180° Euler branch discontinuities on extreme poses
        if abs(pitch) > 90.0 or abs(roll) > 90.0:
            return 0.0, 0.0, 0.0, "Forward"

        if pitch < -14.0:
            direction = "Down"
        elif pitch > 18.0:
            direction = "Up"
        elif yaw > 20.0:
            direction = "Right"
        elif yaw < -20.0:
            direction = "Left"
        else:
            direction = "Forward"

        return round(pitch, 1), round(yaw, 1), round(roll, 1), direction

    def _push_smoothed_metrics(self, ear: float, mar: float, head_offset: float) -> tuple[float, float, float]:
        self._ear_history.append(ear)
        self._mar_history.append(mar)
        self._head_offset_history.append(head_offset)
        return (
            self._mean(self._ear_history),
            self._mean(self._mar_history),
            self._mean(self._head_offset_history),
        )

    def _dynamic_thresholds(
        self,
        smoothed_ear: float,
        smoothed_mar: float,
        smoothed_head_offset: float,
        pose_balance: float,
        reliable_face: bool,
    ) -> tuple[float, float, float]:
        stable_face = reliable_face and smoothed_ear > self.settings.ear_threshold * 0.92
        stable_yawn = smoothed_mar < self.settings.yawn_mar_threshold * 1.05
        stable_attention = smoothed_head_offset < (
            self.settings.head_offset_threshold
            + (1.0 - pose_balance) * self.settings.pose_head_offset_bonus
        ) * 1.1

        if stable_face and stable_yawn and stable_attention:
            alpha = self.settings.baseline_update_rate
            self._ear_baseline = self._ema(self._ear_baseline, smoothed_ear, alpha)
            self._mar_baseline = self._ema(self._mar_baseline, smoothed_mar, alpha)
            self._head_baseline = self._ema(self._head_baseline, smoothed_head_offset, alpha)

        ear_baseline = self._ear_baseline if self._ear_baseline is not None else max(smoothed_ear, self.settings.ear_threshold)
        mar_baseline = self._mar_baseline if self._mar_baseline is not None else min(smoothed_mar, self.settings.yawn_mar_threshold)
        head_baseline = self._head_baseline if self._head_baseline is not None else min(smoothed_head_offset, self.settings.head_offset_threshold)

        ear_threshold = min(self.settings.ear_threshold, ear_baseline * self.settings.ear_dynamic_ratio)
        ear_threshold = max(ear_threshold, 0.12)

        mar_threshold = max(self.settings.yawn_mar_threshold, mar_baseline * self.settings.mar_dynamic_ratio)
        head_threshold = max(
            self.settings.head_offset_threshold + (1.0 - pose_balance) * self.settings.pose_head_offset_bonus,
            head_baseline + self.settings.head_dynamic_margin,
        )
        return ear_threshold, mar_threshold, head_threshold

    def _decay_counters(self, amount: int = 1) -> None:
        self._drowsy_counter = max(self._drowsy_counter - amount, 0)
        self._yawn_counter = max(self._yawn_counter - amount, 0)
        self._distraction_counter = max(self._distraction_counter - amount, 0)
        self._phone_counter = max(self._phone_counter - amount, 0)

    @staticmethod
    def _compute_eye_gaze(
        face_landmarks,
        head_pose_direction: str,
    ) -> tuple[str, float]:
        avg_ratio = 0.5
        if len(face_landmarks) > 473:
            l_outer = face_landmarks[33].x
            l_inner = face_landmarks[133].x
            l_iris = face_landmarks[468].x
            r_inner = face_landmarks[362].x
            r_outer = face_landmarks[263].x
            r_iris = face_landmarks[473].x
            l_span = abs(l_inner - l_outer)
            r_span = abs(r_outer - r_inner)
            if l_span > 1e-4 and r_span > 1e-4:
                l_ratio = (l_iris - min(l_outer, l_inner)) / l_span
                r_ratio = (r_iris - min(r_inner, r_outer)) / r_span
                avg_ratio = float((l_ratio + r_ratio) / 2.0)
                if avg_ratio < 0.36:
                    return "Left", round(avg_ratio, 3)
                elif avg_ratio > 0.64:
                    return "Right", round(avg_ratio, 3)
        if head_pose_direction in {"Left", "Right"}:
            return head_pose_direction, round(avg_ratio, 3)
        return "Forward", round(avg_ratio, 3)

    @staticmethod
    def _compute_stress_level(
        face_landmarks,
        width: int,
        height: int,
        face_width: int,
    ) -> str:
        brow_l = face_landmarks[55]
        brow_r = face_landmarks[285]
        brow_dist = math.hypot((brow_r.x - brow_l.x) * width, (brow_r.y - brow_l.y) * height)
        brow_ratio = brow_dist / max(face_width, 1)
        if brow_ratio < 0.22:
            return "Agitated"
        elif brow_ratio < 0.28:
            return "Elevated"
        return "Normal"

    def _hand_near_ear_or_mouth(
        self,
        rgb_roi: np.ndarray,
        roi_origin: tuple[int, int],
        left_cheek: tuple[int, int],
        right_cheek: tuple[int, int],
        nose: tuple[int, int],
        face_width: float,
    ) -> bool:
        hands = getattr(self, "_hands", None)
        if hands is None or rgb_roi.size == 0:
            return False
        rh, rw = rgb_roi.shape[:2]
        infer_roi = rgb_roi
        if rw > 256:
            scaled_h = max(2, int(round(rh * (256.0 / float(rw)))))
            infer_roi = cv2.resize(rgb_roi, (256, scaled_h), interpolation=cv2.INTER_AREA)
        res = hands.process(infer_roi)
        if not res.multi_hand_landmarks:
            return False
        ox, oy = roi_origin
        thresh = max(face_width * 0.65, 24.0)
        for hand_lm in res.multi_hand_landmarks:
            for idx in (0, 5, 8, 9, 12):
                pt = hand_lm.landmark[idx]
                gx = ox + pt.x * rw
                gy = oy + pt.y * rh
                if (
                    math.hypot(gx - left_cheek[0], gy - left_cheek[1]) <= thresh
                    or math.hypot(gx - right_cheek[0], gy - right_cheek[1]) <= thresh
                    or math.hypot(gx - nose[0], gy - nose[1]) <= thresh * 0.85
                ):
                    return True
        return False

    def _detect_phone(
        self,
        frame: np.ndarray,
        face_box: tuple[int, int, int, int],
        *,
        hand_near_face: bool = False,
    ) -> tuple[bool, float, tuple[int, int, int, int] | None, bool, tuple[int, int, int, int] | None]:
        if self._phone_detector is None:
            return False, 0.0, None, False, None

        x1, y1, x2, y2 = face_box
        height, width = frame.shape[:2]
        face_width = max(x2 - x1, 1)
        face_height = max(y2 - y1, 1)
        expanded_left = max(0, int(x1 - face_width * 0.95))
        expanded_right = min(width, int(x2 + face_width * 0.95))
        expanded_top = max(0, int(y1 - face_height * 0.25))
        expanded_bottom = min(height, int(y2 + face_height * 1.85))

        classes_to_detect = [PHONE_CLASS_ID]
        if self.settings.drinking_detection_enabled:
            classes_to_detect.extend([BOTTLE_CLASS_ID, CUP_CLASS_ID])

        roi_w = expanded_right - expanded_left
        roi_h = expanded_bottom - expanded_top
        use_crop = roi_w >= 64 and roi_h >= 64
        infer_src = frame[expanded_top:expanded_bottom, expanded_left:expanded_right] if use_crop else frame
        ox, oy = (expanded_left, expanded_top) if use_crop else (0, 0)
        infer_conf = max(self.settings.inside_phone_confidence - 0.06, 0.12) if hand_near_face else self.settings.inside_phone_confidence

        with _INFERENCE_CTX():
            inference = self._phone_detector.predict(
                source=infer_src,
                conf=infer_conf,
                iou=self.settings.yolo_iou,
                imgsz=min(self.settings.inside_phone_imgsz, 416) if use_crop else self.settings.inside_phone_imgsz,
                device=self.settings.yolo_device,
                half=self.settings.yolo_half and self.settings.yolo_device != "cpu",
                verbose=False,
                classes=classes_to_detect,
            )
        if not inference:
            return False, 0.0, None, False, None

        boxes = inference[0].boxes
        if boxes is None or len(boxes) == 0:
            return False, 0.0, None, False, None

        confidences = boxes.conf.cpu().tolist() if boxes.conf is not None else [0.0] * len(boxes)
        xyxy_values = boxes.xyxy.int().cpu().tolist() if boxes.xyxy is not None else []
        class_ids = boxes.cls.int().cpu().tolist() if boxes.cls is not None else [PHONE_CLASS_ID] * len(boxes)

        best_confidence = 0.0
        best_box = None
        best_drink_box = None
        for confidence, cls_id, (bx1, by1, bx2, by2) in zip(confidences, class_ids, xyxy_values):
            gx1, gy1, gx2, gy2 = bx1 + ox, by1 + oy, bx2 + ox, by2 + oy
            box_area = max((gx2 - gx1), 0) * max((gy2 - gy1), 0)
            if box_area < self.settings.inside_phone_min_box_area:
                continue

            cx = (gx1 + gx2) // 2
            cy = (gy1 + gy2) // 2
            center_in_driver_zone = (
                expanded_left <= cx <= expanded_right
                and expanded_top <= cy <= expanded_bottom
            )
            if not center_in_driver_zone:
                continue

            if cls_id == PHONE_CLASS_ID:
                eff_conf = min(0.99, confidence + (0.08 if hand_near_face else 0.0))
                if eff_conf > best_confidence:
                    best_confidence = eff_conf
                    best_box = (gx1, gy1, gx2, gy2)
            elif cls_id in {BOTTLE_CLASS_ID, CUP_CLASS_ID} and confidence >= self.settings.inside_phone_confidence:
                best_drink_box = (gx1, gy1, gx2, gy2)

        return (
            best_box is not None,
            best_confidence,
            best_box,
            best_drink_box is not None,
            best_drink_box,
        )

    @staticmethod
    def _evaluate_line_strap(
        gray: np.ndarray,
        p1: tuple[int, int],
        p2: tuple[int, int],
        strap_width: int = 16,
    ) -> tuple[float, float]:
        x1, y1 = p1
        x2, y2 = p2
        dx = x2 - x1
        dy = y2 - y1
        length = math.hypot(dx, dy)
        if length < 35:
            return 0.0, 0.0

        nx = -dy / length
        ny = dx / length

        num_samples = int(length / 4)
        if num_samples < 6:
            return 0.0, 0.0

        center_vals: list[float] = []
        side_vals: list[float] = []
        h, w = gray.shape

        for i in range(num_samples):
            t = i / max(num_samples - 1, 1)
            cx = int(x1 + t * dx)
            cy = int(y1 + t * dy)

            lx = int(cx + nx * strap_width)
            ly = int(cy + ny * strap_width)
            rx = int(cx - nx * strap_width)
            ry = int(cy - ny * strap_width)

            if 0 <= cy < h and 0 <= cx < w and 0 <= ly < h and 0 <= lx < w and 0 <= ry < h and 0 <= rx < w:
                c = float(gray[cy, cx])
                s = (float(gray[ly, lx]) + float(gray[ry, rx])) / 2.0
                center_vals.append(c)
                side_vals.append(s)

        if len(center_vals) < 6:
            return 0.0, 0.0

        contrast = float(np.mean(side_vals) - np.mean(center_vals))
        contrast_ratio = float(np.mean([abs(s - c) >= 12.0 for c, s in zip(center_vals, side_vals)]))
        return contrast, contrast_ratio

    def _detect_seatbelt(
        self,
        frame: np.ndarray,
        face_box: tuple[int, int, int, int],
        chin_y: int | None = None,
    ) -> tuple[bool, str, tuple[int, int, int, int] | None, tuple[int, int, int, int]]:
        if not self.settings.seatbelt_detection_enabled:
            return False, "Disabled", None, (0, 0, 0, 0)

        x1, y1, x2, y2 = face_box
        height, width = frame.shape[:2]
        face_width = max(x2 - x1, 1)
        face_height = max(y2 - y1, 1)
        face_center_x = (x1 + x2) // 2
        effective_chin_y = chin_y if chin_y is not None else y2

        torso_top = min(effective_chin_y + int(face_height * 0.15), height - 1)
        torso_bottom = min(effective_chin_y + int(face_height * 2.3), height - 1)
        torso_left = max(0, face_center_x - int(face_width * 1.05))
        torso_right = min(width - 1, face_center_x + int(face_width * 1.05))
        torso_box = (torso_left, torso_top, torso_right, torso_bottom)

        rh = torso_bottom - torso_top
        rw = torso_right - torso_left
        if rh < 50 or rw < 50:
            return False, "Unknown", None, torso_box

        torso_roi = frame[torso_top:torso_bottom, torso_left:torso_right]
        # Downscale oversized torso ROIs (e.g. from 4K frames) so bilateralFilter stays real-time
        roi_scale = min(1.0, 240.0 / max(rh, rw))
        if roi_scale < 0.99:
            scaled_w = max(int(rw * roi_scale), 50)
            scaled_h = max(int(rh * roi_scale), 50)
            proc_roi = cv2.resize(torso_roi, (scaled_w, scaled_h))
        else:
            roi_scale = 1.0
            scaled_w, scaled_h = rw, rh
            proc_roi = torso_roi

        gray = cv2.cvtColor(proc_roi, cv2.COLOR_BGR2GRAY)
        blurred = cv2.bilateralFilter(gray, 7, 50, 50)
        clahe = getattr(self, "_clahe", None) or cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(blurred)
        edges = cv2.Canny(enhanced, 50, 150)

        min_len = max(int(scaled_h * 0.35), 35)
        max_gap = max(int(scaled_h * 0.12), 12)
        lines = cv2.HoughLinesP(
            edges,
            1,
            np.pi / 180,
            threshold=35,
            minLineLength=min_len,
            maxLineGap=max_gap,
        )

        detected_now = False
        best_line = None

        if lines is not None:
            candidates = []
            min_angle = max(self.settings.seatbelt_min_angle, 28.0)
            max_angle = min(self.settings.seatbelt_max_angle, 68.0)
            strap_w = max(int(face_width * roi_scale * 0.05), 8)

            for line in lines:
                lx1, ly1, lx2, ly2 = line[0]
                dx = lx2 - lx1
                dy = ly2 - ly1
                length = math.hypot(dx, dy)
                angle = abs(math.atan2(dy, dx) * 180.0 / math.pi)

                if min_angle <= angle <= max_angle:
                    top_y = min(ly1, ly2)
                    bot_y = max(ly1, ly2)
                    v_span = bot_y - top_y
                    if v_span >= scaled_h * 0.28 and top_y <= scaled_h * 0.45 and bot_y >= scaled_h * 0.50:
                        mid_x = (lx1 + lx2) / 2.0
                        if scaled_w * 0.15 <= mid_x <= scaled_w * 0.85:
                            inv_scale = 1.0 / roi_scale
                            gx1, gy1 = int(lx1 * inv_scale) + torso_left, int(ly1 * inv_scale) + torso_top
                            gx2, gy2 = int(lx2 * inv_scale) + torso_left, int(ly2 * inv_scale) + torso_top
                            contrast, contrast_ratio = self._evaluate_line_strap(
                                gray, (lx1, ly1), (lx2, ly2), strap_width=strap_w
                            )
                            if contrast_ratio >= 0.40 or abs(contrast) >= 14.0:
                                candidates.append({
                                    "len": length * inv_scale,
                                    "slope": dy / (dx if dx != 0 else 1e-5),
                                    "contrast": contrast,
                                    "ratio": contrast_ratio,
                                    "global_line": (gx1, gy1, gx2, gy2),
                                })

            for group in ([c for c in candidates if c["slope"] > 0], [c for c in candidates if c["slope"] < 0]):
                if len(group) >= 2 or (len(group) == 1 and group[0]["len"] >= rh * 0.50):
                    detected_now = True
                    group_best = max(group, key=lambda c: c["len"])
                    best_line = group_best["global_line"]
                    break

        status = "Fastened" if detected_now else ("Unknown" if float(np.mean(gray)) < 55.0 else "Unfastened")
        return detected_now, status, best_line, torso_box

    @staticmethod
    def _eyes_visibly_occluded(
        gray_frame: np.ndarray,
        left_eye_points: list[tuple[int, int]],
        right_eye_points: list[tuple[int, int]],
    ) -> bool:
        """Detect solid black occlusions or opaque dark sunglasses where FaceMesh hallucinates open landmarks."""
        h, w = gray_frame.shape[:2]
        eye_stats: list[tuple[float, float]] = []
        for pts in (left_eye_points, right_eye_points):
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            ew = max(max(xs) - min(xs), 6)
            pad_x = max(int(ew * 0.25), 3)
            pad_y = max(int(ew * 0.35), 4)
            ex1 = max(0, min(xs) - pad_x)
            ex2 = min(w, max(xs) + pad_x)
            ey1 = max(0, min(ys) - pad_y)
            ey2 = min(h, max(ys) + pad_y)
            if ex2 - ex1 < 4 or ey2 - ey1 < 4:
                continue
            patch = gray_frame[ey1:ey2, ex1:ex2]
            eye_stats.append((float(np.mean(patch)), float(np.std(patch))))
        if len(eye_stats) < 2:
            return False
        (l_mean, l_std), (r_mean, r_std) = eye_stats[0], eye_stats[1]
        if any(m < 24.0 and s < 5.0 for m, s in eye_stats):
            return True
        if l_std < 7.5 and r_std < 7.5 and max(l_mean, r_mean) < 48.0:
            return True
        return False

    def _phone_duration(self, detected: bool, timestamp: float) -> float:
        # Do not bridge dropped frames, seeks, camera interruptions or source changes.
        if not detected:
            self._phone_started_at = self._phone_last_at = None
            return 0.0
        if self._phone_last_at is None or timestamp < self._phone_last_at or timestamp - self._phone_last_at > 3.0:
            self._phone_started_at = timestamp
        self._phone_last_at = timestamp
        return round(max(0.0, timestamp - self._phone_started_at), 2)

    def annotate_cached(self, frame: np.ndarray) -> np.ndarray:
        annotated = frame.copy()
        overlay = getattr(self, "_last_overlay", None)
        if overlay is not None:
            self._draw_overlay(annotated, overlay)
        return annotated

    @staticmethod
    def _draw_overlay(annotated: np.ndarray, overlay: dict) -> None:
        height, width = annotated.shape[:2]
        if overlay.get("no_face"):
            cv2.putText(
                annotated,
                "No driver face detected",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
            )
            return

        color = overlay["color"]
        x1, y1, x2, y2 = overlay["face_box"]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        phone_box = overlay.get("phone_box")
        if phone_box is not None and overlay.get("phone_detected"):
            px1, py1, px2, py2 = phone_box
            cv2.rectangle(annotated, (px1, py1), (px2, py2), (180, 0, 255), 2)
            cv2.putText(
                annotated,
                f"Phone {overlay['phone_conf']:.2f}",
                (px1, max(py1 - 8, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (180, 0, 255),
                2,
            )

        for point in overlay["eye_points"]:
            cv2.circle(annotated, point, 2, (255, 255, 0), -1)
        for point in overlay["mouth_points"]:
            cv2.circle(annotated, point, 2, (255, 140, 0), -1)
        nose = overlay["nose"]
        cv2.circle(annotated, nose, 3, (255, 255, 255), -1)
        cv2.line(annotated, overlay["gaze_center"], nose, (255, 255, 255), 2)

        if overlay.get("seatbelt_enabled"):
            seatbelt_line = overlay.get("seatbelt_line")
            torso_box = overlay.get("torso_box")
            if overlay.get("seatbelt_detected") and seatbelt_line is not None:
                sx1, sy1, sx2, sy2 = seatbelt_line
                cv2.line(annotated, (sx1, sy1), (sx2, sy2), (0, 255, 128), 3)
            elif not overlay.get("seatbelt_detected") and torso_box is not None:
                tx1, ty1, tx2, ty2 = torso_box
                cv2.rectangle(annotated, (tx1, ty1), (tx2, ty2), (0, 0, 255), 2)

        hud_h = min(62, height)
        hud_overlay = annotated[:hud_h, :].copy()
        cv2.rectangle(hud_overlay, (0, 0), (width, hud_h), (14, 20, 32), -1)
        cv2.addWeighted(hud_overlay, 0.72, annotated[:hud_h, :], 0.28, 0, annotated[:hud_h, :])
        cv2.putText(annotated, f"Driver: {overlay['status']}", (16, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2)
        cv2.putText(annotated, overlay["summary_line"], (16, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (226, 232, 240), 1)

    def analyze(
        self,
        frame: np.ndarray,
        timestamp: float | None = None,
        draw_annotations: bool = True,
    ) -> InsideResult:
        timestamp = time.monotonic() if timestamp is None else timestamp
        self._frame_index += 1
        enhanced_frame = self._apply_clahe_if_needed(frame)
        annotated = frame.copy() if draw_annotations else frame
        height, width = frame.shape[:2]
        mesh_bgr = enhanced_frame
        if width > 512:
            scaled_h = max(2, int(round(height * (512.0 / float(width)))))
            mesh_bgr = cv2.resize(enhanced_frame, (512, scaled_h), interpolation=cv2.INTER_AREA)
        mesh_rgb = cv2.cvtColor(mesh_bgr, cv2.COLOR_BGR2RGB)
        results = self._face_mesh.process(mesh_rgb)

        if not results.multi_face_landmarks:
            self._phone_duration(False, timestamp)
            self._decay_counters(amount=2)
            self._perclos_history.append(0.0)
            self._last_overlay = {"no_face": True}
            state = InsideState(
                available=True,
                face_detected=False,
                status="No Face",
                ear=0.0,
                mar=0.0,
                perclos=0.0,
                attention_score=0.0,
                head_pose_direction="Unavailable",
                eye_gaze_direction="Unavailable",
                phone_detected=False,
                phone_confidence=0.0,
                phone_duration_sec=0.0,
                drinking_detected=False,
                secondary_distraction="None",
                yawning=False,
                distracted=False,
                microsleep_detected=False,
                head_nod_detected=False,
                stress_level="Unknown",
                seatbelt_detected=False,
                seatbelt_status="Unknown",
                drowsy_frames=0,
                yawn_frames=0,
                distraction_frames=0,
                confidence_note="Face not detected",
            )
            if draw_annotations:
                self._draw_overlay(annotated, self._last_overlay)
            return InsideResult(state=state, frame=annotated)

        face_landmarks = results.multi_face_landmarks[0].landmark
        left_eye_points = self._extract_points(face_landmarks, LEFT_EYE, width, height)
        right_eye_points = self._extract_points(face_landmarks, RIGHT_EYE, width, height)
        mouth_points = self._extract_points(face_landmarks, MOUTH, width, height)

        ear_left = self._eye_aspect_ratio(left_eye_points)
        ear_right = self._eye_aspect_ratio(right_eye_points)
        left_eye_width = self._eye_width(left_eye_points)
        right_eye_width = self._eye_width(right_eye_points)
        dominant_eye_weight = min(max(self.settings.dominant_eye_weight, 0.5), 0.9)
        if left_eye_width >= right_eye_width:
            pose_weighted_ear = ear_left * dominant_eye_weight + ear_right * (1.0 - dominant_eye_weight)
        else:
            pose_weighted_ear = ear_right * dominant_eye_weight + ear_left * (1.0 - dominant_eye_weight)
        ear = pose_weighted_ear
        mar = self._mouth_aspect_ratio(mouth_points)

        nose = (
            int(face_landmarks[NOSE_TIP].x * width),
            int(face_landmarks[NOSE_TIP].y * height),
        )
        left_cheek = (
            int(face_landmarks[LEFT_CHEEK].x * width),
            int(face_landmarks[LEFT_CHEEK].y * height),
        )
        right_cheek = (
            int(face_landmarks[RIGHT_CHEEK].x * width),
            int(face_landmarks[RIGHT_CHEEK].y * height),
        )
        face_width = max(abs(right_cheek[0] - left_cheek[0]), 1)
        face_center_x = (left_cheek[0] + right_cheek[0]) / 2.0
        head_offset = abs(nose[0] - face_center_x) / face_width
        smoothed_ear, smoothed_mar, smoothed_head_offset = self._push_smoothed_metrics(ear, mar, head_offset)

        xs = [int(pt.x * width) for pt in face_landmarks]
        ys = [int(pt.y * height) for pt in face_landmarks]
        x1, y1 = max(min(xs), 0), max(min(ys), 0)
        x2, y2 = min(max(xs), width - 1), min(max(ys), height - 1)
        chin_y = int(face_landmarks[CHIN].y * height)
        forehead_y = int(face_landmarks[FOREHEAD].y * height)
        face_height = max(y2 - y1, 1)
        face_width_ratio = face_width / max(width, 1)
        face_height_ratio = face_height / max(height, 1)
        eye_symmetry = abs(ear_left - ear_right) / max(smoothed_ear, 1e-6)
        pose_balance = min(left_eye_width, right_eye_width) / max(left_eye_width, right_eye_width, 1e-6)
        moderate_pose = pose_balance >= self.settings.extreme_pose_balance_threshold
        face_quality = min(
            face_width_ratio / max(self.settings.face_min_width_ratio, 1e-6),
            face_height_ratio / max(self.settings.face_min_height_ratio, 1e-6),
            1.0,
        )
        symmetry_limit = 0.65 + max(0.0, (self.settings.pose_balance_threshold - pose_balance)) * 0.9
        reliable_face = face_quality >= 0.65 and moderate_pose and eye_symmetry <= symmetry_limit

        raw_pitch_deg, raw_yaw_deg, roll_deg, pnp_dir = self._compute_solve_pnp_head_pose(
            face_landmarks, width, height
        )

        if self._calibration_target > 0 and reliable_face and smoothed_ear >= max(self.settings.ear_threshold * 0.85, 0.16):
            self._calibration_samples.append((smoothed_ear, smoothed_mar, smoothed_head_offset, raw_pitch_deg, raw_yaw_deg))
            if len(self._calibration_samples) >= self._calibration_target:
                arr = np.mean(np.array(self._calibration_samples), axis=0)
                self._ear_baseline = float(arr[0])
                self._mar_baseline = float(arr[1])
                self._head_baseline = float(arr[2])
                self._pitch_offset = float(arr[3])
                self._yaw_offset = float(arr[4])
                self._calibration_target = 0
                self._calibration_samples.clear()

        pitch_deg = round(raw_pitch_deg - getattr(self, "_pitch_offset", 0.0), 1)
        yaw_deg = round(raw_yaw_deg - getattr(self, "_yaw_offset", 0.0), 1)
        if abs(pitch_deg) > 90.0:
            pitch_deg = raw_pitch_deg
        if pitch_deg < -14.0:
            pnp_dir = "Down"
        elif pitch_deg > 18.0:
            pnp_dir = "Up"
        elif yaw_deg > 20.0:
            pnp_dir = "Right"
        elif yaw_deg < -20.0:
            pnp_dir = "Left"
        else:
            pnp_dir = "Forward"

        heuristic_dir = self._classify_head_pose_direction(
            nose=nose,
            chin_y=chin_y,
            forehead_y=forehead_y,
            left_cheek=left_cheek,
            right_cheek=right_cheek,
            reliable_face=reliable_face,
        )
        head_pose_direction = pnp_dir if (reliable_face and pnp_dir != "Forward") else (pnp_dir if self._pitch_offset or self._yaw_offset else heuristic_dir)

        ear_threshold, mar_threshold, head_threshold = self._dynamic_thresholds(
            smoothed_ear,
            smoothed_mar,
            smoothed_head_offset,
            pose_balance,
            reliable_face,
        )

        gray_eyes = cv2.cvtColor(enhanced_frame, cv2.COLOR_BGR2GRAY)
        eye_occluded = self._eyes_visibly_occluded(gray_eyes, left_eye_points, right_eye_points)

        is_closed = 1.0 if (not eye_occluded and smoothed_ear < ear_threshold) else 0.0
        self._perclos_history.append(is_closed)
        perclos = (sum(self._perclos_history) / len(self._perclos_history)) * 100.0 if self._perclos_history else 0.0

        relative_head_offset = max(smoothed_head_offset - (self._head_baseline or 0.0), 0.0)
        head_margin = max(head_threshold - (self._head_baseline or 0.0), 1e-6)
        attention_score = max(0.0, 1.0 - min(relative_head_offset / head_margin, 1.0))

        if not reliable_face or eye_occluded:
            self._decay_counters(amount=2)
        elif smoothed_ear < ear_threshold:
            self._drowsy_counter += 1
        else:
            self._drowsy_counter = max(self._drowsy_counter - 2, 0)

        if reliable_face and smoothed_mar > mar_threshold:
            self._yawn_counter += 1
        else:
            self._yawn_counter = max(self._yawn_counter - 1, 0)

        if reliable_face and smoothed_head_offset > head_threshold:
            self._distraction_counter += 1
        else:
            self._distraction_counter = max(self._distraction_counter - 2, 0)

        phone_detected = False
        phone_confidence = 0.0
        phone_box = None
        drinking_detected = False
        drink_box = None
        if reliable_face and self._phone_detector is not None:
            if self._frame_index % max(self.settings.inside_phone_detection_interval, 1) == 0 or self._last_phone_box is None:
                rx1 = max(0, int(x1 - face_width * 0.95))
                rx2 = min(width, int(x2 + face_width * 0.95))
                ry1 = max(0, int(y1 - face_height * 0.25))
                ry2 = min(height, int(y2 + face_height * 1.85))
                hand_roi_bgr = enhanced_frame[ry1:ry2, rx1:rx2]
                hand_roi_rgb = cv2.cvtColor(hand_roi_bgr, cv2.COLOR_BGR2RGB) if hand_roi_bgr.size > 0 else hand_roi_bgr
                hand_near = self._hand_near_ear_or_mouth(
                    hand_roi_rgb,
                    (rx1, ry1),
                    left_cheek,
                    right_cheek,
                    nose,
                    face_width,
                )
                phone_detected_now, phone_confidence_now, detected_box, drink_detected_now, detected_drink_box = self._detect_phone(
                    frame,
                    (x1, y1, x2, y2),
                    hand_near_face=hand_near,
                )
                self._last_phone_detected = phone_detected_now
                self._last_phone_confidence = phone_confidence_now
                self._last_phone_box = detected_box
                self._last_drinking_detected = drink_detected_now
                self._last_drinking_box = detected_drink_box

            phone_detected = self._last_phone_detected
            phone_confidence = self._last_phone_confidence
            phone_box = self._last_phone_box
            drink_box = self._last_drinking_box

            if phone_detected:
                self._phone_counter += 1
            else:
                self._phone_counter = max(self._phone_counter - 1, 0)

            if self._last_drinking_detected:
                self._drinking_counter += 1
            else:
                self._drinking_counter = max(self._drinking_counter - 1, 0)
        else:
            self._phone_counter = max(self._phone_counter - 2, 0)
            self._drinking_counter = max(self._drinking_counter - 2, 0)
            if not reliable_face:
                self._last_phone_box = None
                self._last_phone_detected = False
                self._last_phone_confidence = 0.0
                self._last_drinking_detected = False
                self._last_drinking_box = None

        phone_detected = reliable_face and self._phone_counter >= self.settings.phone_consec_frames
        phone_confidence = phone_confidence if phone_detected else 0.0
        phone_duration_sec = self._phone_duration(phone_detected, timestamp)

        drinking_detected = self._drinking_counter >= 3
        secondary_distraction = "Drinking / Bottle" if drinking_detected else "None"

        eye_gaze_direction, iris_gaze_ratio = self._compute_eye_gaze(face_landmarks, head_pose_direction)
        stress_level = self._compute_stress_level(face_landmarks, width, height, face_width)

        head_nod_detected = reliable_face and head_pose_direction == "Down"
        microsleep_detected = False
        if reliable_face and self.settings.microsleep_detection_enabled:
            if (smoothed_ear < ear_threshold or is_closed == 1.0) and head_nod_detected and self._drowsy_counter >= 6:
                self._microsleep_counter += 1
                if self._microsleep_counter >= 3:
                    microsleep_detected = True
            else:
                self._microsleep_counter = max(self._microsleep_counter - 1, 0)

        yawning = self._yawn_counter >= self.settings.yawn_consec_frames
        distracted = self._distraction_counter >= self.settings.distraction_consec_frames or (
            reliable_face and head_pose_direction in {"Left", "Right", "Down"}
        )
        perclos_window_ready = len(self._perclos_history) >= max(self.settings.drowsy_consec_frames + 10, 25)
        drowsy = self._drowsy_counter >= self.settings.drowsy_consec_frames or (perclos_window_ready and perclos >= 25.0)

        seatbelt_detected = False
        seatbelt_status = "Unknown"
        seatbelt_line = None
        torso_box = None
        if reliable_face and self.settings.seatbelt_detection_enabled:
            if self._frame_index <= 1 or self._frame_index % 4 == 1 or self._last_torso_box is None:
                sb_detected, sb_raw_status, sb_line, sb_torso = self._detect_seatbelt(frame, (x1, y1, x2, y2), chin_y=chin_y)
                self._last_torso_box = sb_torso
                if sb_raw_status == "Unknown":
                    self._last_seatbelt_detected = False
                    self._last_seatbelt_status = "Unknown"
                else:
                    if sb_detected:
                        self._seatbelt_counter += 1
                        self._seatbelt_off_counter = max(self._seatbelt_off_counter - 1, 0)
                        self._last_seatbelt_line = sb_line
                    else:
                        self._seatbelt_off_counter += 1
                        self._seatbelt_counter = max(self._seatbelt_counter - 1, 0)

                    if self._seatbelt_counter >= self.settings.seatbelt_consec_frames:
                        self._last_seatbelt_detected = True
                        self._last_seatbelt_status = "Fastened"
                    elif self._seatbelt_off_counter >= self.settings.seatbelt_consec_frames:
                        self._last_seatbelt_detected = False
                        self._last_seatbelt_status = "Unfastened"

            torso_box = self._last_torso_box
            seatbelt_detected = self._last_seatbelt_detected
            seatbelt_status = getattr(self, "_last_seatbelt_status", "Fastened" if seatbelt_detected else "Unfastened")
            seatbelt_line = self._last_seatbelt_line if seatbelt_detected else None
        else:
            self._last_torso_box = None
            seatbelt_detected = False
            seatbelt_status = "Unknown"

        if not reliable_face:
            status = "Monitoring"
            color = (255, 191, 0)
            if face_quality < 0.65:
                confidence_note = "Face too small for reliable fatigue analysis"
            else:
                confidence_note = "Face angle is too extreme for stable classification"
        elif eye_occluded:
            status = "Monitoring"
            color = (255, 191, 0)
            confidence_note = "Eyes occluded or covered; eyelid state unverified"
        elif microsleep_detected:
            status = "Microsleep"
            color = (0, 0, 255)
            confidence_note = f"Critical microsleep: eye closure EAR {smoothed_ear:.2f} with downward head nod"
        elif drowsy and yawning:
            status = "Fatigue Risk"
            color = (0, 0, 255)
            confidence_note = f"Low EAR {smoothed_ear:.2f} and sustained yawn {smoothed_mar:.2f}"
        elif drowsy:
            status = "Drowsy"
            color = (0, 0, 255)
            confidence_note = f"Low EAR {smoothed_ear:.2f} below adaptive threshold {ear_threshold:.2f}"
        elif phone_detected:
            status = "Phone Use"
            color = (180, 0, 255)
            confidence_note = f"Handheld phone likely visible near driver ({phone_confidence:.2f})"
        elif drinking_detected:
            status = "Distracted (Drinking)"
            color = (255, 140, 0)
            confidence_note = "Beverage container detected in hand near steering/face zone"
        elif distracted:
            status = "Distracted"
            color = (0, 165, 255)
            confidence_note = f"Head offset {smoothed_head_offset:.2f} above stable threshold {head_threshold:.2f}"
        elif yawning:
            status = "Yawning"
            color = (0, 215, 255)
            confidence_note = f"MAR {smoothed_mar:.2f} above adaptive yawn threshold {mar_threshold:.2f}"
        else:
            status = "Awake"
            color = (0, 255, 0)
            confidence_note = "Stable face landmarks, eyes open, and attention centered"

        left_eye_center = self._average_point(left_eye_points)
        right_eye_center = self._average_point(right_eye_points)
        gaze_center = ((left_eye_center[0] + right_eye_center[0]) // 2, (left_eye_center[1] + right_eye_center[1]) // 2)
        sb_display = "Fastened" if seatbelt_detected else (seatbelt_status if seatbelt_status in {"Unknown", "Disabled"} else ("No Seatbelt" if reliable_face else "Unknown"))
        calib_tag = " [Calibrating]" if self._calibration_target > 0 else ""
        phone_txt = f"Phone ({phone_duration_sec:.1f}s)" if phone_detected else "Clear"
        summary_line = (
            f"EAR {smoothed_ear:.2f} | PERCLOS {perclos:.0f}% | Head {head_pose_direction} | "
            f"Belt {sb_display} | Phone {phone_txt}{calib_tag}"
        )
        self._last_overlay = {
            "no_face": False,
            "color": color,
            "face_box": (x1, y1, x2, y2),
            "phone_box": phone_box,
            "phone_detected": phone_detected,
            "phone_conf": phone_confidence,
            "eye_points": left_eye_points + right_eye_points,
            "mouth_points": mouth_points,
            "nose": nose,
            "gaze_center": gaze_center,
            "seatbelt_enabled": bool(reliable_face and self.settings.seatbelt_detection_enabled),
            "seatbelt_detected": seatbelt_detected,
            "seatbelt_line": seatbelt_line,
            "torso_box": torso_box,
            "status": status,
            "summary_line": summary_line,
        }
        if draw_annotations:
            self._draw_overlay(annotated, self._last_overlay)

        ear_vel = round(float(self._ear_history[-1] - self._ear_history[-3]) / 2.0, 4) if len(self._ear_history) >= 3 else 0.0
        ear_norm = round(smoothed_ear / self._ear_baseline, 3) if (self._ear_baseline and self._ear_baseline > 0.05) else 1.0
        base_calib = self._ear_baseline is not None

        state = InsideState(
            available=True,
            face_detected=True,
            status=status,
            ear=round(smoothed_ear, 3),
            mar=round(smoothed_mar, 3),
            perclos=round(perclos, 1),
            attention_score=round(attention_score, 3),
            head_pose_direction=head_pose_direction,
            eye_gaze_direction=eye_gaze_direction,
            phone_detected=phone_detected,
            phone_confidence=round(phone_confidence, 3),
            phone_duration_sec=phone_duration_sec,
            drinking_detected=drinking_detected,
            secondary_distraction=secondary_distraction,
            yawning=yawning,
            distracted=distracted,
            microsleep_detected=microsleep_detected,
            head_nod_detected=head_nod_detected,
            stress_level=stress_level,
            seatbelt_detected=seatbelt_detected,
            seatbelt_status=seatbelt_status,
            drowsy_frames=self._drowsy_counter,
            yawn_frames=self._yawn_counter,
            distraction_frames=self._distraction_counter,
            confidence_note=confidence_note,
            pitch_deg=pitch_deg,
            yaw_deg=yaw_deg,
            roll_deg=roll_deg,
            iris_gaze_ratio=iris_gaze_ratio,
            ear_normalized=ear_norm,
            ear_velocity=ear_vel,
            baseline_calibrated=base_calib,
        )
        return InsideResult(state=state, frame=annotated)

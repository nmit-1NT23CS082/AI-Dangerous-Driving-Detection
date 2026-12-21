from __future__ import annotations

from collections import deque

from app.config import Settings
from app.core.state import FusedState, InsideState, OutsideState


class RiskEngine:
    """Combines inside and outside observations into a bucketed, context-aware, explainable risk assessment."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._score_history: deque[int] = deque(maxlen=max(settings.risk_smoothing_window, 1))
        self._last_elevated_category: str = ""
        self._smoothed_score: float = 0.0
        self._has_smoothed: bool = False
        self._active_level: str = "Low"
        self._no_face_streak: int = 0
        self._lateral_look_streak: int = 0
        self._down_look_streak: int = 0

    def reset(self) -> None:
        self._score_history.clear()
        self._last_elevated_category = ""
        self._smoothed_score = 0.0
        self._has_smoothed = False
        self._active_level = "Low"
        self._no_face_streak = 0
        self._lateral_look_streak = 0
        self._down_look_streak = 0

    @staticmethod
    def _level_from_score(score: int) -> str:
        if score >= 85:
            return "Critical"
        if score >= 60:
            return "High"
        if score >= 30:
            return "Medium"
        return "Low"

    def _level_with_hysteresis(self, smoothed_score: int) -> str:
        """Apply exit hysteresis margins so High/Critical alerts do not chatter near boundaries."""
        prev = self._active_level
        if smoothed_score >= 85 or (prev == "Critical" and smoothed_score >= 76):
            return "Critical"
        if smoothed_score >= 60 or (prev in {"High", "Critical"} and smoothed_score >= 52):
            return "High"
        if smoothed_score >= 30 or (prev in {"Medium", "High", "Critical"} and smoothed_score >= 25):
            return "Medium"
        return "Low"

    def _score_driver(self, inside: InsideState, reasons: list[str], categories: list[str]) -> int:
        if not inside.available:
            self._no_face_streak = 0
            self._lateral_look_streak = 0
            self._down_look_streak = 0
            reasons.append(f"Inside stream unavailable: {inside.confidence_note}")
            return 0

        fatigue_pts = 0
        distraction_pts = 0
        visibility_pts = 0

        # 1. Fatigue bucket (capped at 55 pts; avoids double-counting PERCLOS on top of Drowsy/Microsleep)
        if inside.status == "Microsleep" or inside.microsleep_detected:
            fatigue_pts = 55
            reasons.append("[+55 Driver] Critical microsleep episode with downward head nod")
            categories.append("Microsleep")
        elif inside.status == "Fatigue Risk":
            fatigue_pts = 44
            reasons.append(f"[+44 Driver] Fatigue risk (EAR {inside.ear:.2f}, MAR {inside.mar:.2f}, attn {inside.attention_score:.2f})")
            categories.append("Fatigue")
        elif inside.status == "Drowsy":
            fatigue_pts = 42
            extra = 0
            if inside.baseline_calibrated and (inside.ear_normalized <= 0.72 or inside.ear_velocity < -0.02):
                extra = 4
            fatigue_pts = min(55, fatigue_pts + extra)
            reasons.append(f"[+{fatigue_pts} Driver] Drowsy eye closure (EAR {inside.ear:.2f})")
            categories.append("Fatigue")
        elif inside.status == "Yawning":
            yawn_pts = 16 if inside.baseline_calibrated else 12
            fatigue_pts = yawn_pts
            reasons.append(f"[+{yawn_pts} Driver] Sustained yawning detected (MAR {inside.mar:.2f})")
            categories.append("Fatigue")

        if inside.perclos >= 25.0:
            if fatigue_pts == 0:
                p_pts = 20
                fatigue_pts = p_pts
                reasons.append(f"[+{p_pts} Driver] Elevated cumulative eye closure (PERCLOS {inside.perclos:.1f}%)")
                categories.append("Fatigue")
            elif fatigue_pts < 55:
                boost = min(55 - fatigue_pts, max(2, int((inside.perclos - 25.0) * 0.25)))
                fatigue_pts += boost
                reasons.append(f"[+{boost} Driver] Sustained PERCLOS ({inside.perclos:.1f}%) compounds fatigue")

        # 2. Distraction & gaze bucket (capped at 45 pts; distinguishes mirror checks from downward distraction)
        has_phone_cue = bool(inside.phone_detected or inside.status == "Phone Use")
        if has_phone_cue:
            base_phone = 28 if inside.status == "Phone Use" else 20
            dur_boost = min(14, int(max(inside.phone_duration_sec, 0.0) * 3.0))
            phone_pts = min(42, base_phone + dur_boost)
            distraction_pts += phone_pts
            dur_note = f" for {inside.phone_duration_sec:.1f}s" if inside.phone_duration_sec >= 1.0 else ""
            reasons.append(f"[+{phone_pts} Driver] Handheld phone signal ({inside.phone_confidence:.2f}{dur_note})")
            categories.append("Phone Use")

        if inside.drinking_detected or inside.status == "Distracted (Drinking)":
            drink_pts = 18
            distraction_pts = min(45, distraction_pts + drink_pts)
            reasons.append(f"[+{drink_pts} Driver] Beverage container near steering/face zone")
            categories.append("Manual Distraction")

        lateral_only = (
            inside.head_pose_direction in {"Left", "Right"}
            and not has_phone_cue
            and not inside.drinking_detected
            and inside.pitch_deg > -14.0
        )
        if lateral_only:
            self._lateral_look_streak += 1
        else:
            self._lateral_look_streak = 0

        down_only = (
            (inside.head_pose_direction == "Down" or inside.pitch_deg <= -14.0)
            and not has_phone_cue
            and not inside.drinking_detected
            and not inside.microsleep_detected
        )
        if down_only:
            self._down_look_streak += 1
        else:
            self._down_look_streak = 0

        if inside.status == "Distracted":
            if lateral_only and self._lateral_look_streak <= 2:
                reasons.append("[+0 Driver] Brief lateral mirror/blind-spot check")
            elif down_only and self._down_look_streak <= 2:
                brief_pts = 8
                distraction_pts = min(45, distraction_pts + brief_pts)
                reasons.append(f"[+{brief_pts} Driver] Brief downward instrument/console check")
            else:
                down_gaze = inside.head_pose_direction == "Down" or inside.pitch_deg <= -14.0
                pose_pts = 34 if down_gaze else 26
                if has_phone_cue:
                    pose_pts = min(pose_pts, 12)  # Avoid double-counting phone + distraction full weights.
                distraction_pts = min(45, distraction_pts + pose_pts)
                gaze_desc = "Downward lap/console gaze" if down_gaze else f"Sustained {inside.head_pose_direction.lower()} head turn"
                reasons.append(f"[+{pose_pts} Driver] {gaze_desc} (attn {inside.attention_score:.2f})")
                categories.append("Distraction")
        elif lateral_only and self._lateral_look_streak > 4:
            mirror_pts = 16
            distraction_pts = min(45, distraction_pts + mirror_pts)
            reasons.append(f"[+{mirror_pts} Driver] Prolonged {inside.head_pose_direction.lower()} glance")
            categories.append("Distraction")
        elif (inside.head_pose_direction == "Down" or inside.pitch_deg <= -16.0) and self._down_look_streak > 2:
            pitch_pts = 20 if not has_phone_cue else 8
            distraction_pts = min(45, distraction_pts + pitch_pts)
            reasons.append(f"[+{pitch_pts} Driver] Head pitched down ({inside.pitch_deg:.0f} deg)")
            categories.append("Distraction")

        # 3. Visibility / restraint bucket (capped at 20 pts)
        if inside.status == "No Face" or not inside.face_detected:
            self._no_face_streak += 1
            nf_pts = 4 if self._no_face_streak <= 3 else 12
            visibility_pts += nf_pts
            note = "transient occlusion" if self._no_face_streak <= 3 else "sustained missing face"
            reasons.append(f"[+{nf_pts} Driver] Driver face not visible ({note})")
        else:
            self._no_face_streak = 0
            if inside.status == "Monitoring":
                visibility_pts += 4
                reasons.append("[+4 Driver] Face visible at extreme angle / small scale")

        if inside.face_detected and inside.seatbelt_status == "Unfastened":
            belt_pts = 10
            visibility_pts = min(20, visibility_pts + belt_pts)
            reasons.append(f"[+{belt_pts} Driver] Seatbelt edge heuristic indicates unfastened")
            categories.append("Seatbelt Violation")

        driver_risk = min(75, fatigue_pts + distraction_pts + visibility_pts)
        if driver_risk == 0:
            calib_tag = "calibrated" if inside.baseline_calibrated else "adapting baseline"
            reasons.append(f"[+0 Driver] Awake and attentive (EAR {inside.ear:.2f}, {calib_tag})")
        return driver_risk

    def _score_road(self, inside: InsideState, outside: OutsideState, reasons: list[str], categories: list[str]) -> tuple[int, bool]:
        if not outside.available:
            reasons.append(f"Outside stream unavailable: {outside.confidence_note}")
            return 0, False

        road_qual = min(max(outside.environmental_quality_score, 0.25), 1.0)
        heuristic_scale = 0.75 + 0.25 * road_qual
        driver_attentive = (
            inside.available
            and inside.face_detected
            and inside.status in {"Awake", "Monitoring"}
            and inside.head_pose_direction in {"Forward", "Unavailable"}
        )
        stationary_queue = (
            outside.close_vehicle
            and not outside.rapid_approach
            and abs(outside.approach_rate) <= 0.03
            and driver_attentive
        )

        # 1. Forward Proximity / Approach bucket (capped at 45 pts; suppresses stationary queue inflation)
        prox_pts = 0
        if outside.close_vehicle_count >= 2:
            prox_pts = 14 if stationary_queue else 30
            tag = "steady stopped/slow queue" if stationary_queue else f"{outside.close_vehicle_count} close vehicles ahead"
            reasons.append(f"[+{prox_pts} Road] {tag}")
        elif outside.close_vehicle:
            prox_pts = 10 if stationary_queue else 18
            tag = "Steady vehicle ahead (not closing)" if stationary_queue else "Vehicle detected in close front corridor"
            reasons.append(f"[+{prox_pts} Road] {tag}")
        elif outside.vehicle_count >= 6:
            prox_pts = 12
            reasons.append(f"[+12 Road] Dense surrounding traffic ({outside.vehicle_count} vehicles)")
        elif outside.vehicle_count > 0:
            prox_pts = 5
            reasons.append(f"[+5 Road] Traffic present ({outside.vehicle_count} vehicles)")

        if outside.proximity_score >= 0.09 and not stationary_queue:
            foot_pts = 6
            prox_pts = min(45, prox_pts + foot_pts)
            reasons.append(f"[+{foot_pts} Road] Large close-vehicle footprint ({outside.proximity_score:.2f})")

        if outside.ttc_warning and outside.ttc_seconds is not None and outside.ttc_seconds > 0:
            ttc_pts = 26
            prox_pts = min(45, prox_pts + ttc_pts)
            reasons.append(f"[+{ttc_pts} Road] Closing collision warning (~{outside.ttc_seconds:.1f}s)")

        if outside.rapid_approach:
            app_pts = 22 + (6 if outside.approach_rate >= 0.30 else 0)
            prox_pts = min(45, prox_pts + app_pts)
            reasons.append(f"[+{app_pts} Road] Front vehicle closing (+{int(outside.approach_rate * 100)}%/s)")

        if outside.close_vehicle or outside.rapid_approach or outside.ttc_warning:
            if not stationary_queue or outside.close_vehicle_count >= 2:
                categories.append("Tailgating / Proximity")

        # 2. Lateral / Maneuver bucket (capped at 35 pts; single strongest cue prevents double-counting aggressive score)
        lat_pts = 0
        if outside.weaving_detected:
            lat_pts = int(round(28 * heuristic_scale))
            reasons.append(f"[+{lat_pts} Road] Repeated lane weaving detected")
            categories.append("Aggressive Driving")
        elif outside.sudden_lane_change:
            lat_pts = int(round(20 * heuristic_scale))
            reasons.append(f"[+{lat_pts} Road] Abrupt lateral shift / sudden lane change")
            categories.append("Aggressive Driving")
        elif outside.lane_status in {"Drifting Left", "Drifting Right"}:
            lat_pts = int(round(16 * heuristic_scale))
            reasons.append(f"[+{lat_pts} Road] Lane boundary drift ({outside.lane_status})")
            categories.append("Lane Departure")
        elif outside.aggressive_driving_detected:
            # Cap standalone aggressive-maneuver bonus when proximity/approach already scored above.
            lat_pts = 10 if prox_pts >= 22 else 14
            reasons.append(f"[+{lat_pts} Road] Dynamic maneuver activity ({outside.aggressive_driving_score}/100)")
            categories.append("Aggressive Driving")

        # 3. VRU / Signal / Visibility bucket (capped at 45 pts)
        vru_sig_pts = 0
        if outside.vru_risk:
            vru_sig_pts += 38
            reasons.append("[+38 Road] CRITICAL: Vulnerable road user (pedestrian/cyclist) in path")
            categories.append("VRU Collision Risk")

        if outside.traffic_signal == "RED" and (outside.close_vehicle or outside.rapid_approach):
            inattentive = inside.available and (
                inside.status in {"Distracted", "Phone Use", "Drowsy", "Fatigue Risk", "Microsleep"}
                or inside.head_pose_direction != "Forward"
            )
            if outside.rapid_approach or inattentive:
                sig_pts = 14
                vru_sig_pts = min(45, vru_sig_pts + sig_pts)
                reasons.append(f"[+{sig_pts} Road] Approaching red traffic signal without steady clear stop")
            elif stationary_queue:
                reasons.append("[+0 Road] Waiting behind traffic at red signal")

        if outside.weather_condition in {"Night / Low Light", "Fog / Low Visibility"}:
            env_pts = 5
            vru_sig_pts = min(45, vru_sig_pts + env_pts)
            reasons.append(f"[+{env_pts} Road] Reduced visibility ({outside.weather_condition})")

        road_risk = min(75, prox_pts + lat_pts + vru_sig_pts)
        if road_risk == 0:
            reasons.append(f"[+0 Road] Road clear (Lane {outside.lane_status}, {outside.weather_condition})")
        return road_risk, stationary_queue

    def _score_synergy(
        self,
        inside: InsideState,
        outside: OutsideState,
        stationary_queue: bool,
        reasons: list[str],
    ) -> int:
        if not (inside.available and outside.available):
            return 0

        synergy = 0
        fatigued = inside.status in {"Drowsy", "Fatigue Risk", "Microsleep"} or inside.microsleep_detected or inside.perclos >= 25.0
        distracted = inside.status in {"Distracted", "Phone Use"} or inside.phone_detected or inside.head_pose_direction == "Down" or inside.pitch_deg <= -14.0
        lane_hazard = outside.weaving_detected or outside.sudden_lane_change or outside.lane_status in {"Drifting Left", "Drifting Right"}

        if outside.rapid_approach or outside.ttc_warning:
            if fatigued:
                synergy += 30
                reasons.append("[+30 Synergy] Rapid closing vehicle while driver shows fatigue")
            elif distracted:
                synergy += 26
                reasons.append("[+26 Synergy] Rapid closing vehicle while driver is distracted")

        if lane_hazard:
            if fatigued:
                synergy += 24
                reasons.append("[+24 Synergy] Lane departure/weaving while driver is fatigued")
            elif distracted:
                synergy += 20
                reasons.append("[+20 Synergy] Lane departure/weaving while driver is distracted")

        if outside.close_vehicle and not (outside.rapid_approach or outside.ttc_warning):
            if fatigued:
                pts = 16 if stationary_queue else 22
                synergy += pts
                reasons.append(f"[+{pts} Synergy] Fatigued driver with close front vehicle")
            elif distracted:
                pts = 8 if stationary_queue else 16
                synergy += pts
                reasons.append(f"[+{pts} Synergy] Distracted driver with close front vehicle")
            elif inside.status == "No Face" and self._no_face_streak > 3:
                synergy += 10
                reasons.append("[+10 Synergy] Face missing with close front vehicle")
        elif outside.vehicle_count >= 4 and (fatigued or distracted):
            pts = 10
            synergy += pts
            reasons.append("[+10 Synergy] Driver impairment/distraction in dense traffic")

        return min(35, synergy)

    def _compute_confidence(self, inside: InsideState, outside: OutsideState, both_unavailable: bool, incomplete: bool) -> float:
        if both_unavailable:
            return 0.0

        in_q = 0.0
        if inside.available:
            in_q = 0.15 if not inside.face_detected else 0.45
            in_q += 0.30 if inside.status not in {"Monitoring", "No Face"} else 0.12
            in_q += 0.25 if inside.baseline_calibrated else 0.12

        out_q = 0.0
        if outside.available:
            env_q = min(max(outside.environmental_quality_score, 0.1), 1.0)
            out_q = 0.50 * env_q
            out_q += 0.30 if outside.weather_condition == "Clear Daylight" else 0.14
            out_q += 0.20 if outside.lane_detected else 0.08

        if incomplete:
            active_q = in_q if inside.available else out_q
            return round(min(max(active_q * 0.42, 0.15), 0.40), 2)

        combined = 0.48 * in_q + 0.52 * out_q
        return round(min(max(combined, 0.25), 0.98), 2)

    def evaluate(self, inside: InsideState, outside: OutsideState) -> FusedState:
        reasons: list[str] = []
        categories: list[str] = []
        # Never carry observations from an unavailable feed into fusion.
        if not inside.available:
            inside = InsideState(available=False, status="Unavailable", confidence_note=inside.confidence_note)
        if not outside.available:
            outside = OutsideState(available=False, traffic_level="Unavailable", confidence_note=outside.confidence_note)

        both_unavailable = not inside.available and not outside.available
        incomplete = not inside.available or not outside.available
        if both_unavailable:
            self.reset()

        driver_risk = self._score_driver(inside, reasons, categories)
        road_risk, stationary_queue = self._score_road(inside, outside, reasons, categories)
        synergy_risk = self._score_synergy(inside, outside, stationary_queue, reasons)

        if inside.available and not inside.face_detected and (outside.vehicle_count > 0 or outside.close_vehicle or not outside.available):
            if "Visibility / No Face" not in categories:
                categories.append("Visibility / No Face")

        if len(categories) > 1:
            category = "Multi-Risk (" + " + ".join(categories[:2]) + ")"
        elif len(categories) == 1:
            category = categories[0]
        else:
            category = "Normal Driving"

        if category != "Normal Driving":
            self._last_elevated_category = category

        raw_score = min(driver_risk + road_risk + synergy_risk, 100)
        if not both_unavailable:
            self._score_history.append(raw_score)
            if self.settings.risk_smoothing_window <= 1 or not self._has_smoothed:
                self._smoothed_score = float(raw_score)
                self._has_smoothed = True
            else:
                alpha = 0.42 if raw_score >= self._smoothed_score else 0.25
                self._smoothed_score = (1.0 - alpha) * self._smoothed_score + alpha * float(raw_score)

        smoothed_score = int(round(self._smoothed_score)) if not both_unavailable else 0
        high_hits = sum(1 for value in self._score_history if value >= 60)
        critical_hits = sum(1 for value in self._score_history if value >= 85)

        level = self._level_with_hysteresis(smoothed_score)
        if level == "Critical" and critical_hits < self.settings.critical_persistence_frames and self._active_level != "Critical":
            level = "High"
            reasons.append("[Hold] Critical risk held until hazard persists across frames")
        elif level in {"High", "Critical"} and high_hits < self.settings.high_persistence_frames and self._active_level not in {"High", "Critical"}:
            level = "Medium"
            reasons.append("[Hold] Elevated risk held until hazard stabilizes across frames")

        if category == "Normal Driving" and level in {"Medium", "High", "Critical"}:
            prior = self._last_elevated_category or "Elevated Risk"
            category = f"Cooling down ({prior})"
            reasons.insert(0, f"[Decay] Risk smoothing down from {prior} ({raw_score} -> {smoothed_score})")
        elif not both_unavailable and abs(smoothed_score - raw_score) >= 3:
            reasons.append(f"[Smooth] Temporal response adjusted ({raw_score} -> {smoothed_score})")

        conf = self._compute_confidence(inside, outside, both_unavailable, incomplete)
        # No calibrated TTC or driver reaction-time model is available.
        ttc_headroom_sec = None

        if both_unavailable:
            conf = 0.0
            smoothed_score = 0
            driver_risk = 0
            road_risk = 0
            synergy_risk = 0
            level = "Unavailable"
            category = "Incomplete Monitoring"
            reasons.insert(0, "Monitoring incomplete: both feeds unavailable or stale")
        elif incomplete:
            active_scope = "Inside only" if inside.available else "Outside only"
            if level == "Low":
                level = "Partial"
            category = f"Partial ({active_scope}): {category}"
            reasons.insert(0, f"Partial monitoring ({active_scope}): second feed unavailable or stale")

        self._active_level = level if not both_unavailable else "Low"
        primary_hazard = categories[0] if len(categories) > 0 else "None"
        secondary_hazard = categories[1] if len(categories) > 1 else "None"

        return FusedState(
            level=level,
            score=smoothed_score,
            category=category,
            confidence=conf,
            ttc_headroom_sec=ttc_headroom_sec,
            primary_hazard=primary_hazard,
            secondary_hazard=secondary_hazard,
            reasons=reasons,
            driver_risk=driver_risk,
            road_risk=road_risk,
            synergy_risk=synergy_risk,
        )

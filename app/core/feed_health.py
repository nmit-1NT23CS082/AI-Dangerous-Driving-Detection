"""Conservative image-quality heuristics, not validated camera-health detection."""
from dataclasses import asdict, dataclass
import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class FeedHealth:
    status: str
    reason: str
    mean_luminance: float | None = None
    bright_fraction: float | None = None
    edge_variance: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def assess_frame(frame: np.ndarray) -> FeedHealth:
    """Return degraded on obvious image faults; 'ok' never means reliable perception.

    These thresholds are intentionally conservative starting values. Low texture can
    mean a clear sky, dark roadway, or blocked lens; no classification is definitive.
    """
    health, _, _, _ = assess_frame_with_features(frame)
    return health


def assess_frame_with_features(
    frame: np.ndarray,
) -> tuple[FeedHealth, np.ndarray | None, float, float]:
    """Assess image quality and return reusable downscaled gray image, mean luminance, and edge score."""
    if frame is None or frame.size == 0 or len(frame.shape) != 3 or frame.shape[2] != 3:
        return FeedHealth("unavailable", "No usable image"), None, 0.0, 0.0
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (320, 180), interpolation=cv2.INTER_AREA)
    mean = float(np.mean(gray))
    contrast = float(np.std(gray))
    bright = float(np.mean(gray >= 250))
    edges = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    metrics = (round(mean, 1), round(bright, 3), round(edges, 1))
    if bright >= 0.55 or mean >= 248:
        return FeedHealth("degraded", "Possible glare or overexposure", *metrics), gray, mean, edges
    if mean <= 4.5 or (mean <= 12 and edges < 15.0) or (contrast <= 4 and edges < 6):
        return FeedHealth("degraded", "Possible obstruction or insufficient light", *metrics), gray, mean, edges
    if edges < 10:
        return FeedHealth("degraded", "Possible severe blur or low-texture scene", *metrics), gray, mean, edges
    return FeedHealth("ok", "No obvious image fault; perception not guaranteed", *metrics), gray, mean, edges

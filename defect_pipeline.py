"""Preprocessing and stdlib fallback defect scoring pipeline for vision QA."""

from __future__ import annotations

from dataclasses import dataclass
import math


CLASSES = ("ok", "scratch", "dent", "crack")


@dataclass(frozen=True)
class InspectionResult:
    """Normalized classification result for a single surface patch."""

    label: str
    confidence: float
    probabilities: dict[str, float]
    is_defective: bool


def normalize_patch(pixels: list[float], mean: float = 0.5, std: float = 0.5) -> list[float]:
    """Scale 0..255 pixel intensities and standardize to zero-mean/unit-variance."""
    if not pixels:
        raise ValueError("pixels must not be empty")
    if std <= 0:
        raise ValueError("std must be positive")
    return [((max(0.0, min(255.0, float(v))) / 255.0) - mean) / std for v in pixels]


def softmax(logits: list[float]) -> list[float]:
    """Numerically stable softmax."""
    max_logit = max(logits)
    exps = [math.exp(x - max_logit) for x in logits]
    total = sum(exps)
    return [e / total for e in exps]


def classify_patch_features(
    edge_density: float,
    contrast: float,
    dark_spot_ratio: float,
    threshold: float = 0.45,
) -> InspectionResult:
    """Deterministic fallback scorer mirroring CNN defect logits for CI/edge fallback."""
    logits = [
        1.8 - (2.4 * edge_density + 1.5 * contrast + 2.8 * dark_spot_ratio),  # ok
        -0.5 + 3.2 * edge_density - 0.5 * dark_spot_ratio,                     # scratch
        -0.6 + 2.6 * contrast + 0.8 * dark_spot_ratio,                         # dent
        -0.8 + 2.0 * edge_density + 3.4 * dark_spot_ratio,                     # crack
    ]
    probs = softmax(logits)
    prob_map = {cls: round(p, 4) for cls, p in zip(CLASSES, probs)}
    best_label = max(prob_map, key=prob_map.__getitem__)
    best_conf = prob_map[best_label]
    return InspectionResult(
        label=best_label,
        confidence=best_conf,
        probabilities=prob_map,
        is_defective=(best_label != "ok" and best_conf >= threshold),
    )

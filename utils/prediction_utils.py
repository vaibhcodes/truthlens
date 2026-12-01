"""Helpers for aggregating frame-level predictions into video-level verdicts."""

from typing import Any


def compute_mean_fake_probability(fake_probs: list[float]) -> float:
    """Compute the mean fake probability across frames (0.0 to 1.0)."""
    if not fake_probs:
        return 0.0
    return float(sum(fake_probs) / len(fake_probs))


def compute_majority_vote_ratio(fake_probs: list[float], threshold: float = 0.55) -> float:
    """Compute the percentage (0-100) of frames with ``fake_prob >= threshold``."""
    if not fake_probs:
        return 0.0
    suspicious = sum(1 for p in fake_probs if p >= threshold)
    return round(100.0 * suspicious / len(fake_probs), 2)


def get_suspicious_timestamps(
    frame_records: list[dict[str, Any]],
    threshold: float = 0.55,
) -> list[str]:
    """Return formatted timestamps for frames whose fake probability meets ``threshold``."""
    return [
        str(record["timestamp_str"])
        for record in frame_records
        if float(record["fake_prob"]) >= threshold
    ]


def classify_verdict(mean_fake_prob: float, threshold: float = 0.55) -> str:
    """Map an aggregated fake probability to a clean human-readable verdict."""
    return "Likely Manipulated" if mean_fake_prob >= threshold else "Likely Authentic"


def aggregate_video_predictions(
    frame_records: list[dict[str, Any]],
    threshold: float = 0.55,
) -> dict[str, Any]:
    """Aggregate frame-level fake probabilities into a video-level summary.

    Args:
        frame_records: List of dicts each containing ``fake_prob`` (0-1 float)
            and ``timestamp_str`` (``MM:SS``).
        threshold: Suspicious frame probability threshold (default ``0.55``).

    Returns:
        Dictionary with ``verdict``, ``mean_fake_prob``, ``average_fake_score``,
        ``majority_vote_ratio``, ``suspicious_frame_count``, and
        ``suspicious_timestamps``.
    """
    fake_probs = [float(r["fake_prob"]) for r in frame_records]
    mean_fake_prob = compute_mean_fake_probability(fake_probs)
    majority_vote_ratio = compute_majority_vote_ratio(fake_probs, threshold=threshold)
    suspicious_timestamps = get_suspicious_timestamps(frame_records, threshold=threshold)

    return {
        "verdict": classify_verdict(mean_fake_prob, threshold=threshold),
        "mean_fake_prob": round(mean_fake_prob, 4),
        "average_fake_score": round(mean_fake_prob * 100.0, 2),
        "majority_vote_ratio": majority_vote_ratio,
        "suspicious_frame_count": len(suspicious_timestamps),
        "suspicious_timestamps": suspicious_timestamps,
    }

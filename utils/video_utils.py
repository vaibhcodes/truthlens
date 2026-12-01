"""Video reading, metadata inspection, and even frame sampling utilities."""

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from config import DEFAULT_NUM_FRAMES


def _format_timestamp(seconds: float) -> str:
    """Format seconds as ``MM:SS``."""
    total_secs = max(0, int(seconds))
    minutes, secs = divmod(total_secs, 60)
    return f"{minutes:02d}:{secs:02d}"


def _open_video(video_path: str | Path) -> cv2.VideoCapture:
    """Validate and open a video file with OpenCV."""
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {path}")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Unable to open video file (corrupted or unsupported format): {path}")
    return cap


def get_video_metadata(video_path: str | Path) -> dict[str, Any]:
    """Return FPS, total_frames, duration_sec, width, and height for a video.

    Args:
        video_path: Path to the video file.

    Returns:
        Dictionary with keys ``fps``, ``total_frames``, ``duration_sec``,
        ``width``, and ``height``.
    """
    cap = _open_video(video_path)
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        duration_sec = round(total_frames / fps, 2) if fps > 0 and total_frames > 0 else 0.0

        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid video dimensions ({width}x{height}) for: {video_path}")

        return {
            "fps": round(fps, 2),
            "total_frames": total_frames,
            "duration_sec": duration_sec,
            "width": width,
            "height": height,
        }
    finally:
        cap.release()


def extract_even_frames(
    video_path: str | Path,
    num_frames: int = DEFAULT_NUM_FRAMES,
) -> list[dict[str, Any]]:
    """Extract evenly spaced RGB frames with timestamps from a video file.

    Args:
        video_path: Path to the video file.
        num_frames: Maximum number of evenly spaced frames to sample.

    Returns:
        List of dicts with keys ``frame_index``, ``timestamp_sec``,
        ``timestamp_str`` (``MM:SS``), and ``image_rgb`` (NumPy RGB array).
    """
    if num_frames <= 0:
        raise ValueError(f"num_frames must be positive, got {num_frames}")

    cap = _open_video(video_path)
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        frames: list[dict[str, Any]] = []
        if total_frames > 0:
            count = min(num_frames, total_frames)
            indices = sorted(set(int(i) for i in np.linspace(0, total_frames - 1, num=count, dtype=int)))
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    continue
                ts_sec = round(idx / fps, 2) if fps > 0 else 0.0
                frames.append(
                    {
                        "frame_index": idx,
                        "timestamp_sec": ts_sec,
                        "timestamp_str": _format_timestamp(ts_sec),
                        "image_rgb": cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB),
                    }
                )
        else:
            # Fallback for containers without frame count metadata
            idx = 0
            raw_frames: list[tuple[int, np.ndarray]] = []
            while True:
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    break
                raw_frames.append((idx, frame_bgr))
                idx += 1
            if raw_frames:
                count = min(num_frames, len(raw_frames))
                picks = sorted(set(int(i) for i in np.linspace(0, len(raw_frames) - 1, num=count, dtype=int)))
                for pick in picks:
                    frame_idx, frame_bgr = raw_frames[pick]
                    ts_sec = round(frame_idx / fps, 2) if fps > 0 else 0.0
                    frames.append(
                        {
                            "frame_index": frame_idx,
                            "timestamp_sec": ts_sec,
                            "timestamp_str": _format_timestamp(ts_sec),
                            "image_rgb": cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB),
                        }
                    )

        if not frames:
            raise ValueError(f"No readable frames could be extracted from: {video_path}")
        return frames
    finally:
        cap.release()

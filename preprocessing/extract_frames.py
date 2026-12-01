"""Video-level split and face-cropped frame extraction pipeline for TruthLens."""

import argparse
import random
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import cv2
import numpy as np
from tqdm import tqdm

from config import PROCESSED_FRAMES_DIR, RANDOM_SEED
from preprocessing.face_detection import FaceCropper

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
SPLITS = ("train", "validation", "test")


def _collect_videos(directory: Path, max_videos: int, seed: int) -> list[Path]:
    """Collect, deterministically shuffle, and cap video files in a directory."""
    if not directory.exists():
        raise FileNotFoundError(f"Video directory not found: {directory}")
    videos = sorted(
        p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )
    rng = random.Random(seed)
    rng.shuffle(videos)
    return videos[:max_videos]


def _split_videos(videos: list[Path]) -> dict[str, list[Path]]:
    """Split video paths 70% train / 15% validation / 15% test at the video level."""
    total = len(videos)
    n_train = int(0.70 * total)
    n_val = int(0.15 * total)
    return {
        "train": videos[:n_train],
        "validation": videos[n_train : n_train + n_val],
        "test": videos[n_train + n_val :],
    }


def _sample_frame_indices(total_frames: int, frames_per_video: int) -> list[int]:
    """Return evenly spaced frame indices across a video."""
    if total_frames <= 0:
        return []
    count = min(frames_per_video, total_frames)
    indices = np.linspace(0, total_frames - 1, num=count, dtype=int)
    return sorted(set(int(i) for i in indices))


def _extract_video_face_crops(
    video_path: Path,
    output_class_dir: Path,
    face_cropper: FaceCropper,
    frames_per_video: int,
    jpeg_quality: int,
) -> int:
    """Sample frames from one video, crop detected faces, and save JPEGs."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0

    saved_count = 0
    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        target_indices = _sample_frame_indices(total_frames, frames_per_video)
        if not target_indices:
            return 0

        output_class_dir.mkdir(parents=True, exist_ok=True)
        stem = video_path.stem

        for frame_idx in target_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                continue

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            face_img, face_detected = face_cropper.crop_face(frame_rgb)
            if not face_detected:
                continue

            out_path = output_class_dir / f"{stem}_f{frame_idx}.jpg"
            face_img.save(out_path, format="JPEG", quality=jpeg_quality)
            saved_count += 1
    finally:
        cap.release()

    return saved_count


def _compute_dir_size_mb(directory: Path) -> float:
    """Compute total disk size of files under ``directory`` in megabytes."""
    if not directory.exists():
        return 0.0
    total_bytes = sum(p.stat().st_size for p in directory.rglob("*") if p.is_file())
    return total_bytes / (1024 * 1024)


def run_extraction(
    real_dir: Path,
    fake_dir: Path,
    output_dir: Path = PROCESSED_FRAMES_DIR,
    frames_per_video: int = 12,
    max_videos_per_class: int = 1000,
    jpeg_quality: int = 85,
) -> None:
    """Extract face-cropped frames into train/validation/test splits without leakage."""
    real_videos = _collect_videos(real_dir, max_videos_per_class, RANDOM_SEED)
    fake_videos = _collect_videos(fake_dir, max_videos_per_class, RANDOM_SEED + 1)

    split_plan = {
        "real": _split_videos(real_videos),
        "fake": _split_videos(fake_videos),
    }

    face_cropper = FaceCropper()
    stats: dict[str, dict[str, int]] = {
        split: {"real": 0, "fake": 0} for split in SPLITS
    }
    total_videos_processed = 0

    for label in ("real", "fake"):
        for split in SPLITS:
            videos = split_plan[label][split]
            class_dir = output_dir / split / label
            for video_path in tqdm(videos, desc=f"{split}/{label}", unit="video"):
                saved = _extract_video_face_crops(
                    video_path=video_path,
                    output_class_dir=class_dir,
                    face_cropper=face_cropper,
                    frames_per_video=frames_per_video,
                    jpeg_quality=jpeg_quality,
                )
                stats[split][label] += saved
                total_videos_processed += 1

    total_size_mb = _compute_dir_size_mb(output_dir)

    print("\n=== Frame Extraction Summary ===")
    print(f"Total videos processed: {total_videos_processed}")
    for split in SPLITS:
        print(
            f"  {split:10s} -> real: {stats[split]['real']} frames, "
            f"fake: {stats[split]['fake']} frames"
        )
    print(f"Total disk size: {total_size_mb:.2f} MB ({output_dir})")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for frame extraction."""
    parser = argparse.ArgumentParser(
        description="Extract face-cropped frames from real/fake videos with video-level splits."
    )
    parser.add_argument("--real_dir", type=Path, required=True, help="Directory of real videos.")
    parser.add_argument("--fake_dir", type=Path, required=True, help="Directory of fake videos.")
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=PROCESSED_FRAMES_DIR,
        help="Output directory for split face crops (default: processed_frames).",
    )
    parser.add_argument(
        "--frames_per_video",
        type=int,
        default=12,
        help="Number of evenly spaced frames to sample per video (default: 12).",
    )
    parser.add_argument(
        "--max_videos_per_class",
        type=int,
        default=1000,
        help="Maximum number of videos per class to process (default: 1000).",
    )
    parser.add_argument(
        "--jpeg_quality",
        type=int,
        default=85,
        help="JPEG save quality 1-100 (default: 85).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_extraction(
        real_dir=args.real_dir,
        fake_dir=args.fake_dir,
        output_dir=args.output_dir,
        frames_per_video=args.frames_per_video,
        max_videos_per_class=args.max_videos_per_class,
        jpeg_quality=args.jpeg_quality,
    )

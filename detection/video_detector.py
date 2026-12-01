"""Video deepfake detection using batched ResNet-18 inference across sampled frames."""

from pathlib import Path
from typing import Any, Union

import torch

from config import DEFAULT_NUM_FRAMES
from detection.image_detector import ImageDetector
from utils.prediction_utils import aggregate_video_predictions
from utils.video_utils import extract_even_frames, get_video_metadata


class VideoDetector:
    """Deepfake video detector reusing a loaded ``ImageDetector`` instance."""

    def __init__(self, image_detector: ImageDetector) -> None:
        """Initialize ``VideoDetector`` with an existing ``ImageDetector``.

        Args:
            image_detector: Pre-initialized ``ImageDetector`` holding the loaded
                ResNet-18 model, transform, class indices, and ``FaceCropper``.
        """
        self.image_detector = image_detector

    def predict(
        self,
        video_path: Union[str, Path],
        num_frames: int = DEFAULT_NUM_FRAMES,
        threshold: float = 0.55,
    ) -> dict[str, Any]:
        """Run batched deepfake inference across evenly sampled video frames.

        Args:
            video_path: Path to the input video file.
            num_frames: Number of evenly spaced frames to analyze.
            threshold: Suspicious frame fake-probability threshold (default ``0.55``).

        Returns:
            Dictionary containing ``metadata``, ``verdict``, ``average_fake_score``,
            ``majority_vote_ratio``, ``frames_analyzed``, ``suspicious_frame_count``,
            ``suspicious_timestamps``, and ``frame_breakdown``.
        """
        metadata = get_video_metadata(video_path)
        sampled_frames = extract_even_frames(video_path, num_frames=num_frames)

        face_tensors: list[torch.Tensor] = []
        face_flags: list[bool] = []
        for frame_info in sampled_frames:
            cropped_face, face_detected = self.image_detector.face_cropper.crop_face(
                frame_info["image_rgb"]
            )
            face_tensors.append(self.image_detector.transform(cropped_face))
            face_flags.append(face_detected)

        batch = torch.stack(face_tensors, dim=0).to(self.image_detector.device)
        with torch.no_grad():
            logits = self.image_detector.model(batch)
            probs = torch.softmax(logits, dim=1)

        fake_idx = self.image_detector.fake_idx
        real_idx = self.image_detector.real_idx

        frame_records: list[dict[str, Any]] = []
        frame_breakdown: list[dict[str, Any]] = []

        for i, frame_info in enumerate(sampled_frames):
            fake_prob = float(probs[i, fake_idx].item())
            real_prob = float(probs[i, real_idx].item())
            status = "Suspicious" if fake_prob >= threshold else "Authentic"

            frame_records.append(
                {
                    "timestamp_str": frame_info["timestamp_str"],
                    "fake_prob": fake_prob,
                }
            )
            frame_breakdown.append(
                {
                    "frame_index": frame_info["frame_index"],
                    "timestamp": frame_info["timestamp_str"],
                    "real_score": round(real_prob * 100.0, 2),
                    "fake_score": round(fake_prob * 100.0, 2),
                    "face_detected": face_flags[i],
                    "status": status,
                }
            )

        summary = aggregate_video_predictions(frame_records, threshold=threshold)

        return {
            "metadata": metadata,
            "verdict": summary["verdict"],
            "average_fake_score": summary["average_fake_score"],
            "majority_vote_ratio": summary["majority_vote_ratio"],
            "frames_analyzed": len(frame_breakdown),
            "suspicious_frame_count": summary["suspicious_frame_count"],
            "suspicious_timestamps": summary["suspicious_timestamps"],
            "frame_breakdown": frame_breakdown,
        }

"""Image deepfake detection using the trained ResNet-18 model and FaceCropper."""

from pathlib import Path
from typing import Any, Union

import torch
from PIL import Image

from config import DEVICE, IMAGE_SIZE, RESNET18_MODEL_PATH
from preprocessing.face_detection import FaceCropper
from training.train_resnet18 import build_resnet18_classifier, build_transforms


class ImageDetector:
    """Deepfake image detector wrapping ResNet-18 and MTCNN face cropping."""

    def __init__(
        self,
        model_path: Union[str, Path] = RESNET18_MODEL_PATH,
        device=DEVICE,
    ) -> None:
        """Load the ResNet-18 checkpoint and initialize ``FaceCropper``.

        Args:
            model_path: Path to the saved ResNet-18 checkpoint.
            device: Torch device (CUDA or CPU).
        """
        self.model_path = Path(model_path)
        self.device = device

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"ResNet-18 checkpoint not found at {self.model_path}. "
                "Run `python training/train_resnet18.py` first."
            )

        checkpoint = torch.load(self.model_path, map_location=self.device, weights_only=False)
        self.class_to_idx: dict[str, int] = checkpoint.get(
            "class_to_idx", {"fake": 0, "real": 1}
        )
        self.fake_idx = self.class_to_idx.get("fake", 0)
        self.real_idx = self.class_to_idx.get("real", 1)

        self.model = build_resnet18_classifier(pretrained=False).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        _, self.transform = build_transforms(IMAGE_SIZE)
        self.face_cropper = FaceCropper(target_size=IMAGE_SIZE, device=self.device)

    def _load_pil_image(self, image_input: Union[str, Path, Image.Image]) -> Image.Image:
        """Normalize file path or PIL Image input to an RGB PIL Image."""
        if isinstance(image_input, Image.Image):
            return image_input.convert("RGB")
        if isinstance(image_input, (str, Path)):
            path = Path(image_input)
            if not path.exists():
                raise FileNotFoundError(f"Image file not found: {path}")
            return Image.open(path).convert("RGB")
        raise TypeError(f"Unsupported image_input type: {type(image_input)!r}")

    def predict(self, image_input: Union[str, Path, Image.Image]) -> dict[str, Any]:
        """Run deepfake inference on an image file path or PIL Image.

        Args:
            image_input: File path or PIL Image to evaluate.

        Returns:
            Dictionary containing ``label``, ``real_score`` (0-100),
            ``fake_score`` (0-100), ``face_detected`` (bool), and
            ``cropped_face`` (PIL Image).
        """
        pil_img = self._load_pil_image(image_input)
        cropped_face, face_detected = self.face_cropper.crop_face(pil_img)

        tensor = self.transform(cropped_face).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1)[0]

        fake_prob = float(probs[self.fake_idx].item())
        real_prob = float(probs[self.real_idx].item())
        label = "Likely Manipulated" if fake_prob >= 0.5 else "Likely Authentic"

        return {
            "label": label,
            "real_score": round(real_prob * 100.0, 2),
            "fake_score": round(fake_prob * 100.0, 2),
            "face_detected": face_detected,
            "cropped_face": cropped_face,
        }

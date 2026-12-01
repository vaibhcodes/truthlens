"""Face detection and cropping utilities using facenet-pytorch MTCNN."""

from typing import Union

import numpy as np
from facenet_pytorch import MTCNN
from PIL import Image

from config import DEVICE, IMAGE_SIZE


def _center_crop_and_resize(image: Image.Image, target_size: int) -> Image.Image:
    """Center-crop an image to a square and resize to ``target_size``."""
    width, height = image.size
    side = min(width, height)
    left = (width - side) // 2
    top = (height - side) // 2
    cropped = image.crop((left, top, left + side, top + side))
    return cropped.resize((target_size, target_size), Image.Resampling.BILINEAR)


def _to_pil_rgb(image: Union[Image.Image, np.ndarray]) -> Image.Image:
    """Convert a PIL Image or NumPy RGB array to an RGB PIL Image."""
    if isinstance(image, np.ndarray):
        return Image.fromarray(image).convert("RGB")
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    raise TypeError(f"Unsupported image type: {type(image)!r}")


class FaceCropper:
    """Detects and crops the primary face from RGB frames using MTCNN."""

    def __init__(
        self,
        target_size: int = IMAGE_SIZE,
        margin_ratio: float = 0.25,
        device=DEVICE,
    ) -> None:
        """Initialize the MTCNN detector.

        Args:
            target_size: Output square image dimension in pixels.
            margin_ratio: Fractional margin added around each side of the face box.
            device: Torch device (CUDA or CPU).
        """
        self.target_size = target_size
        self.margin_ratio = margin_ratio
        self.device = device
        self.mtcnn = MTCNN(keep_all=True, device=self.device)

    def crop_face(self, image: Union[Image.Image, np.ndarray]) -> tuple[Image.Image, bool]:
        """Detect the largest face, expand by margin, crop, and resize.

        Args:
            image: Input RGB image as a PIL Image or NumPy array.

        Returns:
            Tuple of ``(cropped_pil_image, face_detected)``. If no face is
            detected, returns a center-cropped/resized fallback image with
            ``face_detected=False``.
        """
        pil_img = _to_pil_rgb(image)
        img_w, img_h = pil_img.size

        try:
            boxes, _ = self.mtcnn.detect(pil_img)
        except Exception:
            boxes = None

        if boxes is None or len(boxes) == 0:
            return _center_crop_and_resize(pil_img, self.target_size), False

        # Select the largest detected face bounding box
        largest_box = max(
            boxes,
            key=lambda b: max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1])),
        )
        x1, y1, x2, y2 = [float(coord) for coord in largest_box]
        box_w = x2 - x1
        box_h = y2 - y1
        if box_w <= 0 or box_h <= 0:
            return _center_crop_and_resize(pil_img, self.target_size), False

        # Expand box by margin_ratio (25% default) clamped to image boundaries
        margin_x = self.margin_ratio * box_w
        margin_y = self.margin_ratio * box_h
        nx1 = max(0, int(round(x1 - margin_x)))
        ny1 = max(0, int(round(y1 - margin_y)))
        nx2 = min(img_w, int(round(x2 + margin_x)))
        ny2 = min(img_h, int(round(y2 + margin_y)))

        if nx2 <= nx1 or ny2 <= ny1:
            return _center_crop_and_resize(pil_img, self.target_size), False

        cropped = pil_img.crop((nx1, ny1, nx2, ny2))
        resized = cropped.resize((self.target_size, self.target_size), Image.Resampling.BILINEAR)
        return resized, True

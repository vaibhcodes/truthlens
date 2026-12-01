"""Evaluation script for the trained ResNet-18 deepfake classifier."""

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from torchvision import datasets
from tqdm import tqdm

from config import DEVICE, IMAGE_SIZE, MODELS_DIR, PROCESSED_FRAMES_DIR, RESNET18_MODEL_PATH
from training.train_resnet18 import build_resnet18_classifier, build_transforms


def evaluate(
    checkpoint_path: Path = RESNET18_MODEL_PATH,
    test_dir: Path = PROCESSED_FRAMES_DIR / "test",
    confusion_matrix_path: Path = MODELS_DIR / "resnet18_confusion_matrix.png",
    batch_size: int = 32,
) -> None:
    """Evaluate ResNet-18 on the test split and save a confusion matrix plot."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found at {checkpoint_path}. Run training/train_resnet18.py first."
        )
    if not test_dir.exists():
        raise FileNotFoundError(
            f"Test directory not found at {test_dir}. Run preprocessing/extract_frames.py first."
        )

    checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
    class_to_idx: dict[str, int] = checkpoint["class_to_idx"]
    idx_to_class = {idx: cls for cls, idx in class_to_idx.items()}

    model = build_resnet18_classifier(pretrained=False).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    _, eval_transform = build_transforms(IMAGE_SIZE)
    test_dataset = datasets.ImageFolder(test_dir, transform=eval_transform)
    if test_dataset.class_to_idx != class_to_idx:
        raise ValueError(
            f"Class mapping mismatch: checkpoint={class_to_idx}, "
            f"test={test_dataset.class_to_idx}"
        )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2 if torch.cuda.is_available() else 0,
    )

    fake_idx = class_to_idx.get("fake", 0)
    all_targets: list[int] = []
    all_preds: list[int] = []
    all_fake_probs: list[float] = []

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Evaluating test set"):
            images = images.to(DEVICE)
            logits = model(images)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)

            all_targets.extend(labels.tolist())
            all_preds.extend(preds.cpu().tolist())
            all_fake_probs.extend(probs[:, fake_idx].cpu().tolist())

    acc = accuracy_score(all_targets, all_preds)
    precision = precision_score(all_targets, all_preds, pos_label=fake_idx, zero_division=0)
    recall = recall_score(all_targets, all_preds, pos_label=fake_idx, zero_division=0)
    f1 = f1_score(all_targets, all_preds, pos_label=fake_idx, zero_division=0)

    # roc_auc_score expects scores for class 1 when labels are {0, 1};
    # convert targets to binary (1 if fake else 0) so fake_probs aligns cleanly.
    binary_fake_targets = [1 if t == fake_idx else 0 for t in all_targets]
    try:
        roc_auc = roc_auc_score(binary_fake_targets, all_fake_probs)
    except ValueError:
        roc_auc = float("nan")

    print("\n=== ResNet-18 Test Evaluation ===")
    print(f"Class mapping : {class_to_idx}")
    print(f"Accuracy      : {acc:.4f}")
    print(f"Precision     : {precision:.4f}")
    print(f"Recall        : {recall:.4f}")
    print(f"F1-score      : {f1:.4f}")
    print(f"ROC-AUC       : {roc_auc:.4f}")

    ordered_indices = [idx for idx in sorted(idx_to_class.keys())]
    ordered_labels = [idx_to_class[idx] for idx in ordered_indices]
    cm = confusion_matrix(all_targets, all_preds, labels=ordered_indices)

    confusion_matrix_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=ordered_labels)
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("ResNet-18 Deepfake Confusion Matrix")
    fig.tight_layout()
    fig.savefig(confusion_matrix_path, dpi=150)
    plt.close(fig)
    print(f"Saved confusion matrix plot to: {confusion_matrix_path}")

    misclassified = [
        (test_dataset.samples[i][0], idx_to_class[all_targets[i]], idx_to_class[all_preds[i]], all_fake_probs[i])
        for i in range(len(all_targets))
        if all_targets[i] != all_preds[i]
    ]

    print(f"\n=== Misclassified Examples (showing up to 5 of {len(misclassified)}) ===")
    for path_str, true_lbl, pred_lbl, fake_prob in misclassified[:5]:
        print(
            f"  {path_str} | true={true_lbl} | pred={pred_lbl} | fake_prob={fake_prob:.4f}"
        )


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for model evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate ResNet-18 deepfake model on test set.")
    parser.add_argument("--checkpoint_path", type=Path, default=RESNET18_MODEL_PATH)
    parser.add_argument("--test_dir", type=Path, default=PROCESSED_FRAMES_DIR / "test")
    parser.add_argument(
        "--confusion_matrix_path",
        type=Path,
        default=MODELS_DIR / "resnet18_confusion_matrix.png",
    )
    parser.add_argument("--batch_size", type=int, default=32)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate(
        checkpoint_path=args.checkpoint_path,
        test_dir=args.test_dir,
        confusion_matrix_path=args.confusion_matrix_path,
        batch_size=args.batch_size,
    )

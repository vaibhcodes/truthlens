"""Two-stage ResNet-18 transfer learning script for deepfake image/frame detection."""

import argparse
import random
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from torchvision.models import ResNet18_Weights
from tqdm import tqdm

from config import (
    DEVICE,
    IMAGE_SIZE,
    MODELS_DIR,
    PROCESSED_FRAMES_DIR,
    RANDOM_SEED,
    RESNET18_MODEL_PATH,
)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def _set_seed(seed: int) -> None:
    """Set random seeds for reproducible training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_transforms(image_size: int = IMAGE_SIZE) -> tuple[transforms.Compose, transforms.Compose]:
    """Build train and validation/test torchvision transforms."""
    train_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return train_transform, eval_transform


def build_resnet18_classifier(pretrained: bool = True) -> nn.Module:
    """Create a ResNet-18 model with a Dropout + Linear(512, 2) classification head."""
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(512, 2),
    )
    return model


def _compute_class_weights(targets: list[int], num_classes: int) -> torch.Tensor:
    """Compute inverse-frequency class weights for CrossEntropyLoss."""
    counts = np.bincount(targets, minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    total = float(counts.sum())
    weights = total / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32, device=DEVICE)


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: Adam | None = None,
    desc: str = "Train",
) -> tuple[float, float, float | None]:
    """Run one training or validation epoch and return (loss, accuracy, roc_auc)."""
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    running_loss = 0.0
    all_targets: list[int] = []
    all_preds: list[int] = []
    all_probs_pos: list[float] = []

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for images, labels in tqdm(loader, desc=desc, leave=False):
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            if is_train:
                optimizer.zero_grad()

            logits = model(images)
            loss = criterion(logits, labels)

            if is_train:
                loss.backward()
                optimizer.step()

            running_loss += float(loss.item()) * images.size(0)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)

            all_targets.extend(labels.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())
            all_probs_pos.extend(probs[:, 1].detach().cpu().tolist())

    avg_loss = running_loss / max(len(all_targets), 1)
    acc = float(accuracy_score(all_targets, all_preds))
    try:
        auc = float(roc_auc_score(all_targets, all_probs_pos))
    except ValueError:
        auc = None
    return avg_loss, acc, auc


def _set_trainable_layers(model: nn.Module, unfreeze_layer4: bool) -> None:
    """Freeze backbone layers; optionally unfreeze ``layer4`` alongside ``fc``."""
    for param in model.parameters():
        param.requires_grad = False
    for param in model.fc.parameters():
        param.requires_grad = True
    if unfreeze_layer4:
        for param in model.layer4.parameters():
            param.requires_grad = True


def train(
    data_dir: Path = PROCESSED_FRAMES_DIR,
    epochs_head: int = 4,
    epochs_finetune: int = 8,
    batch_size: int = 32,
    lr_head: float = 1e-3,
    lr_finetune: float = 1e-4,
    output_path: Path = RESNET18_MODEL_PATH,
) -> None:
    """Train ResNet-18 in two stages and save the best validation checkpoint."""
    _set_seed(RANDOM_SEED)

    train_dir = data_dir / "train"
    val_dir = data_dir / "validation"
    if not train_dir.exists() or not val_dir.exists():
        raise FileNotFoundError(
            f"Expected 'train' and 'validation' directories inside {data_dir}. "
            "Run preprocessing/extract_frames.py first."
        )

    train_transform, eval_transform = build_transforms(IMAGE_SIZE)
    train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
    val_dataset = datasets.ImageFolder(val_dir, transform=eval_transform)

    if train_dataset.class_to_idx != val_dataset.class_to_idx:
        raise ValueError(
            f"Class mapping mismatch: train={train_dataset.class_to_idx}, "
            f"val={val_dataset.class_to_idx}"
        )

    print(f"Using device: {DEVICE}")
    print(f"Class-to-index mapping: {train_dataset.class_to_idx}")
    print(f"Train samples: {len(train_dataset)}, Validation samples: {len(val_dataset)}")

    num_workers = 2 if torch.cuda.is_available() else 0
    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    class_weights = _compute_class_weights(train_dataset.targets, len(train_dataset.classes))
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    model = build_resnet18_classifier(pretrained=True).to(DEVICE)

    best_score = -1.0
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def maybe_save_checkpoint(stage_name: str, epoch: int, val_loss: float, val_acc: float, val_auc: float | None) -> None:
        nonlocal best_score
        score = val_auc if val_auc is not None else val_acc
        auc_str = f"{val_auc:.4f}" if val_auc is not None else "N/A"
        print(
            f"[{stage_name} Epoch {epoch}] "
            f"val_loss={val_loss:.4f} | val_acc={val_acc:.4f} | val_auc={auc_str}"
        )
        if score > best_score:
            best_score = score
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "class_to_idx": train_dataset.class_to_idx,
                "val_metrics": {
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "val_auc": val_auc,
                    "stage": stage_name,
                    "epoch": epoch,
                },
            }
            torch.save(checkpoint, output_path)
            print(f"  -> Saved new best checkpoint to {output_path} (score={best_score:.4f})")

    # Stage 1: Train classification head only
    print("\n=== Stage 1: Training Classification Head ===")
    _set_trainable_layers(model, unfreeze_layer4=False)
    optimizer_head = Adam(model.fc.parameters(), lr=lr_head)

    for epoch in range(1, epochs_head + 1):
        tr_loss, tr_acc, _ = _run_epoch(
            model, train_loader, criterion, optimizer_head, desc=f"Head {epoch}/{epochs_head}"
        )
        print(f"[Head Epoch {epoch}] train_loss={tr_loss:.4f} | train_acc={tr_acc:.4f}")
        val_loss, val_acc, val_auc = _run_epoch(
            model, val_loader, criterion, optimizer=None, desc="Val"
        )
        maybe_save_checkpoint("head", epoch, val_loss, val_acc, val_auc)

    # Stage 2: Unfreeze layer4 + fc and fine-tune
    print("\n=== Stage 2: Fine-tuning layer4 + fc ===")
    _set_trainable_layers(model, unfreeze_layer4=True)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer_ft = Adam(trainable_params, lr=lr_finetune)
    scheduler = ReduceLROnPlateau(optimizer_ft, mode="max", factor=0.5, patience=2)

    for epoch in range(1, epochs_finetune + 1):
        tr_loss, tr_acc, _ = _run_epoch(
            model, train_loader, criterion, optimizer_ft, desc=f"Finetune {epoch}/{epochs_finetune}"
        )
        print(f"[Finetune Epoch {epoch}] train_loss={tr_loss:.4f} | train_acc={tr_acc:.4f}")
        val_loss, val_acc, val_auc = _run_epoch(
            model, val_loader, criterion, optimizer=None, desc="Val"
        )
        scheduler.step(val_auc if val_auc is not None else val_acc)
        maybe_save_checkpoint("finetune", epoch, val_loss, val_acc, val_auc)

    print(f"\nTraining complete. Best validation score: {best_score:.4f}")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for ResNet-18 training."""
    parser = argparse.ArgumentParser(description="Train ResNet-18 deepfake classifier.")
    parser.add_argument("--data_dir", type=Path, default=PROCESSED_FRAMES_DIR)
    parser.add_argument("--epochs_head", type=int, default=4)
    parser.add_argument("--epochs_finetune", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr_head", type=float, default=1e-3)
    parser.add_argument("--lr_finetune", type=float, default=1e-4)
    parser.add_argument("--output_path", type=Path, default=RESNET18_MODEL_PATH)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        data_dir=args.data_dir,
        epochs_head=args.epochs_head,
        epochs_finetune=args.epochs_finetune,
        batch_size=args.batch_size,
        lr_head=args.lr_head,
        lr_finetune=args.lr_finetune,
        output_path=args.output_path,
    )

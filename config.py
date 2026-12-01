"""Centralized configuration for TruthLens."""

from pathlib import Path
import torch

# Base directory
BASE_DIR = Path(__file__).resolve().parent

# Directory paths
DATASETS_DIR = BASE_DIR / "datasets"
FACEFORENSICS_DIR = DATASETS_DIR / "faceforensics"
LIAR_DIR = DATASETS_DIR / "liar"
PROCESSED_FRAMES_DIR = BASE_DIR / "processed_frames"
MODELS_DIR = BASE_DIR / "models"

# Default model artifact paths
RESNET18_MODEL_PATH = MODELS_DIR / "resnet18_deepfake.pth"
TEXT_MODEL_PATH = MODELS_DIR / "text_classifier.pkl"
TEXT_VECTORIZER_PATH = MODELS_DIR / "text_vectorizer.pkl"

# Image & video processing settings
IMAGE_SIZE = 224
DEFAULT_NUM_FRAMES = 16

# Training settings
BATCH_SIZE = 16
RANDOM_SEED = 42

# Device auto-detection
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

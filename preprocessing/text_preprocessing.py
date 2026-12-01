"""Text cleaning and LIAR dataset loading utilities for misinformation detection."""

from pathlib import Path
import io
import math
import re
from typing import Any
import urllib.request
import zipfile

import pandas as pd
from datasets import load_dataset

from config import LIAR_DIR

LIAR_DATASET_URL = "https://www.cs.ucsb.edu/~william/data/liar_dataset.zip"

LIAR_LABELS = [
    "false",
    "half-true",
    "mostly-true",
    "true",
    "barely-true",
    "pants-fire",
]


def clean_text(text: Any) -> str:
    """Clean and normalize input text for NLP classification.

    Handles None/NaN safely, lowercases, removes URLs, stray punctuation,
    and collapses extra whitespace while preserving meaningful words.

    Args:
        text: Raw input text (or None/NaN).

    Returns:
        Cleaned text string.
    """
    if text is None:
        return ""
    if isinstance(text, float) and math.isnan(text):
        return ""
    if pd.isna(text):
        return ""

    cleaned = str(text).lower()
    # Remove URLs
    cleaned = re.sub(r"https?://\S+|www\.\S+", " ", cleaned)
    # Remove stray punctuation while preserving alphanumeric words and internal apostrophes
    cleaned = re.sub(r"[^a-z0-9\s']", " ", cleaned)
    cleaned = re.sub(r"(?<!\w)'|'(?!\w)", " ", cleaned)
    # Collapse extra whitespace
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _extract_label_names(split_dataset: Any) -> list[str]:
    """Extract ordered label names from a Hugging Face dataset split."""
    label_feature = split_dataset.features.get("label")
    names = getattr(label_feature, "names", None)
    if names and len(names) == len(LIAR_LABELS):
        return list(names)
    return LIAR_LABELS


def _load_local_liar_tsv(tsv_path: Path) -> pd.DataFrame:
    """Load a local LIAR TSV split file into a DataFrame with statement and label."""
    df = pd.read_csv(
        tsv_path,
        sep="\t",
        header=None,
        usecols=[1, 2],
        names=["label", "statement"],
        quoting=3,
    )
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df = df[df["label"].isin(LIAR_LABELS)].copy()
    df["statement"] = df["statement"].fillna("").astype(str)
    return df[["statement", "label"]].reset_index(drop=True)


def _download_liar_tsvs(local_dir: Path) -> None:
    """Download and extract official LIAR TSV splits into ``local_dir``."""
    local_dir.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(LIAR_DATASET_URL, timeout=30) as response:
        archive_bytes = response.read()
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as zf:
        for split_file in ("train.tsv", "valid.tsv", "test.tsv"):
            target_path = local_dir / split_file
            if not target_path.exists():
                target_path.write_bytes(zf.read(split_file))


def load_liar_dataset(
    local_dir: Path = LIAR_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the official LIAR train, validation, and test splits.

    Attempts to load ``ucsbnlp/liar`` from Hugging Face first, then checks for
    local ``train.tsv``, ``valid.tsv``, and ``test.tsv`` files in ``local_dir``,
    and otherwise downloads the official LIAR archive into ``local_dir``.

    Args:
        local_dir: Directory containing fallback local LIAR TSV files.

    Returns:
        Tuple of ``(train_df, val_df, test_df)`` DataFrames with columns
        ``["statement", "label"]`` where ``label`` is one of the 6 official classes.
    """
    try:
        dataset = load_dataset("ucsbnlp/liar")
        label_names = _extract_label_names(dataset["train"])

        splits: list[pd.DataFrame] = []
        for split_name in ("train", "validation", "test"):
            df = dataset[split_name].to_pandas()[["statement", "label"]].copy()
            df["label"] = df["label"].map(lambda idx: label_names[int(idx)])
            df["statement"] = df["statement"].fillna("").astype(str)
            splits.append(df.reset_index(drop=True))
        return splits[0], splits[1], splits[2]
    except Exception as hf_error:
        train_tsv = local_dir / "train.tsv"
        valid_tsv = local_dir / "valid.tsv"
        test_tsv = local_dir / "test.tsv"
        if not (train_tsv.exists() and valid_tsv.exists() and test_tsv.exists()):
            try:
                _download_liar_tsvs(local_dir)
            except Exception as download_error:
                raise RuntimeError(
                    "Failed to load LIAR dataset from Hugging Face ('ucsbnlp/liar') and "
                    f"failed to download local TSV files into {local_dir}."
                ) from (download_error or hf_error)

        return (
            _load_local_liar_tsv(train_tsv),
            _load_local_liar_tsv(valid_tsv),
            _load_local_liar_tsv(test_tsv),
        )

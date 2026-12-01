"""Training script for the NLP misinformation text classifier on the LIAR dataset."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score

from config import MODELS_DIR, RANDOM_SEED, TEXT_MODEL_PATH, TEXT_VECTORIZER_PATH
from preprocessing.text_preprocessing import LIAR_LABELS, clean_text, load_liar_dataset


def _evaluate_split(
    split_name: str,
    model: LogisticRegression,
    features,
    labels,
) -> None:
    """Compute and print evaluation metrics for a dataset split."""
    preds = model.predict(features)
    acc = accuracy_score(labels, preds)
    macro_f1 = f1_score(labels, preds, average="macro", zero_division=0)
    print(f"\n=== {split_name} Evaluation ===")
    print(f"Accuracy : {acc:.4f}")
    print(f"Macro F1 : {macro_f1:.4f}")
    print("\nClassification Report:")
    print(
        classification_report(
            labels,
            preds,
            labels=LIAR_LABELS,
            zero_division=0,
        )
    )


def train() -> None:
    """Load LIAR splits, train TF-IDF + LogisticRegression, evaluate, and save artifacts."""
    print("Loading LIAR dataset...")
    train_df, val_df, test_df = load_liar_dataset()

    print(
        f"Loaded splits -> train: {len(train_df)}, "
        f"validation: {len(val_df)}, test: {len(test_df)}"
    )

    X_train_text = train_df["statement"].map(clean_text)
    y_train = train_df["label"]

    X_val_text = val_df["statement"].map(clean_text)
    y_val = val_df["label"]

    X_test_text = test_df["statement"].map(clean_text)
    y_test = test_df["label"]

    vectorizer = TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2),
        stop_words="english",
    )
    X_train = vectorizer.fit_transform(X_train_text)
    X_val = vectorizer.transform(X_val_text)
    X_test = vectorizer.transform(X_test_text)

    classifier = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=RANDOM_SEED,
    )
    print("Training LogisticRegression classifier...")
    classifier.fit(X_train, y_train)

    _evaluate_split("Validation", classifier, X_val, y_val)
    _evaluate_split("Test", classifier, X_test, y_test)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(classifier, TEXT_MODEL_PATH)
    joblib.dump(vectorizer, TEXT_VECTORIZER_PATH)
    print(f"Saved classifier to: {TEXT_MODEL_PATH}")
    print(f"Saved vectorizer to: {TEXT_VECTORIZER_PATH}")


if __name__ == "__main__":
    train()

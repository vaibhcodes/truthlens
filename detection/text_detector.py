"""Text misinformation detection using the trained TF-IDF + LogisticRegression model."""

from pathlib import Path
from typing import Any

import joblib

from config import TEXT_MODEL_PATH, TEXT_VECTORIZER_PATH
from preprocessing.text_preprocessing import LIAR_LABELS, clean_text

_VERDICT_GROUP_MAP = {
    "true": "Likely Reliable",
    "mostly-true": "Likely Reliable",
    "half-true": "Mixed / Unclear",
    "barely-true": "Mixed / Unclear",
    "false": "Likely Misleading",
    "pants-fire": "Likely Misleading",
}


class TextDetector:
    """Misinformation detector for short claims, headlines, and statements."""

    def __init__(
        self,
        model_path: Path = TEXT_MODEL_PATH,
        vectorizer_path: Path = TEXT_VECTORIZER_PATH,
    ) -> None:
        """Load the trained text classifier and TF-IDF vectorizer once.

        Args:
            model_path: Path to the saved classifier pickle.
            vectorizer_path: Path to the saved TF-IDF vectorizer pickle.
        """
        model_path = Path(model_path)
        vectorizer_path = Path(vectorizer_path)

        if not model_path.exists():
            raise FileNotFoundError(
                f"Text classifier not found at {model_path}. "
                "Run `python training/train_text_model.py` first."
            )
        if not vectorizer_path.exists():
            raise FileNotFoundError(
                f"Text vectorizer not found at {vectorizer_path}. "
                "Run `python training/train_text_model.py` first."
            )

        self.classifier = joblib.load(model_path)
        self.vectorizer = joblib.load(vectorizer_path)

    def predict(self, statement: str) -> dict[str, Any]:
        """Predict truthfulness class and confidence for a text statement.

        Args:
            statement: Input claim or statement to evaluate.

        Returns:
            Dictionary with keys ``label``, ``confidence`` (0-100 float),
            ``probabilities`` (dict of all 6 class probabilities), and
            ``verdict_group``.
        """
        cleaned = clean_text(statement)
        features = self.vectorizer.transform([cleaned])
        probs = self.classifier.predict_proba(features)[0]
        classes = list(self.classifier.classes_)

        prob_map = {cls: round(float(prob), 4) for cls, prob in zip(classes, probs)}
        # Ensure all 6 official LIAR classes are present in the returned dict
        ordered_probs = {cls: prob_map.get(cls, 0.0) for cls in LIAR_LABELS}

        best_idx = int(probs.argmax())
        label = str(classes[best_idx])
        confidence = round(float(probs[best_idx]) * 100.0, 2)
        verdict_group = _VERDICT_GROUP_MAP.get(label, "Mixed / Unclear")

        return {
            "label": label,
            "confidence": confidence,
            "probabilities": ordered_probs,
            "verdict_group": verdict_group,
        }

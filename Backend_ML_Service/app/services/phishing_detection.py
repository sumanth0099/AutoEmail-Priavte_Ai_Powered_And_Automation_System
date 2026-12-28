"""Operation C: Phishing Detection using TF-IDF + Logistic Regression."""

from pathlib import Path
from typing import List

from app.services.sklearn_base import SklearnTextModelService


class PhishingDetectionService(SklearnTextModelService):
    """Computes a 0-100 phishing probability score without extra labels."""

    def __init__(self, model_path: Path) -> None:
        super().__init__(
            model_name="Phishing Detection (TF-IDF + Logistic Regression)",
            model_path=model_path,
            train_hint="python -m training.train_phishing",
        )

    def predict_batch(self, texts: List[str]) -> List[float]:
        """Return a phishing probability score between 0.0 and 100.0 per email."""
        if not texts:
            return []
        probs, classes = self.predict_proba_batch(texts)
        positive_idx = self._resolve_phishing_class_index(classes)
        scores = probs[:, positive_idx] * 100.0
        return [round(float(max(0.0, min(100.0, score))), 2) for score in scores]

    @staticmethod
    def _resolve_phishing_class_index(classes) -> int:
        for idx, label in enumerate(classes):
            normalized = str(label).strip().lower()
            if normalized in {"1", "true", "phishing", "spam", "malicious"}:
                return idx
        raise ValueError(
            f"Unable to locate positive phishing class in model classes: {list(classes)}"
        )

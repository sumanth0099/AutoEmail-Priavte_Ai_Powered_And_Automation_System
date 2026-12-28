"""Operation A: Email Classification using TF-IDF + Logistic Regression."""

from pathlib import Path
from typing import List, Tuple

import numpy as np

from app.services.sklearn_base import SklearnTextModelService

EMAIL_CATEGORIES = (
    "SALES",
    "SUPPORT",
    "FINANCE",
    "HR",
    "RECRUITMENT",
    "EDUCATION",
    "GENERAL",
)


class EmailClassificationService(SklearnTextModelService):
    """Classifies emails into business categories and returns confidence scores."""

    def __init__(self, model_path: Path) -> None:
        super().__init__(
            model_name="Email Classification (TF-IDF + Logistic Regression)",
            model_path=model_path,
            train_hint="python -m training.train_classification",
        )

    def predict_batch(self, texts: List[str]) -> List[Tuple[str, float]]:
        """Predict (email_category, classification_confidence) for a batch of emails."""
        if not texts:
            return []
        probs, classes = self.predict_proba_batch(texts)
        best_indices = np.argmax(probs, axis=1)
        results: List[Tuple[str, float]] = []
        for row_idx, class_idx in enumerate(best_indices):
            category = str(classes[class_idx]).upper()
            confidence = round(float(probs[row_idx, class_idx]), 4)
            results.append((category, confidence))
        return results

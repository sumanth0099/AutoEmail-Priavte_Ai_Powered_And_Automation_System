"""Operation B: Priority Prediction using TF-IDF + Random Forest Classifier."""

from pathlib import Path
from typing import List

import numpy as np

from app.services.sklearn_base import SklearnTextModelService

PRIORITY_LEVELS = ("CRITICAL", "HIGH", "MEDIUM", "LOW")


class PriorityPredictionService(SklearnTextModelService):
    """Predicts email priority (CRITICAL, HIGH, MEDIUM, LOW) for a batch of emails."""

    def __init__(self, model_path: Path) -> None:
        super().__init__(
            model_name="Priority Prediction (TF-IDF + Random Forest)",
            model_path=model_path,
            train_hint="python -m training.train_priority",
        )

    def predict_batch(self, texts: List[str]) -> List[str]:
        """Predict priority labels for a batch of emails."""
        if not texts:
            return []
        probs, classes = self.predict_proba_batch(texts)
        best_indices = np.argmax(probs, axis=1)
        return [str(classes[idx]).upper() for idx in best_indices]

"""Shared loader and batch inference helper for saved Scikit-learn pipelines."""

import logging
from pathlib import Path
from typing import Any, List, Optional, Tuple

import joblib
import numpy as np

logger = logging.getLogger(__name__)


class ModelNotLoadedError(RuntimeError):
    """Raised when inference is requested before a trained model artifact exists."""


class SklearnTextModelService:
    """Base wrapper for a saved Scikit-learn text classification pipeline."""

    def __init__(self, model_name: str, model_path: Path, train_hint: str) -> None:
        self.model_name = model_name
        self.model_path = model_path
        self.train_hint = train_hint
        self._pipeline: Optional[Any] = None

    @property
    def is_loaded(self) -> bool:
        """Return True if the trained Scikit-learn pipeline is loaded in memory."""
        return self._pipeline is not None

    def load(self) -> bool:
        """Load the saved joblib pipeline if it exists on disk."""
        if not self.model_path.exists():
            logger.warning(
                "%s artifact not found at '%s'. Train it using: %s",
                self.model_name,
                self.model_path,
                self.train_hint,
            )
            self._pipeline = None
            return False

        loaded = joblib.load(self.model_path)
        if not hasattr(loaded, "predict_proba") or not hasattr(loaded, "classes_"):
            raise ValueError(
                f"Invalid model artifact at '{self.model_path}': "
                "expected a Scikit-learn Pipeline supporting predict_proba and classes_."
            )
        self._pipeline = loaded
        logger.info("Loaded %s from '%s'.", self.model_name, self.model_path)
        return True

    def _require_pipeline(self) -> Any:
        if self._pipeline is None:
            raise ModelNotLoadedError(
                f"{self.model_name} is not loaded because '{self.model_path}' was not found. "
                f"Supply the labelled CSV dataset and run: {self.train_hint}"
            )
        return self._pipeline

    def predict_proba_batch(self, texts: List[str]) -> Tuple[np.ndarray, np.ndarray]:
        """Run batched predict_proba and return (probabilities, classes)."""
        pipeline = self._require_pipeline()
        if not texts:
            return np.empty((0, len(pipeline.classes_))), np.asarray(pipeline.classes_)
        probabilities = pipeline.predict_proba(texts)
        return np.asarray(probabilities), np.asarray(pipeline.classes_)

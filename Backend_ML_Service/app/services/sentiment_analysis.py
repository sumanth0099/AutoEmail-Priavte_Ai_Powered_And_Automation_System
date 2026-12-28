"""Operation D: Sentiment Classification using pre-trained 3-class DistilBERT."""

import logging
from typing import List, Optional

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

logger = logging.getLogger(__name__)

VALID_SENTIMENTS = {"POSITIVE", "NEGATIVE", "NEUTRAL"}


class SentimentAnalysisService:
    """Classifies email sentiment as POSITIVE, NEGATIVE, or NEUTRAL via DistilBERT."""

    def __init__(self, model_name: str, batch_size: int = 32) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self._tokenizer = None
        self._model = None
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @property
    def is_loaded(self) -> bool:
        """Return True once tokenizer and model are loaded."""
        return self._tokenizer is not None and self._model is not None

    def load(self) -> None:
        """Load the pre-trained DistilBERT sentiment model once at startup."""
        if self.is_loaded:
            return
        logger.info("Loading DistilBERT sentiment model '%s' on %s...", self.model_name, self._device)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self._model.to(self._device)
        self._model.eval()
        logger.info("Loaded DistilBERT sentiment model '%s'.", self.model_name)

    def predict_batch(self, texts: List[str]) -> List[str]:
        """Predict POSITIVE, NEGATIVE, or NEUTRAL for a batch of combined email texts."""
        if not texts:
            return []
        if not self.is_loaded:
            raise RuntimeError("SentimentAnalysisService model is not loaded.")

        assert self._tokenizer is not None and self._model is not None
        id2label = self._model.config.id2label
        results: List[str] = []

        for start in range(0, len(texts), self.batch_size):
            chunk = [text if text.strip() else " " for text in texts[start : start + self.batch_size]]
            encoded = self._tokenizer(
                chunk,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(self._device)

            with torch.no_grad():
                logits = self._model(**encoded).logits
                predicted_ids = torch.argmax(logits, dim=-1).tolist()

            for label_id in predicted_ids:
                raw_label = str(id2label[label_id]).strip().upper()
                if raw_label not in VALID_SENTIMENTS:
                    raise ValueError(
                        f"Unexpected sentiment label '{raw_label}' from model '{self.model_name}'."
                    )
                results.append(raw_label)

        return results

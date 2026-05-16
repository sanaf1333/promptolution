"""Module for the FirstOccurrencePredictor."""

import re

from typing import TYPE_CHECKING, List, Optional

from promptolution.predictors.base_predictor import BasePredictor

if TYPE_CHECKING:  # pragma: no cover
    from promptolution.llms.base_llm import BaseLLM
    from promptolution.utils.config import ExperimentConfig


class FirstOccurrencePredictor(BasePredictor):
    """A predictor class for classification tasks using language models.

    This class takes a language model and a list of classes, and provides a method
    to predict classes for given prompts and input data. The class labels are extracted
    by matching the words in the prediction with the list of valid class labels.
    The first occurrence of a valid class label in the prediction is used as the predicted class.
    If no valid class label is found, the first class label in the list is used as the default prediction.

    Attributes:
        llm: The language model used for generating predictions.
        classes (List[str]): The list of valid class labels.
        config (ExperimentConfig, optional): Configuration for the classifier, overriding defaults.

    Inherits from:
        BasePredictor: The base class for predictors in the promptolution library.
    """

    def __init__(self, llm: "BaseLLM", classes: List[str], config: Optional["ExperimentConfig"] = None) -> None:
        """Initialize the FirstOccurrencePredictor.

        Args:
            llm: The language model to use for predictions.
            classes (List[str]): The list of valid class labels.
            config (ExperimentConfig, optional): Configuration for the classifier, overriding defaults.
        """
        self.classes = [str(c).strip().casefold() for c in classes]
        self._normalized_to_class = {self._normalize_text(label): label for label in self.classes}
        # Prefer longer labels first so "no emotion" is matched before "emotion".
        self._sorted_normalized_labels = sorted(self._normalized_to_class, key=len, reverse=True)

        self.extraction_description = (
            f"The task is to classify the texts into one of those classes: {', '.join(classes)}."
            "The first occurrence of a valid class label in the prediction is used as the predicted class."
        )

        super().__init__(llm, config)

    def _extract_preds(self, preds: List[str]) -> List[str]:
        """Extract class labels from the predictions, based on the list of valid class labels.

        Args:
            preds: The raw predictions from the language model.
        """
        result = []
        for pred in preds:
            result.append(self._extract_single_prediction(pred))

        return result

    @staticmethod
    def _normalize_text(text: str) -> str:
        """Normalize text for robust label matching across Urdu, Roman Urdu, and numeric labels."""
        text = str(text).casefold().replace("-", " ").replace("_", " ")
        text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
        text = re.sub(r"\s+", " ", text, flags=re.UNICODE).strip()
        return text

    def _extract_single_prediction(self, pred: str) -> str:
        """Extract the most likely class label from a raw LLM response."""
        normalized_pred = self._normalize_text(pred)
        if not normalized_pred:
            return self.classes[0]

        if normalized_pred in self._normalized_to_class:
            return self._normalized_to_class[normalized_pred]

        # Check the first non-empty line first because thesis prompts ask for a label-only answer.
        first_line = self._normalize_text(pred.splitlines()[0] if pred.splitlines() else pred)
        if first_line in self._normalized_to_class:
            return self._normalized_to_class[first_line]

        for normalized_label in self._sorted_normalized_labels:
            pattern = rf"(?<!\w){re.escape(normalized_label)}(?!\w)"
            if re.search(pattern, normalized_pred, flags=re.UNICODE):
                return self._normalized_to_class[normalized_label]

        tokens = normalized_pred.split()
        for token in tokens:
            if token in self._normalized_to_class:
                return self._normalized_to_class[token]

        return self.classes[0]

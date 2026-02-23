"""Base adapter ABC for SAM-Bench evaluation.

All model adapters inherit from BaseAdapter and implement generate().
The predict() template method handles prompt building, generation,
and output parsing with error handling.
"""

from abc import ABC, abstractmethod
from typing import Any

from evaluation.prompts.templates import build_prompt
from evaluation.parsing.output_parser import parse_prediction


class BaseAdapter(ABC):
    """Abstract base class for model adapters.

    Subclasses must implement generate(). The predict() method provides
    a complete pipeline: prompt building -> generation -> parsing.

    Adapters that operate on structured data directly (like baselines)
    can override predict() instead of generate().
    """

    def setup(self) -> None:
        """Optional setup hook (e.g., load model weights)."""

    def teardown(self) -> None:
        """Optional teardown hook (e.g., free GPU memory)."""

    @abstractmethod
    def generate(self, prompt: str) -> str:
        """Generate a text response from a prompt.

        Args:
            prompt: The complete prompt string.

        Returns:
            Raw text response from the model.
        """

    def predict(self, task: dict) -> dict[str, Any]:
        """Produce a prediction for a single task.

        Builds the prompt, calls generate(), and parses the output.
        Returns {} on any failure (scored as 0, never crashes).

        Args:
            task: Task dict with task_type, input_data, etc.

        Returns:
            Prediction dict matching the evaluator's expected format.
        """
        try:
            task_type = task["task_type"]
            input_data = task["input_data"]
            prompt = build_prompt(task_type, input_data)
            raw_output = self.generate(prompt)
            return parse_prediction(task_type, raw_output)
        except Exception:
            return {}

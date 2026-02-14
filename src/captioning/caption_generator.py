"""Caption generation using Qwen2.5-VL vision-language model.

Generates natural language descriptions of video clips by processing
representative frames through the Qwen2.5-VL-7B-Instruct model.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class CaptionGenerator:
    """Generates captions for video clip windows using a vision-language model.

    Processes batches of frame windows through the Qwen2.5-VL model to
    produce natural language descriptions of the visual content.

    Args:
        model_dir: Directory containing Qwen VL model weights.
        model_variant: Model variant identifier.
        caption_batch_size: Number of windows to process per batch.
        fp8: Enable FP8 quantization for reduced memory usage.
        max_output_tokens: Maximum tokens in generated captions.

    Example:
        >>> generator = CaptionGenerator(model_dir="models/qwen_vl")
        >>> generator.setup()
        >>> captions = generator.generate(windows)
    """

    def __init__(
        self,
        model_dir: str = "models/qwen_vl",
        model_variant: str = "qwen",
        caption_batch_size: int = 16,
        fp8: bool = False,
        max_output_tokens: int = 512,
    ) -> None:
        self.model_dir = model_dir
        self.model_variant = model_variant
        self.caption_batch_size = caption_batch_size
        self.fp8 = fp8
        self.max_output_tokens = max_output_tokens
        self._model = None

    def setup(self) -> None:
        """Initialize the Qwen VL model.

        Downloads model weights if not present and loads the model
        onto GPU.

        Raises:
            ImportError: If model dependencies are unavailable.
        """
        try:
            from nemo_curator.models.qwen_vl import QwenVL

            self._model = QwenVL(
                model_dir=self.model_dir,
                fp8=self.fp8,
                max_output_tokens=self.max_output_tokens,
            )
            logger.info("Qwen VL model loaded from %s", self.model_dir)
        except ImportError:
            logger.warning(
                "Qwen VL model not available. Install nemo_curator with "
                "video support: pip install nemo_curator[video]"
            )
            raise

    def generate(self, windows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Generate captions for a list of frame windows.

        Args:
            windows: List of window dictionaries from CaptionPreparer,
                each containing "frames" and "prompt" keys.

        Returns:
            Updated window dictionaries with "caption" key added.
        """
        if self._model is None:
            raise RuntimeError("Model not initialized. Call setup() first.")

        for i in range(0, len(windows), self.caption_batch_size):
            batch = windows[i : i + self.caption_batch_size]
            self._generate_batch(batch)

        successful = sum(1 for w in windows if w.get("caption"))
        logger.info(
            "Generated %d/%d captions (model=%s, batch_size=%d)",
            successful,
            len(windows),
            self.model_variant,
            self.caption_batch_size,
        )
        return windows

    def _generate_batch(self, batch: list[dict[str, Any]]) -> None:
        """Generate captions for a batch of windows.

        Args:
            batch: List of window dictionaries to process.
        """
        inputs = []
        for window in batch:
            inputs.append({
                "frames": window["frames"],
                "prompt": window["prompt"],
            })

        try:
            outputs = self._model.generate(inputs)
            for window, caption in zip(batch, outputs):
                window["caption"] = {self.model_variant: caption}
        except Exception as e:
            logger.error("Caption generation failed for batch: %s", e)
            for window in batch:
                window["caption"] = {self.model_variant: ""}
                window.setdefault("errors", {})["caption_generation"] = str(e)

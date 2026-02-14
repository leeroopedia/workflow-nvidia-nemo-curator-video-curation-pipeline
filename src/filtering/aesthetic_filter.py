"""CLIP-based aesthetic quality filtering for video clips.

Uses CLIP ViT-L/14 embeddings with a trained aesthetic scorer MLP to
evaluate the visual appeal of video clip frames and filter clips below
a quality threshold.
"""

from __future__ import annotations

import logging
from typing import Any, Literal

import numpy as np

logger = logging.getLogger(__name__)


class AestheticFilter:
    """Filters video clips based on aesthetic quality scores.

    Evaluates the visual quality of each clip by scoring its representative
    frames using a CLIP-based aesthetic model, then applying a threshold
    to filter low-quality clips.

    Args:
        model_dir: Directory containing CLIP aesthetic model weights.
        score_threshold: Minimum aesthetic score to keep a clip (0.0 to 1.0).
        reduction: How to aggregate per-frame scores into a clip score:
            - "mean": Average of all frame scores.
            - "min": Minimum frame score (conservative).
        target_fps: Frame rate for aesthetic evaluation frames.

    Example:
        >>> aesthetic_filter = AestheticFilter(score_threshold=0.5)
        >>> aesthetic_filter.setup()
        >>> results = aesthetic_filter.filter_clips(clips_with_frames)
    """

    def __init__(
        self,
        model_dir: str = "models/clip_aesthetic",
        score_threshold: float = 0.5,
        reduction: Literal["mean", "min"] = "min",
        target_fps: float = 1.0,
    ) -> None:
        self.model_dir = model_dir
        self.score_threshold = score_threshold
        self.reduction = reduction
        self.target_fps = target_fps
        self._model = None

    def setup(self) -> None:
        """Initialize the CLIP aesthetic scoring model.

        Loads the CLIP ViT-L/14 backbone and aesthetic MLP head.

        Raises:
            ImportError: If torch or CLIP model dependencies are unavailable.
        """
        try:
            import torch
            from nemo_curator.models.aesthetics import AestheticScorer

            device = "cuda" if torch.cuda.is_available() else "cpu"
            self._model = AestheticScorer(model_dir=self.model_dir)
            self._model.to(device)
            self._model.eval()
            logger.info("Aesthetic scorer loaded on %s", device)
        except ImportError:
            logger.warning(
                "Aesthetic scorer not available. Install nemo_curator with "
                "video support: pip install nemo_curator[video]"
            )
            raise

    def filter_clips(
        self, clips: list[dict[str, Any]]
    ) -> dict[str, list[dict[str, Any]]]:
        """Score and filter clips by aesthetic quality.

        Args:
            clips: List of clip dictionaries. Each must contain a "frames"
                key with numpy array [N, H, W, 3].

        Returns:
            Dictionary with "kept" and "filtered" lists. Each clip has
            "aesthetic_score" added.
        """
        kept = []
        filtered = []

        for clip in clips:
            frames = clip.get("frames")
            if frames is None or len(frames) == 0:
                clip["aesthetic_score"] = 0.0
                filtered.append(clip)
                continue

            score = self._score_clip(frames)
            clip["aesthetic_score"] = float(score)

            if score >= self.score_threshold:
                kept.append(clip)
            else:
                filtered.append(clip)

        logger.info(
            "Aesthetic filter: kept %d, filtered %d (threshold=%.2f, reduction=%s)",
            len(kept),
            len(filtered),
            self.score_threshold,
            self.reduction,
        )
        return {"kept": kept, "filtered": filtered}

    def _score_clip(self, frames: np.ndarray) -> float:
        """Compute the aesthetic score for a clip's frames.

        Args:
            frames: Clip frames [N, H, W, 3] as uint8.

        Returns:
            Aggregated aesthetic score.
        """
        if self._model is None:
            raise RuntimeError("Model not initialized. Call setup() first.")

        import torch

        device = next(self._model.parameters()).device

        # Preprocess frames for CLIP
        frame_tensors = torch.from_numpy(frames).float().permute(0, 3, 1, 2) / 255.0
        frame_tensors = frame_tensors.to(device)

        with torch.no_grad():
            scores = self._model(frame_tensors).cpu().numpy().flatten()

        if self.reduction == "mean":
            return float(np.mean(scores))
        elif self.reduction == "min":
            return float(np.min(scores))
        else:
            return float(np.mean(scores))

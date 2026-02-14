"""Motion-based clip filtering using motion vector analysis.

Analyzes motion vectors from video codec metadata to detect and filter
out static or nearly-static clips that lack meaningful visual content.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class MotionFilter:
    """Filters video clips based on motion vector analysis.

    Computes motion scores from decoded motion vectors and filters clips
    that fall below configurable thresholds. Two complementary metrics
    are used:
    - **Global mean**: Average motion magnitude across the entire clip.
    - **Per-patch minimum**: Minimum motion in any 256-pixel patch,
      detecting clips where most of the frame is static.

    Args:
        global_mean_threshold: Minimum global mean motion score. Clips
            below this threshold are filtered as static.
        per_patch_min_256_threshold: Minimum per-patch motion score.
        score_only: If True, compute scores without filtering.
        batch_size: Number of motion frames to process per batch.

    Example:
        >>> motion_filter = MotionFilter(global_mean_threshold=0.001)
        >>> results = motion_filter.filter_clips(clips_with_motion_data)
        >>> print(f"Kept {len(results['kept'])} / {len(clips_with_motion_data)} clips")
    """

    def __init__(
        self,
        global_mean_threshold: float = 0.00098,
        per_patch_min_256_threshold: float = 0.000001,
        score_only: bool = False,
        batch_size: int = 256,
    ) -> None:
        self.global_mean_threshold = global_mean_threshold
        self.per_patch_min_256_threshold = per_patch_min_256_threshold
        self.score_only = score_only
        self.batch_size = batch_size

    def filter_clips(
        self, clips: list[dict[str, Any]]
    ) -> dict[str, list[dict[str, Any]]]:
        """Score and optionally filter clips by motion content.

        Args:
            clips: List of clip dictionaries. Each must contain a "frames"
                key with a numpy array [N, H, W, 3] of decoded frames.

        Returns:
            Dictionary with "kept" and "filtered" lists of clips.
            Each clip has "motion_score_global_mean" and
            "motion_score_per_patch_min_256" added.
        """
        kept = []
        filtered = []

        for clip in clips:
            frames = clip.get("frames")
            if frames is None or len(frames) < 2:
                clip["motion_score_global_mean"] = 0.0
                clip["motion_score_per_patch_min_256"] = 0.0
                if not self.score_only:
                    filtered.append(clip)
                else:
                    kept.append(clip)
                continue

            global_mean, patch_min = self._compute_motion_scores(frames)
            clip["motion_score_global_mean"] = float(global_mean)
            clip["motion_score_per_patch_min_256"] = float(patch_min)

            if self.score_only:
                kept.append(clip)
            elif (
                global_mean >= self.global_mean_threshold
                and patch_min >= self.per_patch_min_256_threshold
            ):
                kept.append(clip)
            else:
                filtered.append(clip)

        logger.info(
            "Motion filter: kept %d, filtered %d (threshold: global_mean=%.6f, patch_min=%.8f)",
            len(kept),
            len(filtered),
            self.global_mean_threshold,
            self.per_patch_min_256_threshold,
        )
        return {"kept": kept, "filtered": filtered}

    def _compute_motion_scores(
        self, frames: np.ndarray
    ) -> tuple[float, float]:
        """Compute motion scores from consecutive frame differences.

        Uses absolute pixel differences between consecutive frames as a
        proxy for motion vectors when actual codec motion data is unavailable.

        Args:
            frames: Video frames [N, H, W, 3] as uint8.

        Returns:
            Tuple of (global_mean_score, per_patch_min_256_score).
        """
        # Compute frame differences
        diffs = np.abs(
            frames[1:].astype(np.float32) - frames[:-1].astype(np.float32)
        )

        # Global mean: average magnitude across all pixels and frames
        global_mean = float(np.mean(diffs)) / 255.0

        # Per-patch minimum: divide into 256-pixel patches, find minimum
        # mean motion across all patches
        h, w = diffs.shape[1], diffs.shape[2]
        patch_size = 16  # 16x16 = 256 pixels
        patch_means = []

        for y in range(0, h - patch_size + 1, patch_size):
            for x in range(0, w - patch_size + 1, patch_size):
                patch = diffs[:, y : y + patch_size, x : x + patch_size, :]
                patch_means.append(float(np.mean(patch)) / 255.0)

        per_patch_min = min(patch_means) if patch_means else 0.0

        return global_mean, per_patch_min

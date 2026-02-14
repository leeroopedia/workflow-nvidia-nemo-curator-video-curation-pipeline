"""Caption preparation stage for formatting video frames for VLM input.

Selects representative frames from video clips and formats them with
appropriate prompts for the vision-language model (Qwen2.5-VL).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# Predefined prompt templates for different captioning scenarios
PROMPT_TEMPLATES = {
    "default": (
        "Describe this video clip in detail. Include information about "
        "the visual content, actions, setting, and any notable elements."
    ),
    "av": (
        "Describe this video clip in detail, including both the visual "
        "and audio content. Describe what is happening, the setting, "
        "any speech, music, or sound effects."
    ),
    "av-surveillance": (
        "Describe the activity in this surveillance video clip. "
        "Include details about people, vehicles, actions, and the "
        "environment visible in the footage."
    ),
}


class CaptionPreparer:
    """Prepares video clip frames and prompts for caption generation.

    Splits video clips into windows of frames suitable for the VLM input
    size, creates formatted prompts, and manages the windowing strategy
    to handle clips of varying length.

    Args:
        model_variant: Vision-language model variant (e.g., "qwen").
        prompt_variant: Prompt template key from PROMPT_TEMPLATES, or
            "custom" to use prompt_text directly.
        prompt_text: Custom prompt text. Overrides prompt_variant if set.
        sampling_fps: Frame sampling rate for caption input.
        window_size: Maximum number of frames per captioning window.
        remainder_threshold: Minimum frames for the last window. Windows
            smaller than this are merged with the previous window.

    Example:
        >>> preparer = CaptionPreparer(prompt_variant="default", sampling_fps=2.0)
        >>> windows = preparer.prepare(clip_frames, duration_s=30.0)
    """

    def __init__(
        self,
        model_variant: str = "qwen",
        prompt_variant: str = "default",
        prompt_text: str | None = None,
        sampling_fps: float = 2.0,
        window_size: int = 256,
        remainder_threshold: int = 128,
    ) -> None:
        self.model_variant = model_variant
        self.prompt_variant = prompt_variant
        self.sampling_fps = sampling_fps
        self.window_size = window_size
        self.remainder_threshold = remainder_threshold

        if prompt_text:
            self.prompt = prompt_text
        elif prompt_variant in PROMPT_TEMPLATES:
            self.prompt = PROMPT_TEMPLATES[prompt_variant]
        else:
            raise ValueError(
                f"Unknown prompt_variant '{prompt_variant}'. "
                f"Available: {list(PROMPT_TEMPLATES.keys())}"
            )

    def prepare(
        self,
        frames: np.ndarray,
        clip_duration_s: float,
    ) -> list[dict[str, Any]]:
        """Prepare frames into captioning windows with prompts.

        Splits the clip's frames into fixed-size windows suitable for
        the VLM's context length, and attaches prompt text to each.

        Args:
            frames: Clip frames at the sampling FPS [N, H, W, 3].
            clip_duration_s: Duration of the clip in seconds.

        Returns:
            List of window dictionaries with keys:
                - "frames": numpy array [W, H, W, 3] for this window.
                - "prompt": The formatted prompt text.
                - "window_index": Window index within the clip.
                - "start_s": Window start time in seconds.
                - "end_s": Window end time in seconds.
        """
        num_frames = len(frames)
        if num_frames == 0:
            return []

        windows = []
        window_start = 0
        window_idx = 0
        seconds_per_frame = 1.0 / self.sampling_fps if self.sampling_fps > 0 else 1.0

        while window_start < num_frames:
            window_end = min(window_start + self.window_size, num_frames)
            remaining = num_frames - window_end

            # Merge small remainder with current window
            if 0 < remaining < self.remainder_threshold:
                window_end = num_frames

            window_frames = frames[window_start:window_end]
            start_s = window_start * seconds_per_frame
            end_s = min(window_end * seconds_per_frame, clip_duration_s)

            windows.append({
                "frames": window_frames,
                "prompt": self.prompt,
                "window_index": window_idx,
                "start_s": start_s,
                "end_s": end_s,
            })

            window_start = window_end
            window_idx += 1

        logger.debug(
            "Prepared %d captioning windows from %d frames (%.1fs clip)",
            len(windows),
            num_frames,
            clip_duration_s,
        )
        return windows

"""Fixed-stride clip extraction for uniform video segmentation.

Produces clips of configurable length at regular intervals from a video,
without relying on scene boundary detection.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


class FixedStrideExtractor:
    """Extracts clips at fixed intervals from a video.

    Produces uniform-length clips by striding through the video at a
    configurable interval. Useful when scene detection is not needed
    or as a simpler alternative to TransNetV2.

    Args:
        clip_len_s: Duration of each clip in seconds.
        clip_stride_s: Stride between clip start times in seconds. If equal
            to clip_len_s, clips are non-overlapping.
        min_clip_length_s: Minimum clip duration; the final clip is discarded
            if shorter than this.
        limit_clips: Maximum number of clips to extract. -1 for no limit.

    Example:
        >>> extractor = FixedStrideExtractor(clip_len_s=10.0, clip_stride_s=10.0)
        >>> clips = extractor.extract(fps=30.0, duration_s=120.0)
        >>> print(f"Extracted {len(clips)} clips")
    """

    def __init__(
        self,
        clip_len_s: float = 10.0,
        clip_stride_s: float = 10.0,
        min_clip_length_s: float = 2.0,
        limit_clips: int = -1,
    ) -> None:
        self.clip_len_s = clip_len_s
        self.clip_stride_s = clip_stride_s
        self.min_clip_length_s = min_clip_length_s
        self.limit_clips = limit_clips

    def extract(self, fps: float, duration_s: float) -> list[dict[str, Any]]:
        """Extract fixed-stride clips from a video's timeline.

        Args:
            fps: Frame rate of the video.
            duration_s: Total video duration in seconds.

        Returns:
            List of clip dictionaries with start/end frames and times.
        """
        clips = []
        total_frames = int(duration_s * fps)
        clip_frames = int(self.clip_len_s * fps)
        stride_frames = int(self.clip_stride_s * fps)

        start = 0
        while start < total_frames:
            end = min(start + clip_frames, total_frames)
            clip_duration = (end - start) / fps

            if clip_duration < self.min_clip_length_s:
                break

            clips.append({
                "start_frame": start,
                "end_frame": end,
                "start_s": start / fps,
                "end_s": end / fps,
                "duration_s": clip_duration,
            })

            if 0 < self.limit_clips <= len(clips):
                break

            start += stride_frames

        logger.info(
            "Fixed-stride extraction: %d clips (len=%.1fs, stride=%.1fs) from %.1fs video",
            len(clips),
            self.clip_len_s,
            self.clip_stride_s,
            duration_s,
        )
        return clips

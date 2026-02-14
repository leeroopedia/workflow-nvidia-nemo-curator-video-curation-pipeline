"""Tests for the clip filtering stages."""

import numpy as np
import pytest

from src.filtering.motion_filter import MotionFilter


class TestMotionFilter:
    """Tests for MotionFilter."""

    def test_static_clips_filtered(self):
        """Test that static clips are filtered out."""
        motion = MotionFilter(
            global_mean_threshold=0.001,
            per_patch_min_256_threshold=0.0000001,
        )

        # Create a static clip (all frames identical)
        static_frames = np.zeros((30, 64, 64, 3), dtype=np.uint8)
        static_frames[:] = 128  # constant value

        clips = [{"clip_id": "static", "frames": static_frames}]
        result = motion.filter_clips(clips)

        assert len(result["filtered"]) == 1
        assert len(result["kept"]) == 0

    def test_moving_clips_kept(self):
        """Test that clips with motion are kept."""
        motion = MotionFilter(
            global_mean_threshold=0.001,
            per_patch_min_256_threshold=0.0000001,
        )

        # Create a clip with significant frame-to-frame changes
        frames = np.random.randint(0, 255, (30, 64, 64, 3), dtype=np.uint8)

        clips = [{"clip_id": "moving", "frames": frames}]
        result = motion.filter_clips(clips)

        assert len(result["kept"]) == 1
        assert "motion_score_global_mean" in result["kept"][0]

    def test_score_only_mode(self):
        """Test score-only mode doesn't filter."""
        motion = MotionFilter(score_only=True)

        static_frames = np.zeros((30, 64, 64, 3), dtype=np.uint8)
        clips = [{"clip_id": "static", "frames": static_frames}]
        result = motion.filter_clips(clips)

        # In score-only mode, all clips should be kept
        assert len(result["kept"]) == 1
        assert len(result["filtered"]) == 0

    def test_clips_without_frames(self):
        """Test handling of clips without frame data."""
        motion = MotionFilter()
        clips = [{"clip_id": "no_frames"}]
        result = motion.filter_clips(clips)

        assert len(result["filtered"]) == 1

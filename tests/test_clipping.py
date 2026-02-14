"""Tests for the video clipping stages."""

import pytest

from src.clipping.fixed_stride_extractor import FixedStrideExtractor


class TestFixedStrideExtractor:
    """Tests for FixedStrideExtractor."""

    def test_basic_extraction(self):
        """Test basic non-overlapping clip extraction."""
        extractor = FixedStrideExtractor(
            clip_len_s=10.0,
            clip_stride_s=10.0,
        )
        clips = extractor.extract(fps=30.0, duration_s=60.0)

        assert len(clips) == 6
        assert clips[0]["start_s"] == 0.0
        assert clips[0]["end_s"] == pytest.approx(10.0, abs=0.1)
        assert clips[-1]["end_s"] == pytest.approx(60.0, abs=0.1)

    def test_overlapping_extraction(self):
        """Test overlapping clip extraction."""
        extractor = FixedStrideExtractor(
            clip_len_s=10.0,
            clip_stride_s=5.0,
        )
        clips = extractor.extract(fps=30.0, duration_s=30.0)

        assert len(clips) > 3  # More clips due to overlap
        # Second clip should start at 5s
        assert clips[1]["start_s"] == pytest.approx(5.0, abs=0.1)

    def test_minimum_clip_length(self):
        """Test that short final clips are excluded."""
        extractor = FixedStrideExtractor(
            clip_len_s=10.0,
            clip_stride_s=10.0,
            min_clip_length_s=5.0,
        )
        clips = extractor.extract(fps=30.0, duration_s=23.0)

        # Should have 2 clips (0-10, 10-20) but not 20-23 (too short)
        assert len(clips) == 2

    def test_limit_clips(self):
        """Test clip count limiting."""
        extractor = FixedStrideExtractor(
            clip_len_s=10.0,
            clip_stride_s=10.0,
            limit_clips=3,
        )
        clips = extractor.extract(fps=30.0, duration_s=120.0)
        assert len(clips) == 3

    def test_short_video(self):
        """Test extraction from video shorter than clip length."""
        extractor = FixedStrideExtractor(
            clip_len_s=10.0,
            clip_stride_s=10.0,
            min_clip_length_s=2.0,
        )
        clips = extractor.extract(fps=30.0, duration_s=5.0)
        assert len(clips) == 1
        assert clips[0]["duration_s"] == pytest.approx(5.0, abs=0.1)

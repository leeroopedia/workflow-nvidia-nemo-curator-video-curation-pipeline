"""Video clipping stages for scene detection and clip extraction."""

from src.clipping.transnetv2_extractor import TransNetV2ClipExtractor
from src.clipping.fixed_stride_extractor import FixedStrideExtractor
from src.clipping.clip_transcoder import ClipTranscoder
from src.clipping.frame_extractor import ClipFrameExtractor

__all__ = [
    "TransNetV2ClipExtractor",
    "FixedStrideExtractor",
    "ClipTranscoder",
    "ClipFrameExtractor",
]

"""Clip transcoding using FFmpeg for H.264 encoding.

Transcodes extracted video clips to H.264 MP4 format using either
CPU (libx264) or GPU (NVENC) encoders via FFmpeg subprocess calls.
"""

from __future__ import annotations

import logging
import subprocess
import tempfile
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class ClipTranscoder:
    """Transcodes video clips to H.264 using FFmpeg.

    Takes clip span definitions (start/end times) and a source video,
    then encodes each clip as a standalone H.264 MP4 file or in-memory
    buffer.

    Args:
        encoder: FFmpeg encoder name. Options:
            - "libx264": CPU-based H.264 (default, widely compatible).
            - "libopenh264": Alternative CPU H.264 encoder.
            - "h264_nvenc": NVIDIA GPU-accelerated H.264 encoder.
        encode_batch_size: Number of clips to encode per FFmpeg invocation.
        num_clips_per_chunk: Number of clips per output chunk for downstream
            processing stages.
        use_hwaccel: Enable hardware-accelerated decoding.
        ffmpeg_verbose: Enable FFmpeg verbose output for debugging.

    Example:
        >>> transcoder = ClipTranscoder(encoder="libx264")
        >>> buffers = transcoder.transcode(
        ...     source_path="video.mp4",
        ...     clips=[{"start_s": 0.0, "end_s": 10.0}],
        ... )
    """

    def __init__(
        self,
        encoder: str = "libx264",
        encode_batch_size: int = 16,
        num_clips_per_chunk: int = 32,
        use_hwaccel: bool = False,
        ffmpeg_verbose: bool = False,
    ) -> None:
        self.encoder = encoder
        self.encode_batch_size = encode_batch_size
        self.num_clips_per_chunk = num_clips_per_chunk
        self.use_hwaccel = use_hwaccel
        self.ffmpeg_verbose = ffmpeg_verbose

    def transcode(
        self,
        source_path: str,
        clips: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Transcode clips from a source video.

        Each clip is encoded as a standalone H.264 MP4 and its bytes
        are stored in the clip dictionary under the "buffer" key.

        Args:
            source_path: Path to the source video file.
            clips: List of clip dictionaries with "start_s" and "end_s" keys.

        Returns:
            Updated clip dictionaries with "buffer" (bytes) added.
        """
        results = []
        for i in range(0, len(clips), self.encode_batch_size):
            batch = clips[i : i + self.encode_batch_size]
            encoded = self._encode_batch(source_path, batch)
            results.extend(encoded)

        successful = sum(1 for c in results if c.get("buffer"))
        logger.info(
            "Transcoded %d/%d clips from %s (encoder=%s)",
            successful,
            len(clips),
            Path(source_path).name,
            self.encoder,
        )
        return results

    def _encode_batch(
        self,
        source_path: str,
        clips: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Encode a batch of clips using FFmpeg.

        Args:
            source_path: Path to the source video.
            clips: Batch of clip dictionaries.

        Returns:
            Clips with "buffer" key containing encoded MP4 bytes.
        """
        for clip in clips:
            try:
                clip["buffer"] = self._encode_single_clip(
                    source_path, clip["start_s"], clip["end_s"]
                )
            except Exception as e:
                logger.warning(
                    "Failed to transcode clip %.1f-%.1fs: %s",
                    clip["start_s"],
                    clip["end_s"],
                    e,
                )
                clip["buffer"] = None
                clip["transcode_error"] = str(e)
        return clips

    def _encode_single_clip(
        self, source_path: str, start_s: float, end_s: float
    ) -> bytes:
        """Encode a single clip segment to H.264 MP4.

        Args:
            source_path: Path to the source video.
            start_s: Clip start time in seconds.
            end_s: Clip end time in seconds.

        Returns:
            Encoded MP4 bytes.
        """
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=True) as tmp:
            cmd = self._build_ffmpeg_command(source_path, start_s, end_s, tmp.name)
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=120,
            )
            if result.returncode != 0:
                raise RuntimeError(f"FFmpeg failed: {result.stderr[-500:]}")

            return Path(tmp.name).read_bytes()

    def _build_ffmpeg_command(
        self,
        source_path: str,
        start_s: float,
        end_s: float,
        output_path: str,
    ) -> list[str]:
        """Build the FFmpeg command for clip encoding.

        Args:
            source_path: Input video path.
            start_s: Start time in seconds.
            end_s: End time in seconds.
            output_path: Output file path.

        Returns:
            FFmpeg command as a list of strings.
        """
        cmd = ["ffmpeg", "-y"]

        if not self.ffmpeg_verbose:
            cmd.extend(["-v", "error"])

        # Hardware acceleration
        if self.use_hwaccel:
            cmd.extend(["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"])

        # Input with seek
        cmd.extend([
            "-ss", f"{start_s:.4f}",
            "-to", f"{end_s:.4f}",
            "-i", source_path,
        ])

        # Encoder settings
        cmd.extend(["-c:v", self.encoder])
        if self.encoder == "libx264":
            cmd.extend(["-preset", "fast", "-crf", "23"])
        elif self.encoder == "h264_nvenc":
            cmd.extend(["-preset", "p4", "-rc", "vbr", "-cq", "23"])

        # Output
        cmd.extend(["-an", "-movflags", "+faststart", output_path])
        return cmd

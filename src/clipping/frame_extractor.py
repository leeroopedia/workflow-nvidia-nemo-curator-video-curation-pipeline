"""Frame extraction from video clips for downstream analysis.

Extracts representative frames from video clips at configurable frame
rates for use by filtering, captioning, and embedding stages.
"""

from __future__ import annotations

import logging
import subprocess
from math import gcd
from functools import reduce
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class ClipFrameExtractor:
    """Extracts frames from video clips at specified frame rates.

    Decodes video clips and extracts frames at one or more target frame
    rates. Multiple extraction rates can be specified to serve different
    downstream stages (e.g., 1 FPS for aesthetic scoring, 2 FPS for
    captioning).

    Args:
        target_fps: List of target extraction frame rates. Frames are
            extracted at the LCM of all rates to minimize decode passes.
        target_resolution: Optional (height, width) to resize frames.
        num_cpus: Number of CPU threads for FFmpeg decoding.
        verbose: Enable verbose logging.

    Example:
        >>> extractor = ClipFrameExtractor(target_fps=[1.0, 2.0])
        >>> frames = extractor.extract_from_buffer(clip_buffer, duration_s=10.0)
    """

    def __init__(
        self,
        target_fps: list[float] | None = None,
        target_resolution: tuple[int, int] | None = None,
        num_cpus: int = 3,
        verbose: bool = False,
    ) -> None:
        self.target_fps = target_fps or [2.0]
        self.target_resolution = target_resolution
        self.num_cpus = num_cpus
        self.verbose = verbose
        self._effective_fps = self._compute_effective_fps()

    def _compute_effective_fps(self) -> float:
        """Compute the effective extraction FPS as LCM of all targets.

        Returns:
            The frame rate to use for extraction that satisfies all targets.
        """
        if len(self.target_fps) == 1:
            return self.target_fps[0]

        # Convert to integers (multiply by 10 to handle common decimals)
        int_rates = [int(r * 10) for r in self.target_fps]
        lcm_val = reduce(lambda a, b: a * b // gcd(a, b), int_rates)
        return lcm_val / 10.0

    def extract_from_file(
        self, video_path: str, start_s: float = 0.0, end_s: float | None = None
    ) -> dict[float, np.ndarray]:
        """Extract frames from a video file on disk.

        Args:
            video_path: Path to the video file.
            start_s: Start time for extraction.
            end_s: End time for extraction.

        Returns:
            Dictionary mapping each target FPS to its extracted frames
            as a numpy array [N, H, W, 3].
        """
        cmd = self._build_ffmpeg_extract_command(video_path, start_s, end_s)
        raw_frames = self._run_ffmpeg_extract(cmd)
        return self._distribute_frames(raw_frames)

    def extract_from_buffer(
        self, buffer: bytes, duration_s: float
    ) -> dict[float, np.ndarray]:
        """Extract frames from an in-memory video buffer.

        Args:
            buffer: Raw video bytes (H.264/MP4).
            duration_s: Clip duration in seconds.

        Returns:
            Dictionary mapping each target FPS to its frames.
        """
        cmd = self._build_ffmpeg_pipe_command(duration_s)
        raw_frames = self._run_ffmpeg_extract(cmd, input_data=buffer)
        return self._distribute_frames(raw_frames)

    def _build_ffmpeg_extract_command(
        self, video_path: str, start_s: float, end_s: float | None
    ) -> list[str]:
        """Build FFmpeg command for file-based frame extraction."""
        cmd = ["ffmpeg", "-v", "error"]
        if start_s > 0:
            cmd.extend(["-ss", f"{start_s:.4f}"])
        if end_s is not None:
            cmd.extend(["-to", f"{end_s:.4f}"])
        cmd.extend(["-i", video_path])
        cmd.extend(self._get_filter_chain())
        cmd.extend(["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
        return cmd

    def _build_ffmpeg_pipe_command(self, duration_s: float) -> list[str]:
        """Build FFmpeg command for pipe-based frame extraction."""
        cmd = [
            "ffmpeg", "-v", "error",
            "-i", "pipe:0",
        ]
        cmd.extend(self._get_filter_chain())
        cmd.extend(["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
        return cmd

    def _get_filter_chain(self) -> list[str]:
        """Build the FFmpeg video filter chain."""
        filters = [f"fps={self._effective_fps}"]
        if self.target_resolution:
            h, w = self.target_resolution
            filters.append(f"scale={w}:{h}")
        return ["-vf", ",".join(filters)]

    def _run_ffmpeg_extract(
        self, cmd: list[str], input_data: bytes | None = None
    ) -> np.ndarray:
        """Execute FFmpeg and parse raw frame output.

        Args:
            cmd: FFmpeg command.
            input_data: Optional input bytes for pipe mode.

        Returns:
            Frames as numpy array [N, H, W, 3].
        """
        result = subprocess.run(
            cmd,
            input=input_data,
            capture_output=True,
            timeout=300,
        )
        if result.returncode != 0:
            stderr = result.stderr.decode("utf-8", errors="replace")[-500:]
            raise RuntimeError(f"FFmpeg frame extraction failed: {stderr}")

        raw = np.frombuffer(result.stdout, dtype=np.uint8)
        if self.target_resolution:
            h, w = self.target_resolution
        else:
            # Default to 720p if no resolution specified
            h, w = 720, 1280

        frame_size = h * w * 3
        if len(raw) < frame_size:
            return np.array([]).reshape(0, h, w, 3)

        num_frames = len(raw) // frame_size
        frames = raw[: num_frames * frame_size].reshape(num_frames, h, w, 3)

        if self.verbose:
            logger.debug("Extracted %d frames at %.1f FPS", num_frames, self._effective_fps)

        return frames

    def _distribute_frames(
        self, all_frames: np.ndarray
    ) -> dict[float, np.ndarray]:
        """Distribute extracted frames to each target FPS.

        Subsamples from the full extraction (at LCM FPS) to produce
        the frame arrays for each requested target FPS.

        Args:
            all_frames: All extracted frames at the effective FPS.

        Returns:
            Mapping from target FPS to corresponding frame arrays.
        """
        result = {}
        for fps in self.target_fps:
            step = max(1, int(self._effective_fps / fps))
            result[fps] = all_frames[::step]
        return result

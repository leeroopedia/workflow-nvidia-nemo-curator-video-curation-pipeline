"""Video reader for loading raw video files and extracting metadata.

Reads video files from disk, loads their raw bytes, and extracts metadata
(duration, resolution, frame rate, codec) using FFmpeg/FFprobe.
"""

from __future__ import annotations

import json
import logging
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class VideoMetadata:
    """Metadata extracted from a video file.

    Attributes:
        path: Absolute path to the video file.
        duration_s: Duration in seconds.
        width: Frame width in pixels.
        height: Frame height in pixels.
        fps: Frames per second.
        codec: Video codec name (e.g., "h264").
        file_size_bytes: File size in bytes.
    """

    path: str
    duration_s: float
    width: int
    height: int
    fps: float
    codec: str
    file_size_bytes: int


@dataclass
class VideoTask:
    """Container for a video being processed through the pipeline.

    Carries the video file path, metadata, raw bytes, and all intermediate
    results produced by pipeline stages.

    Attributes:
        source_path: Original video file path.
        metadata: Extracted video metadata.
        source_bytes: Raw video file bytes (loaded on demand).
        clips: List of extracted clip data dictionaries.
        filtered_clips: Clips that failed quality filters.
        errors: Dictionary of stage_name -> error_message for any failures.
    """

    source_path: str
    metadata: VideoMetadata | None = None
    source_bytes: bytes | None = None
    clips: list[dict[str, Any]] = field(default_factory=list)
    filtered_clips: list[dict[str, Any]] = field(default_factory=list)
    errors: dict[str, str] = field(default_factory=dict)


class VideoReader:
    """Reads video files and extracts metadata using FFprobe.

    For each video file, creates a VideoTask with loaded bytes and
    extracted metadata including duration, resolution, FPS, and codec.

    Args:
        verbose: If True, log detailed per-video information.

    Example:
        >>> reader = VideoReader(verbose=True)
        >>> tasks = reader.run(["video1.mp4", "video2.mp4"])
        >>> for task in tasks:
        ...     print(f"{task.source_path}: {task.metadata.duration_s}s")
    """

    def __init__(self, verbose: bool = False) -> None:
        self.verbose = verbose

    def run(self, file_paths: list[str]) -> list[VideoTask]:
        """Read video files and create VideoTask objects.

        Args:
            file_paths: List of video file paths to read.

        Returns:
            List of VideoTask objects with metadata populated. Videos that
            fail to read are included with error information.
        """
        tasks = []
        for path in file_paths:
            task = self._read_single_video(path)
            tasks.append(task)
        logger.info(
            "Read %d/%d videos successfully",
            sum(1 for t in tasks if t.metadata is not None),
            len(file_paths),
        )
        return tasks

    def _read_single_video(self, path: str) -> VideoTask:
        """Read a single video file and extract its metadata.

        Args:
            path: Path to the video file.

        Returns:
            VideoTask with metadata and source bytes populated, or with
            error information if reading failed.
        """
        task = VideoTask(source_path=path)
        try:
            # Extract metadata via FFprobe
            metadata = self._extract_metadata(path)
            task.metadata = metadata

            # Load raw bytes
            task.source_bytes = Path(path).read_bytes()
            task.metadata.file_size_bytes = len(task.source_bytes)

            if self.verbose:
                logger.info(
                    "Video: %s | duration=%.1fs | %dx%d | %.1f fps | codec=%s | size=%d bytes",
                    path,
                    metadata.duration_s,
                    metadata.width,
                    metadata.height,
                    metadata.fps,
                    metadata.codec,
                    metadata.file_size_bytes,
                )
        except Exception as e:
            logger.error("Failed to read video %s: %s", path, e)
            task.errors["video_reader"] = str(e)

        return task

    @staticmethod
    def _extract_metadata(path: str) -> VideoMetadata:
        """Extract video metadata using FFprobe.

        Args:
            path: Path to the video file.

        Returns:
            VideoMetadata with duration, resolution, FPS, and codec.

        Raises:
            RuntimeError: If FFprobe fails or returns unexpected output.
        """
        cmd = [
            "ffprobe",
            "-v", "quiet",
            "-print_format", "json",
            "-show_format",
            "-show_streams",
            "-select_streams", "v:0",
            path,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if result.returncode != 0:
            raise RuntimeError(
                f"FFprobe failed for {path}: {result.stderr.strip()}"
            )

        probe = json.loads(result.stdout)
        if not probe.get("streams"):
            raise RuntimeError(f"No video streams found in {path}")

        stream = probe["streams"][0]
        fmt = probe.get("format", {})

        # Parse FPS from r_frame_rate (e.g., "30000/1001")
        fps_parts = stream.get("r_frame_rate", "30/1").split("/")
        fps = float(fps_parts[0]) / float(fps_parts[1]) if len(fps_parts) == 2 else 30.0

        return VideoMetadata(
            path=path,
            duration_s=float(fmt.get("duration", stream.get("duration", 0))),
            width=int(stream.get("width", 0)),
            height=int(stream.get("height", 0)),
            fps=fps,
            codec=stream.get("codec_name", "unknown"),
            file_size_bytes=int(fmt.get("size", 0)),
        )

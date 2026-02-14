"""File partitioning for distributing video files across workers.

Discovers video files in a directory and groups them into partitions
for parallel processing, based on either file count or total byte size.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Default video file extensions
DEFAULT_VIDEO_EXTENSIONS = [".mp4", ".avi", ".mkv", ".mov", ".webm", ".flv", ".wmv"]


class FilePartitioner:
    """Groups video files into partitions for parallel processing.

    Supports two partitioning strategies:
    - **By count**: Fixed number of files per partition.
    - **By size**: Partitions with a target total byte size (e.g., "1GiB").

    If neither is specified, each file becomes its own partition.

    Args:
        file_paths: Path to a directory containing video files, or a list
            of individual file paths.
        blocksize: Target byte size per partition (e.g., "1GiB", "512MiB").
            Mutually exclusive with files_per_partition.
        files_per_partition: Fixed number of files per partition.
            Mutually exclusive with blocksize.
        file_extensions: List of file extensions to include. Defaults to
            common video formats.
        limit: Maximum number of partitions to return.

    Example:
        >>> partitioner = FilePartitioner("./data/videos", blocksize="1GiB")
        >>> partitions = partitioner.run()
        >>> print(f"Created {len(partitions)} partitions")
    """

    def __init__(
        self,
        file_paths: str | list[str],
        blocksize: str | None = None,
        files_per_partition: int | None = None,
        file_extensions: list[str] | None = None,
        limit: int | None = None,
    ) -> None:
        self.file_paths = file_paths
        self.blocksize = blocksize
        self.files_per_partition = files_per_partition
        self.file_extensions = file_extensions or DEFAULT_VIDEO_EXTENSIONS
        self.limit = limit

        if blocksize and files_per_partition:
            raise ValueError(
                "Cannot specify both 'blocksize' and 'files_per_partition'. "
                "Choose one partitioning strategy."
            )

    def run(self) -> list[list[str]]:
        """Discover files and create partitions.

        Returns:
            List of partitions, where each partition is a list of file paths.
        """
        files = self._discover_files()
        if not files:
            logger.warning("No video files found matching extensions: %s", self.file_extensions)
            return []

        logger.info("Discovered %d video files", len(files))

        if self.files_per_partition:
            partitions = self._partition_by_count(files, self.files_per_partition)
        elif self.blocksize:
            partitions = self._partition_by_size(files, self.blocksize)
        else:
            partitions = [[f] for f in files]

        if self.limit:
            partitions = partitions[: self.limit]

        logger.info("Created %d partitions", len(partitions))
        return partitions

    def _discover_files(self) -> list[str]:
        """Discover video files from the configured path(s).

        Returns:
            Sorted list of absolute file paths matching the configured extensions.
        """
        if isinstance(self.file_paths, list):
            return sorted(self.file_paths)

        directory = Path(self.file_paths)
        if not directory.is_dir():
            raise FileNotFoundError(f"Input directory not found: {directory}")

        files = []
        for ext in self.file_extensions:
            files.extend(str(p) for p in directory.rglob(f"*{ext}"))
        return sorted(files)

    def _partition_by_count(
        self, files: list[str], count: int
    ) -> list[list[str]]:
        """Split files into partitions of fixed size.

        Args:
            files: List of file paths.
            count: Number of files per partition.

        Returns:
            List of partitions.
        """
        return [files[i : i + count] for i in range(0, len(files), count)]

    def _partition_by_size(
        self, files: list[str], blocksize: str
    ) -> list[list[str]]:
        """Split files into partitions by cumulative byte size.

        Args:
            files: List of file paths.
            blocksize: Target size per partition (e.g., "1GiB").

        Returns:
            List of partitions.
        """
        target_bytes = self._parse_size(blocksize)
        partitions: list[list[str]] = []
        current_partition: list[str] = []
        current_size = 0

        for filepath in files:
            file_size = os.path.getsize(filepath)
            if current_size + file_size > target_bytes and current_partition:
                partitions.append(current_partition)
                current_partition = []
                current_size = 0
            current_partition.append(filepath)
            current_size += file_size

        if current_partition:
            partitions.append(current_partition)
        return partitions

    @staticmethod
    def _parse_size(size_str: str) -> int:
        """Parse a human-readable size string to bytes.

        Supports units: B, KB, MB, GB, TB, KiB, MiB, GiB, TiB.

        Args:
            size_str: Size string like "1GiB" or "512MB".

        Returns:
            Size in bytes.
        """
        units = {
            "B": 1,
            "KB": 1000,
            "MB": 1000**2,
            "GB": 1000**3,
            "TB": 1000**4,
            "KIB": 1024,
            "MIB": 1024**2,
            "GIB": 1024**3,
            "TIB": 1024**4,
        }
        match = re.match(r"^(\d+(?:\.\d+)?)\s*([A-Za-z]+)$", size_str.strip())
        if not match:
            raise ValueError(f"Cannot parse size string: '{size_str}'")
        value, unit = float(match.group(1)), match.group(2).upper()
        if unit not in units:
            raise ValueError(f"Unknown size unit: '{unit}'. Supported: {list(units.keys())}")
        return int(value * units[unit])

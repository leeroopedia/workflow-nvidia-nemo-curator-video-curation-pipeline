"""Tests for the video ingestion stages."""

import os
import tempfile

import pytest

from src.ingestion.file_partitioner import FilePartitioner


class TestFilePartitioner:
    """Tests for FilePartitioner."""

    def test_discover_files_from_directory(self, tmp_path):
        """Test file discovery from a directory."""
        # Create dummy video files
        for name in ["video1.mp4", "video2.mp4", "video3.avi", "readme.txt"]:
            (tmp_path / name).touch()

        partitioner = FilePartitioner(
            file_paths=str(tmp_path),
            file_extensions=[".mp4", ".avi"],
        )
        partitions = partitioner.run()

        all_files = [f for partition in partitions for f in partition]
        assert len(all_files) == 3
        assert all(f.endswith((".mp4", ".avi")) for f in all_files)

    def test_partition_by_count(self, tmp_path):
        """Test fixed-count partitioning."""
        for i in range(10):
            (tmp_path / f"video{i}.mp4").touch()

        partitioner = FilePartitioner(
            file_paths=str(tmp_path),
            files_per_partition=3,
        )
        partitions = partitioner.run()

        assert len(partitions) == 4  # 10 / 3 = 3 full + 1 remainder
        assert len(partitions[0]) == 3
        assert len(partitions[-1]) == 1

    def test_empty_directory(self, tmp_path):
        """Test handling of empty directory."""
        partitioner = FilePartitioner(file_paths=str(tmp_path))
        partitions = partitioner.run()
        assert partitions == []

    def test_parse_size(self):
        """Test size string parsing."""
        assert FilePartitioner._parse_size("1GiB") == 1024**3
        assert FilePartitioner._parse_size("512MiB") == 512 * 1024**2
        assert FilePartitioner._parse_size("1GB") == 1000**3

    def test_invalid_size_string(self):
        """Test invalid size string raises ValueError."""
        with pytest.raises(ValueError):
            FilePartitioner._parse_size("invalid")

    def test_conflicting_partition_strategies(self):
        """Test that conflicting strategies raise an error."""
        with pytest.raises(ValueError, match="Cannot specify both"):
            FilePartitioner(
                file_paths="/tmp",
                blocksize="1GiB",
                files_per_partition=10,
            )

    def test_limit_partitions(self, tmp_path):
        """Test partition limit."""
        for i in range(10):
            (tmp_path / f"video{i}.mp4").touch()

        partitioner = FilePartitioner(
            file_paths=str(tmp_path),
            limit=3,
        )
        partitions = partitioner.run()
        assert len(partitions) == 3

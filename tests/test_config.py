"""Tests for configuration loading and validation."""

import tempfile
from pathlib import Path

import pytest
import yaml

from src.utils.config import load_config


class TestConfig:
    """Tests for configuration loading."""

    def test_load_default_config(self):
        """Test loading the default configuration file."""
        config = load_config()
        assert "general" in config
        assert "ingestion" in config
        assert "clipping" in config
        assert "filtering" in config
        assert "captioning" in config
        assert "embedding" in config
        assert "export" in config

    def test_load_custom_config(self, tmp_path):
        """Test loading a custom configuration file."""
        custom_config = {
            "general": {
                "input_video_path": "/tmp/videos",
                "output_path": "/tmp/output",
                "cache_path": "/tmp/cache",
                "log_level": "DEBUG",
            },
            "ingestion": {"blocksize": "512MiB"},
            "clipping": {"method": "fixed_stride"},
            "frame_extraction": {"target_fps": 1.0},
            "filtering": {"motion": {"enabled": True}},
            "captioning": {"preparation": {"model_variant": "qwen"}},
            "embedding": {"variant": "336p"},
            "deduplication": {"enabled": True},
            "export": {"upload_clips": True},
        }
        config_path = tmp_path / "test_config.yaml"
        with open(config_path, "w") as f:
            yaml.dump(custom_config, f)

        config = load_config(config_path)
        assert config["general"]["input_video_path"] == "/tmp/videos"

    def test_missing_config_file(self):
        """Test error on missing configuration file."""
        with pytest.raises(FileNotFoundError):
            load_config("/nonexistent/config.yaml")

    def test_missing_required_sections(self, tmp_path):
        """Test validation catches missing sections."""
        config_path = tmp_path / "incomplete.yaml"
        with open(config_path, "w") as f:
            yaml.dump({"general": {"input_video_path": "/tmp", "output_path": "/tmp"}}, f)

        with pytest.raises(ValueError, match="missing required sections"):
            load_config(config_path)

"""Configuration loading and validation utilities."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path(__file__).parent.parent.parent / "config" / "pipeline_config.yaml"


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load pipeline configuration from a YAML file.

    Args:
        config_path: Path to a YAML configuration file. If None, loads the
            default configuration from config/pipeline_config.yaml.

    Returns:
        Dictionary containing the pipeline configuration.

    Raises:
        FileNotFoundError: If the configuration file does not exist.
        yaml.YAMLError: If the configuration file is not valid YAML.
    """
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    logger.info("Loading configuration from %s", path)
    with open(path, "r") as f:
        config = yaml.safe_load(f)

    _validate_config(config)
    return config


def _validate_config(config: dict[str, Any]) -> None:
    """Validate required configuration sections exist.

    Args:
        config: The loaded configuration dictionary.

    Raises:
        ValueError: If required sections are missing.
    """
    required_sections = [
        "general",
        "ingestion",
        "clipping",
        "frame_extraction",
        "filtering",
        "captioning",
        "embedding",
        "export",
    ]
    missing = [s for s in required_sections if s not in config]
    if missing:
        raise ValueError(
            f"Configuration missing required sections: {', '.join(missing)}"
        )

    general = config["general"]
    if not general.get("input_video_path"):
        raise ValueError("general.input_video_path must be specified")
    if not general.get("output_path"):
        raise ValueError("general.output_path must be specified")

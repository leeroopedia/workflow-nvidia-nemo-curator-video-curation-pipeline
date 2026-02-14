#!/usr/bin/env python3
"""
Run the NeMo Curator Video Curation Pipeline.

End-to-end pipeline for curating high-quality video clip datasets from
raw video files. Processes videos through ingestion, clipping, filtering,
captioning, embedding, deduplication, and export.

Usage:
    python scripts/run_pipeline.py --config config/pipeline_config.yaml
    python scripts/run_pipeline.py --input ./data/videos --output ./data/curated
    python scripts/run_pipeline.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.config import load_config
from src.utils.logging import setup_logging
from src.pipeline import VideoCurationPipeline

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML configuration file (default: config/pipeline_config.yaml)",
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Input video directory (overrides config)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output directory (overrides config)",
    )
    parser.add_argument(
        "--clipping-method",
        type=str,
        choices=["transnetv2", "fixed_stride"],
        default=None,
        help="Clipping method (overrides config)",
    )
    parser.add_argument(
        "--skip-dedup",
        action="store_true",
        help="Skip the semantic deduplication stage",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Log pipeline actions without writing output files",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging level (default: INFO)",
    )
    return parser.parse_args()


def main() -> None:
    """Main entry point for the video curation pipeline."""
    args = parse_args()
    setup_logging(args.log_level)

    # Load configuration
    config = load_config(args.config)

    # Apply CLI overrides
    if args.input:
        config["general"]["input_video_path"] = args.input
    if args.output:
        config["general"]["output_path"] = args.output
    if args.clipping_method:
        config["clipping"]["method"] = args.clipping_method
    if args.skip_dedup:
        config["deduplication"]["enabled"] = False
    if args.dry_run:
        config["export"]["dry_run"] = True

    # Ensure output directory exists
    output_path = Path(config["general"]["output_path"])
    output_path.mkdir(parents=True, exist_ok=True)

    # Run pipeline
    pipeline = VideoCurationPipeline(config)
    result = pipeline.run()

    # Exit with error code if there were failures
    if result.errors:
        logger.warning("Pipeline completed with %d errors", len(result.errors))
        sys.exit(1)

    logger.info("Pipeline completed successfully")


if __name__ == "__main__":
    main()

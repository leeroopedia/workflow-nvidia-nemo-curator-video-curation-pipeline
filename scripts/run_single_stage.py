#!/usr/bin/env python3
"""
Run individual stages of the Video Curation Pipeline.

Useful for testing, debugging, or when you only need to run specific
stages of the pipeline.

Usage:
    python scripts/run_single_stage.py ingestion --input ./data/videos
    python scripts/run_single_stage.py clipping --method fixed_stride
    python scripts/run_single_stage.py filtering --motion-threshold 0.001
    python scripts/run_single_stage.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.logging import setup_logging

logger = logging.getLogger(__name__)


def run_ingestion(args: argparse.Namespace) -> None:
    """Run the video ingestion stage."""
    from src.ingestion.file_partitioner import FilePartitioner
    from src.ingestion.video_reader import VideoReader

    partitioner = FilePartitioner(
        file_paths=args.input,
        blocksize=args.blocksize,
        file_extensions=args.extensions.split(",") if args.extensions else None,
    )
    partitions = partitioner.run()
    logger.info("Created %d partitions", len(partitions))

    if args.read_metadata:
        reader = VideoReader(verbose=True)
        for partition in partitions:
            tasks = reader.run(partition)
            for task in tasks:
                if task.metadata:
                    logger.info(
                        "  %s: %.1fs, %dx%d, %.1f fps",
                        task.source_path,
                        task.metadata.duration_s,
                        task.metadata.width,
                        task.metadata.height,
                        task.metadata.fps,
                    )


def run_clipping(args: argparse.Namespace) -> None:
    """Run the clip extraction stage."""
    from src.clipping.fixed_stride_extractor import FixedStrideExtractor

    extractor = FixedStrideExtractor(
        clip_len_s=args.clip_len,
        clip_stride_s=args.clip_stride,
        min_clip_length_s=args.min_clip_len,
    )
    clips = extractor.extract(fps=args.fps, duration_s=args.duration)
    logger.info("Extracted %d clips", len(clips))
    for clip in clips[:5]:
        logger.info(
            "  Clip: %.1f-%.1fs (%.1fs)",
            clip["start_s"],
            clip["end_s"],
            clip["duration_s"],
        )


def run_filtering(args: argparse.Namespace) -> None:
    """Run the clip filtering stage (motion filter demo)."""
    from src.filtering.motion_filter import MotionFilter
    import numpy as np

    motion = MotionFilter(
        global_mean_threshold=args.motion_threshold,
        score_only=args.score_only,
    )

    # Generate demo clips with random frames
    demo_clips = []
    for i in range(5):
        frames = np.random.randint(0, 255, (30, 64, 64, 3), dtype=np.uint8)
        if i < 2:
            frames[:] = frames[0]  # Make static clips
        demo_clips.append({"clip_id": i, "frames": frames})

    result = motion.filter_clips(demo_clips)
    logger.info("Kept: %d, Filtered: %d", len(result["kept"]), len(result["filtered"]))


def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--log-level",
        type=str,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
    )

    subparsers = parser.add_subparsers(dest="stage", help="Pipeline stage to run")

    # Ingestion subcommand
    ingest_parser = subparsers.add_parser("ingestion", help="Run video ingestion")
    ingest_parser.add_argument("--input", type=str, required=True, help="Video directory")
    ingest_parser.add_argument("--blocksize", type=str, default="1GiB")
    ingest_parser.add_argument("--extensions", type=str, default=None)
    ingest_parser.add_argument("--read-metadata", action="store_true")

    # Clipping subcommand
    clip_parser = subparsers.add_parser("clipping", help="Run clip extraction")
    clip_parser.add_argument("--clip-len", type=float, default=10.0)
    clip_parser.add_argument("--clip-stride", type=float, default=10.0)
    clip_parser.add_argument("--min-clip-len", type=float, default=2.0)
    clip_parser.add_argument("--fps", type=float, default=30.0)
    clip_parser.add_argument("--duration", type=float, default=120.0)

    # Filtering subcommand
    filter_parser = subparsers.add_parser("filtering", help="Run clip filtering demo")
    filter_parser.add_argument("--motion-threshold", type=float, default=0.001)
    filter_parser.add_argument("--score-only", action="store_true")

    args = parser.parse_args()
    setup_logging(args.log_level)

    if args.stage is None:
        parser.print_help()
        sys.exit(1)

    stages = {
        "ingestion": run_ingestion,
        "clipping": run_clipping,
        "filtering": run_filtering,
    }
    stages[args.stage](args)


if __name__ == "__main__":
    main()

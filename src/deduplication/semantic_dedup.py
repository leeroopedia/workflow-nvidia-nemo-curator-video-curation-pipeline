"""Semantic deduplication workflow for near-duplicate video clip removal.

Uses KMeans clustering on clip embeddings followed by pairwise cosine
similarity computation to identify and remove near-duplicate clips.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

logger = logging.getLogger(__name__)


@dataclass
class DeduplicationResult:
    """Result of the semantic deduplication workflow.

    Attributes:
        num_input_clips: Total clips before deduplication.
        num_duplicates: Number of duplicates identified.
        num_output_clips: Clips remaining after dedup.
        duplicate_ids_path: Path to parquet file with duplicate clip IDs.
        total_time_s: Total workflow duration in seconds.
    """

    num_input_clips: int
    num_duplicates: int
    num_output_clips: int
    duplicate_ids_path: str | None
    total_time_s: float


class SemanticDeduplicator:
    """Performs semantic deduplication on video clip embeddings.

    The workflow follows three stages:
    1. **KMeans clustering**: Groups similar embeddings into clusters.
    2. **Pairwise similarity**: Computes cosine similarity within clusters.
    3. **Duplicate identification**: Marks clips above a similarity threshold
       as duplicates.

    Args:
        n_clusters: Number of KMeans clusters. More clusters = finer
            grouping but slower. Rule of thumb: sqrt(n_clips).
        embedding_field: Column name containing embeddings in input data.
        distance_metric: Similarity metric ("cosine" or "l2").
        eps: Epsilon threshold for duplicate identification. Clips with
            cosine_sim >= (1.0 - eps) are considered duplicates.
        which_to_keep: Strategy for choosing which document to keep:
            - "hard": Keep the clip furthest from centroid (outliers).
            - "easy": Keep the clip closest to centroid (typical).
            - "random": Random selection.
        pairwise_batch_size: Batch size for NxN similarity computation.

    Example:
        >>> dedup = SemanticDeduplicator(n_clusters=1000, eps=0.05)
        >>> result = dedup.run(
        ...     input_path="./embeddings/",
        ...     output_path="./dedup_output/",
        ... )
        >>> print(f"Removed {result.num_duplicates} duplicates")
    """

    def __init__(
        self,
        n_clusters: int = 1000,
        embedding_field: str = "embeddings",
        distance_metric: Literal["cosine", "l2"] = "cosine",
        eps: float = 0.05,
        which_to_keep: Literal["hard", "easy", "random"] = "hard",
        pairwise_batch_size: int = 1024,
    ) -> None:
        self.n_clusters = n_clusters
        self.embedding_field = embedding_field
        self.distance_metric = distance_metric
        self.eps = eps
        self.which_to_keep = which_to_keep
        self.pairwise_batch_size = pairwise_batch_size

    def run(
        self,
        input_path: str,
        output_path: str,
        cache_path: str | None = None,
    ) -> DeduplicationResult:
        """Execute the full semantic deduplication workflow.

        Args:
            input_path: Directory containing embedding parquet files.
            output_path: Output directory for deduplicated results.
            cache_path: Directory for intermediate results. Defaults
                to output_path/cache.

        Returns:
            DeduplicationResult with statistics and output paths.
        """
        start_time = time.time()
        cache = Path(cache_path or f"{output_path}/cache")
        cache.mkdir(parents=True, exist_ok=True)
        Path(output_path).mkdir(parents=True, exist_ok=True)

        logger.info(
            "Starting semantic deduplication: n_clusters=%d, eps=%.4f, metric=%s",
            self.n_clusters,
            self.eps,
            self.distance_metric,
        )

        try:
            from nemo_curator.stages.deduplication.semantic.workflow import (
                SemanticDeduplicationWorkflow,
            )

            workflow = SemanticDeduplicationWorkflow(
                input_path=input_path,
                output_path=output_path,
                cache_path=str(cache),
                n_clusters=self.n_clusters,
                embedding_field=self.embedding_field,
                distance_metric=self.distance_metric,
                eps=self.eps,
                which_to_keep=self.which_to_keep,
                pairwise_batch_size=self.pairwise_batch_size,
            )
            result = workflow.run()

            elapsed = time.time() - start_time
            num_removed = getattr(result, "num_duplicates", 0)
            num_input = getattr(result, "num_input", 0)

            logger.info(
                "Deduplication complete: removed %d duplicates in %.1fs",
                num_removed,
                elapsed,
            )

            return DeduplicationResult(
                num_input_clips=num_input,
                num_duplicates=num_removed,
                num_output_clips=num_input - num_removed,
                duplicate_ids_path=f"{output_path}/duplicates/",
                total_time_s=elapsed,
            )

        except ImportError:
            logger.warning(
                "NeMo Curator semantic dedup not available. "
                "Install with: pip install nemo_curator[gpu]"
            )
            elapsed = time.time() - start_time
            return DeduplicationResult(
                num_input_clips=0,
                num_duplicates=0,
                num_output_clips=0,
                duplicate_ids_path=None,
                total_time_s=elapsed,
            )

"""Clip writer for exporting curated video clips and metadata.

Writes transcoded clips, metadata JSON, embedding parquet files,
caption data, and optional preview images to an organized output
directory structure.
"""

from __future__ import annotations

import hashlib
import json
import logging
import pickle
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class ClipWriter:
    """Writes curated video clips and associated metadata to storage.

    Exports the fully-processed video tasks to an organized directory
    structure containing:
    - `clips/`: H.264 MP4 clip files.
    - `metas/`: Per-clip JSON metadata files.
    - `previews/`: WebP preview images.
    - `ce1_embd/`: Cosmos-Embed1 embedding pickle files.
    - `ce1_embd_parquet/`: Embedding parquet for retrieval.

    Args:
        output_path: Base output directory.
        upload_clips: Write clip MP4 files.
        generate_embeddings: Write embedding files.
        generate_previews: Write preview WebP images.
        generate_captions: Include caption data in metadata.
        embedding_algorithm: Embedding algorithm name for directory naming.
        max_workers: Thread pool size for parallel writes.
        dry_run: If True, log what would be written without writing.

    Example:
        >>> writer = ClipWriter(output_path="./output", upload_clips=True)
        >>> writer.write(video_task)
    """

    def __init__(
        self,
        output_path: str,
        upload_clips: bool = True,
        generate_embeddings: bool = True,
        generate_previews: bool = True,
        generate_captions: bool = True,
        embedding_algorithm: str = "cosmos-embed1",
        max_workers: int = 6,
        dry_run: bool = False,
    ) -> None:
        self.output_path = Path(output_path)
        self.upload_clips = upload_clips
        self.generate_embeddings = generate_embeddings
        self.generate_previews = generate_previews
        self.generate_captions = generate_captions
        self.embedding_algorithm = embedding_algorithm
        self.max_workers = max_workers
        self.dry_run = dry_run

        # Create output directories
        if not dry_run:
            for subdir in ["clips", "metas", "previews", "ce1_embd", "ce1_embd_parquet"]:
                (self.output_path / subdir).mkdir(parents=True, exist_ok=True)

    def write(self, video_task: dict[str, Any]) -> dict[str, int]:
        """Write a processed video task to the output directory.

        Args:
            video_task: Dictionary with video metadata and clips. Expected
                keys: "source_path", "clips" (list of clip dicts).

        Returns:
            Dictionary with write statistics: clips_written, metas_written,
            embeddings_written, previews_written.
        """
        stats = {
            "clips_written": 0,
            "metas_written": 0,
            "embeddings_written": 0,
            "previews_written": 0,
        }

        clips = video_task.get("clips", [])
        source_name = Path(video_task.get("source_path", "unknown")).stem

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = []
            for idx, clip in enumerate(clips):
                clip_id = self._generate_clip_id(source_name, idx)

                if self.upload_clips and clip.get("buffer"):
                    futures.append(
                        executor.submit(self._write_clip, clip_id, clip["buffer"])
                    )

                futures.append(
                    executor.submit(self._write_metadata, clip_id, clip, video_task)
                )

                if self.generate_embeddings and clip.get("embedding"):
                    futures.append(
                        executor.submit(
                            self._write_embedding, clip_id, clip["embedding"]
                        )
                    )

            for future in as_completed(futures):
                try:
                    write_type = future.result()
                    if write_type:
                        stats[f"{write_type}_written"] += 1
                except Exception as e:
                    logger.error("Write failed: %s", e)

        logger.info(
            "Wrote %d clips, %d metas, %d embeddings for %s",
            stats["clips_written"],
            stats["metas_written"],
            stats["embeddings_written"],
            source_name,
        )
        return stats

    def _generate_clip_id(self, source_name: str, clip_index: int) -> str:
        """Generate a deterministic clip ID.

        Args:
            source_name: Source video filename (without extension).
            clip_index: Clip index within the video.

        Returns:
            SHA-256 based clip identifier.
        """
        content = f"{source_name}_{clip_index}"
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    def _write_clip(self, clip_id: str, buffer: bytes) -> str:
        """Write clip MP4 to disk.

        Args:
            clip_id: Unique clip identifier.
            buffer: Encoded MP4 bytes.

        Returns:
            Write type identifier "clips".
        """
        if self.dry_run:
            logger.debug("DRY RUN: Would write clip %s", clip_id)
            return "clips"

        clip_path = self.output_path / "clips" / f"{clip_id}.mp4"
        clip_path.write_bytes(buffer)
        return "clips"

    def _write_metadata(
        self, clip_id: str, clip: dict[str, Any], video_task: dict[str, Any]
    ) -> str:
        """Write clip metadata JSON.

        Args:
            clip_id: Unique clip identifier.
            clip: Clip dictionary with timing and score data.
            video_task: Parent video task with source metadata.

        Returns:
            Write type identifier "metas".
        """
        if self.dry_run:
            logger.debug("DRY RUN: Would write metadata %s", clip_id)
            return "metas"

        metadata = {
            "clip_id": clip_id,
            "source_video": video_task.get("source_path", ""),
            "start_s": clip.get("start_s", 0),
            "end_s": clip.get("end_s", 0),
            "duration_s": clip.get("duration_s", 0),
        }

        # Add quality scores if present
        for key in [
            "motion_score_global_mean",
            "motion_score_per_patch_min_256",
            "aesthetic_score",
        ]:
            if key in clip:
                metadata[key] = clip[key]

        # Add captions if configured
        if self.generate_captions:
            for caption_key in ["caption", "enhanced_caption"]:
                if caption_key in clip:
                    metadata[caption_key] = clip[caption_key]

        meta_path = self.output_path / "metas" / f"{clip_id}.json"
        with open(meta_path, "w") as f:
            json.dump(metadata, f, indent=2, default=str)
        return "metas"

    def _write_embedding(self, clip_id: str, embedding: np.ndarray) -> str:
        """Write clip embedding to disk.

        Args:
            clip_id: Unique clip identifier.
            embedding: Embedding numpy array.

        Returns:
            Write type identifier "embeddings".
        """
        if self.dry_run:
            logger.debug("DRY RUN: Would write embedding %s", clip_id)
            return "embeddings"

        emb_path = self.output_path / "ce1_embd" / f"{clip_id}.pkl"
        with open(emb_path, "wb") as f:
            pickle.dump(embedding, f)
        return "embeddings"

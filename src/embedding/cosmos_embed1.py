"""Cosmos-Embed1 multimodal embedding computation.

Generates dense vector embeddings from video clip frames using the
NVIDIA Cosmos-Embed1 model, enabling semantic search, clustering,
and deduplication.
"""

from __future__ import annotations

import logging
from typing import Any, Literal

import numpy as np

logger = logging.getLogger(__name__)


class CosmosEmbed1FrameCreator:
    """Prepares video clip frames for Cosmos-Embed1 embedding.

    Extracts and formats frames at the resolution and FPS required by
    the Cosmos-Embed1 model variant.

    Args:
        model_dir: Directory containing Cosmos-Embed1 model weights.
        variant: Resolution variant determining input frame size:
            - "224p": 224x224 input resolution.
            - "336p": 336x336 input resolution.
            - "448p": 448x448 input resolution.
        target_fps: Frame extraction rate for embedding input.
        num_cpus: CPU threads for frame decoding.

    Example:
        >>> creator = CosmosEmbed1FrameCreator(variant="336p")
        >>> frames = creator.create_frames(clip_buffer, duration_s=10.0)
    """

    VARIANT_RESOLUTIONS = {
        "224p": (224, 224),
        "336p": (336, 336),
        "448p": (448, 448),
    }

    def __init__(
        self,
        model_dir: str = "models/cosmos_embed1",
        variant: Literal["224p", "336p", "448p"] = "336p",
        target_fps: float = 2.0,
        num_cpus: int = 3,
    ) -> None:
        self.model_dir = model_dir
        self.variant = variant
        self.target_fps = target_fps
        self.num_cpus = num_cpus
        self.resolution = self.VARIANT_RESOLUTIONS[variant]

    def create_frames(
        self,
        clip_frames: np.ndarray,
        clip_duration_s: float,
    ) -> np.ndarray:
        """Prepare frames for the embedding model.

        Resizes frames to the model's expected resolution and selects
        the appropriate number of frames based on target FPS and clip
        duration.

        Args:
            clip_frames: Pre-extracted clip frames [N, H, W, 3].
            clip_duration_s: Duration of the clip in seconds.

        Returns:
            Formatted frames [N, H_model, W_model, 3] ready for the
            embedding model.
        """
        target_count = max(1, int(clip_duration_s * self.target_fps))

        # Subsample if we have more frames than needed
        if len(clip_frames) > target_count:
            indices = np.linspace(0, len(clip_frames) - 1, target_count, dtype=int)
            clip_frames = clip_frames[indices]

        # Resize if needed (using simple nearest-neighbor for efficiency)
        h_target, w_target = self.resolution
        if clip_frames.shape[1] != h_target or clip_frames.shape[2] != w_target:
            from PIL import Image

            resized = []
            for frame in clip_frames:
                img = Image.fromarray(frame)
                img = img.resize((w_target, h_target), Image.BILINEAR)
                resized.append(np.array(img))
            clip_frames = np.stack(resized)

        logger.debug(
            "Prepared %d frames at %s for Cosmos-Embed1 (%s variant)",
            len(clip_frames),
            self.resolution,
            self.variant,
        )
        return clip_frames


class CosmosEmbed1Embedder:
    """Generates embeddings using the Cosmos-Embed1 model.

    Processes prepared video frames through the Cosmos-Embed1 model to
    produce fixed-dimensional embeddings for each clip.

    Args:
        model_dir: Directory containing model weights.
        variant: Resolution variant (must match CosmosEmbed1FrameCreator).
        texts_to_verify: Optional list of text prompts for computing
            text-video similarity alongside visual embeddings.
        gpu_memory_gb: GPU memory allocation for the model.

    Example:
        >>> embedder = CosmosEmbed1Embedder(variant="336p")
        >>> embedder.setup()
        >>> embedding = embedder.embed(prepared_frames)
    """

    def __init__(
        self,
        model_dir: str = "models/cosmos_embed1",
        variant: Literal["224p", "336p", "448p"] = "336p",
        texts_to_verify: list[str] | None = None,
        gpu_memory_gb: int = 20,
    ) -> None:
        self.model_dir = model_dir
        self.variant = variant
        self.texts_to_verify = texts_to_verify
        self.gpu_memory_gb = gpu_memory_gb
        self._model = None

    def setup(self) -> None:
        """Initialize the Cosmos-Embed1 model.

        Raises:
            ImportError: If model dependencies are unavailable.
        """
        try:
            from nemo_curator.models.cosmos_embed1 import CosmosEmbed1

            self._model = CosmosEmbed1(
                model_dir=self.model_dir,
                variant=self.variant,
            )
            logger.info(
                "Cosmos-Embed1 model loaded (%s variant) from %s",
                self.variant,
                self.model_dir,
            )
        except ImportError:
            logger.warning(
                "Cosmos-Embed1 model not available. Install nemo_curator "
                "with video support: pip install nemo_curator[video]"
            )
            raise

    def embed(self, frames: np.ndarray) -> dict[str, Any]:
        """Generate embeddings for prepared clip frames.

        Args:
            frames: Prepared frames [N, H, W, 3] from CosmosEmbed1FrameCreator.

        Returns:
            Dictionary containing:
                - "embedding": numpy array of the clip embedding vector.
                - "text_match" (optional): dict of text -> similarity scores
                  if texts_to_verify was configured.
        """
        if self._model is None:
            raise RuntimeError("Model not initialized. Call setup() first.")

        result: dict[str, Any] = {}

        # Generate visual embedding
        embedding = self._model.encode_video(frames)
        result["embedding"] = embedding

        # Optional text-video similarity
        if self.texts_to_verify:
            text_scores = {}
            for text in self.texts_to_verify:
                text_emb = self._model.encode_text(text)
                similarity = float(np.dot(embedding, text_emb) / (
                    np.linalg.norm(embedding) * np.linalg.norm(text_emb) + 1e-8
                ))
                text_scores[text] = similarity
            result["text_match"] = text_scores

        return result

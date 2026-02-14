"""TransNetV2-based scene detection and clip extraction.

Uses the TransNetV2 deep neural network to detect shot boundaries
in videos and extract scene-based clips with configurable duration
constraints.

Reference:
    TransNetV2: An effective deep network architecture for fast shot
    transition detection (https://arxiv.org/abs/2008.04838)
"""

from __future__ import annotations

import logging
from typing import Any, Literal

import numpy as np

logger = logging.getLogger(__name__)


class TransNetV2ClipExtractor:
    """Extracts video clips based on TransNetV2 scene boundary detection.

    TransNetV2 analyzes video frames to detect shot transitions (cuts,
    dissolves, etc.) and produces scene boundaries. Clips are extracted
    from these boundaries with configurable minimum and maximum duration
    constraints.

    Args:
        model_dir: Directory containing TransNetV2 model weights. If None,
            weights are downloaded automatically.
        threshold: Shot boundary detection confidence threshold. Lower values
            detect more boundaries.
        min_length_s: Minimum clip duration in seconds. Clips shorter than
            this are discarded.
        max_length_s: Maximum clip duration in seconds.
        max_length_mode: How to handle clips exceeding max_length_s:
            - "truncate": Cut the clip at max_length_s.
            - "stride": Split into multiple overlapping clips.
        crop_s: Seconds to crop from the start/end of each scene boundary
            to avoid transition artifacts.
        gpu_memory_gb: GPU memory allocation for the TransNetV2 model.

    Example:
        >>> extractor = TransNetV2ClipExtractor(threshold=0.4, max_length_s=10.0)
        >>> extractor.setup()
        >>> clips = extractor.extract(frames, fps=30.0, duration_s=120.0)
    """

    FRAME_BATCH_SIZE = 100
    INPUT_HEIGHT = 27
    INPUT_WIDTH = 48

    def __init__(
        self,
        model_dir: str | None = None,
        threshold: float = 0.4,
        min_length_s: float | None = 2.0,
        max_length_s: float | None = 10.0,
        max_length_mode: Literal["truncate", "stride"] = "stride",
        crop_s: float | None = 0.5,
        gpu_memory_gb: int = 10,
    ) -> None:
        self.model_dir = model_dir
        self.threshold = threshold
        self.min_length_s = min_length_s
        self.max_length_s = max_length_s
        self.max_length_mode = max_length_mode
        self.crop_s = crop_s
        self.gpu_memory_gb = gpu_memory_gb
        self._model = None

    def setup(self) -> None:
        """Initialize the TransNetV2 model.

        Loads model weights from model_dir. This should be called once
        before processing any videos.

        Raises:
            ImportError: If torch or the TransNetV2 model module is not available.
        """
        try:
            import torch
            from nemo_curator.models.transnetv2 import TransNetV2

            device = "cuda" if torch.cuda.is_available() else "cpu"
            self._model = TransNetV2(model_dir=self.model_dir)
            self._model.to(device)
            self._model.eval()
            logger.info("TransNetV2 model loaded on %s", device)
        except ImportError:
            logger.warning(
                "TransNetV2 model not available. Install nemo_curator with "
                "video support: pip install nemo_curator[video]"
            )
            raise

    def extract(
        self,
        frames: np.ndarray,
        fps: float,
        duration_s: float,
    ) -> list[dict[str, Any]]:
        """Detect scene boundaries and extract clip spans.

        Args:
            frames: Video frames as uint8 numpy array [N, H, W, 3].
            fps: Frame rate of the input video.
            duration_s: Total video duration in seconds.

        Returns:
            List of clip dictionaries with keys:
                - "start_frame": Start frame index.
                - "end_frame": End frame index.
                - "start_s": Start time in seconds.
                - "end_s": End time in seconds.
                - "duration_s": Clip duration in seconds.
        """
        if self._model is None:
            raise RuntimeError("Model not initialized. Call setup() first.")

        predictions = self._get_predictions(frames)
        scenes = self._get_scenes(predictions, fps)
        filtered = self._filter_scenes(scenes, fps, duration_s)

        logger.info(
            "Detected %d scenes, %d clips after filtering (duration: %.1fs)",
            len(scenes),
            len(filtered),
            duration_s,
        )
        return filtered

    def _get_predictions(self, frames: np.ndarray) -> np.ndarray:
        """Run TransNetV2 on frames to get shot boundary predictions.

        Args:
            frames: Video frames [N, H, W, 3].

        Returns:
            Array of boundary probabilities [N].
        """
        import torch

        all_predictions = []
        num_frames = len(frames)

        for start in range(0, num_frames, self.FRAME_BATCH_SIZE):
            end = min(start + self.FRAME_BATCH_SIZE, num_frames)
            batch = frames[start:end]

            # Pad last batch if needed
            if len(batch) < self.FRAME_BATCH_SIZE:
                pad_size = self.FRAME_BATCH_SIZE - len(batch)
                batch = np.concatenate(
                    [batch, np.zeros((pad_size, *batch.shape[1:]), dtype=batch.dtype)]
                )

            batch_tensor = torch.from_numpy(batch).float().unsqueeze(0)
            if torch.cuda.is_available():
                batch_tensor = batch_tensor.cuda()

            with torch.no_grad():
                output = self._model(batch_tensor)
                preds = torch.sigmoid(output[0]).cpu().numpy().squeeze()

            # Trim padding from predictions
            actual_len = min(self.FRAME_BATCH_SIZE, end - start)
            all_predictions.append(preds[:actual_len])

        return np.concatenate(all_predictions)

    def _get_scenes(
        self, predictions: np.ndarray, fps: float
    ) -> list[dict[str, Any]]:
        """Convert boundary predictions to scene intervals.

        Args:
            predictions: Array of boundary probabilities.
            fps: Video frame rate.

        Returns:
            List of scene dictionaries with frame and time boundaries.
        """
        boundaries = np.where(predictions > self.threshold)[0]
        scenes = []
        prev_boundary = 0

        for boundary in boundaries:
            if boundary > prev_boundary:
                scenes.append({
                    "start_frame": prev_boundary,
                    "end_frame": boundary,
                    "start_s": prev_boundary / fps,
                    "end_s": boundary / fps,
                    "duration_s": (boundary - prev_boundary) / fps,
                })
            prev_boundary = boundary

        # Add final scene
        if prev_boundary < len(predictions):
            scenes.append({
                "start_frame": prev_boundary,
                "end_frame": len(predictions) - 1,
                "start_s": prev_boundary / fps,
                "end_s": (len(predictions) - 1) / fps,
                "duration_s": (len(predictions) - 1 - prev_boundary) / fps,
            })

        return scenes

    def _filter_scenes(
        self,
        scenes: list[dict[str, Any]],
        fps: float,
        duration_s: float,
    ) -> list[dict[str, Any]]:
        """Filter scenes by duration constraints and apply cropping.

        Args:
            scenes: Raw scene boundaries.
            fps: Video frame rate.
            duration_s: Total video duration.

        Returns:
            Filtered and potentially split clip list.
        """
        clips = []
        crop_frames = int(self.crop_s * fps) if self.crop_s else 0

        for scene in scenes:
            start = scene["start_frame"] + crop_frames
            end = scene["end_frame"] - crop_frames

            if end <= start:
                continue

            scene_duration = (end - start) / fps

            # Skip clips shorter than minimum
            if self.min_length_s and scene_duration < self.min_length_s:
                continue

            # Handle clips longer than maximum
            if self.max_length_s and scene_duration > self.max_length_s:
                if self.max_length_mode == "truncate":
                    end = start + int(self.max_length_s * fps)
                    clips.append(self._make_clip(start, end, fps))
                elif self.max_length_mode == "stride":
                    stride_frames = int(self.max_length_s * fps)
                    for s in range(start, end, stride_frames):
                        e = min(s + stride_frames, end)
                        if (e - s) / fps >= (self.min_length_s or 0):
                            clips.append(self._make_clip(s, e, fps))
            else:
                clips.append(self._make_clip(start, end, fps))

        return clips

    @staticmethod
    def _make_clip(start_frame: int, end_frame: int, fps: float) -> dict[str, Any]:
        """Create a clip dictionary from frame indices."""
        return {
            "start_frame": start_frame,
            "end_frame": end_frame,
            "start_s": start_frame / fps,
            "end_s": end_frame / fps,
            "duration_s": (end_frame - start_frame) / fps,
        }

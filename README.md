# NVIDIA NeMo Curator Video Curation Pipeline

> End-to-end GPU-accelerated pipeline for curating high-quality video clip datasets from raw video files, designed for training video generation models and world foundation models.

## Overview

### What is this?

This pipeline takes a collection of raw, long-form videos and transforms them into a curated dataset of short, high-quality video clips with rich metadata. Each clip comes with machine-generated captions, dense vector embeddings, and quality scores -- ready for training video generation models, world simulators, or video retrieval systems.

### Why use this?

Curating video training data manually is impractical at scale. Raw video collections contain static segments, duplicate content, low-quality footage, and clips that lack useful training signal. This pipeline automates the full curation process: splitting videos into meaningful clips via scene detection, filtering out low-quality content, generating descriptive captions, computing semantic embeddings, and removing near-duplicates -- all on GPU for throughput at scale.

### When to use this?

Use this pipeline when you have raw video files and need curated training data for:

- **Video generation models** (e.g., diffusion-based video synthesis)
- **World foundation models** (e.g., training world simulators from video)
- **Video retrieval systems** (semantic search over video clip databases)
- **Video understanding research** (pre-training visual representation models)

**Example use cases:**
- Processing 100K+ YouTube downloads into a training dataset for a video diffusion model
- Curating surveillance footage into a labeled dataset for activity recognition
- Building a searchable video clip database with semantic embeddings and captions

---

## Quick Start

### Prerequisites

- Python 3.10+
- FFmpeg installed and available on PATH (`apt install ffmpeg` or `brew install ffmpeg`)
- NVIDIA GPU with CUDA support (required for TransNetV2, aesthetic filtering, captioning, and embeddings)
- 20+ GB GPU memory recommended for full pipeline (captioning + embedding stages)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-nvidia-nemo-curator-video-curation-pipeline.git
cd workflow-nvidia-nemo-curator-video-curation-pipeline
pip install -r requirements.txt
```

For GPU-accelerated stages (scene detection, filtering, captioning, embeddings, deduplication):

```bash
pip install nemo_curator[video]     # Video curation stages
pip install nemo_curator[gpu]       # GPU deduplication (RAPIDS)
```

### Basic Usage

```bash
# Run the full pipeline with default configuration
python scripts/run_pipeline.py --input ./data/raw_videos --output ./data/curated_output

# Use a custom configuration file
python scripts/run_pipeline.py --config config/pipeline_config.yaml

# Run with fixed-stride clipping (no GPU needed for clipping)
python scripts/run_pipeline.py --input ./data/videos --output ./data/output --clipping-method fixed_stride

# Dry run (log what would happen without writing files)
python scripts/run_pipeline.py --input ./data/videos --output ./data/output --dry-run
```

### Running Individual Stages

```bash
# Just discover and inspect videos
python scripts/run_single_stage.py ingestion --input ./data/videos --read-metadata

# Test clip extraction parameters
python scripts/run_single_stage.py clipping --clip-len 10 --clip-stride 10 --duration 120

# Test motion filtering with custom threshold
python scripts/run_single_stage.py filtering --motion-threshold 0.001
```

---

## Project Structure

```
workflow-nvidia-nemo-curator-video-curation-pipeline/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── pipeline_config.yaml        # Default pipeline configuration
├── src/
│   ├── __init__.py
│   ├── pipeline.py                 # Main pipeline orchestrator
│   ├── ingestion/                  # Stage 1: Video file discovery and reading
│   │   ├── __init__.py
│   │   ├── file_partitioner.py     # File grouping for parallel processing
│   │   └── video_reader.py         # Video loading and metadata extraction
│   ├── clipping/                   # Stage 2-3: Clip extraction and transcoding
│   │   ├── __init__.py
│   │   ├── transnetv2_extractor.py # Scene-based clip extraction (GPU)
│   │   ├── fixed_stride_extractor.py # Uniform-interval clip extraction (CPU)
│   │   ├── clip_transcoder.py      # H.264 clip encoding via FFmpeg
│   │   └── frame_extractor.py      # Frame extraction for downstream stages
│   ├── filtering/                  # Stage 4: Quality-based clip filtering
│   │   ├── __init__.py
│   │   ├── motion_filter.py        # Motion vector analysis filter
│   │   └── aesthetic_filter.py     # CLIP-based aesthetic quality filter (GPU)
│   ├── captioning/                 # Stage 5: VLM caption generation
│   │   ├── __init__.py
│   │   ├── caption_preparer.py     # Frame windowing and prompt formatting
│   │   ├── caption_generator.py    # Qwen2.5-VL caption generation (GPU)
│   │   └── caption_enhancer.py     # Qwen2.5 LLM caption refinement (GPU)
│   ├── embedding/                  # Stage 6: Semantic embedding computation
│   │   ├── __init__.py
│   │   └── cosmos_embed1.py        # Cosmos-Embed1 frame prep + embedding (GPU)
│   ├── deduplication/              # Stage 7: Near-duplicate removal
│   │   ├── __init__.py
│   │   └── semantic_dedup.py       # KMeans + pairwise similarity dedup (GPU)
│   ├── export/                     # Stage 8: Output writing
│   │   ├── __init__.py
│   │   └── clip_writer.py          # Multi-threaded clip and metadata writer
│   └── utils/                      # Shared utilities
│       ├── __init__.py
│       ├── config.py               # YAML configuration loader
│       └── logging.py              # Logging setup
├── scripts/
│   ├── run_pipeline.py             # Full pipeline entry point
│   └── run_single_stage.py         # Individual stage runner
└── tests/
    ├── __init__.py
    ├── test_config.py
    ├── test_ingestion.py
    ├── test_clipping.py
    └── test_filtering.py
```

**Why this structure?** The pipeline is organized as a data processing workflow with each stage in its own directory. This mirrors the 8-step execution flow (ingestion -> clipping -> frame extraction -> filtering -> captioning -> embedding -> deduplication -> export) and makes it easy to modify or extend individual stages without affecting others. Each directory contains self-contained components with clear input/output contracts.

---

## Configuration

All pipeline parameters are controlled through `config/pipeline_config.yaml`. CLI flags override config values.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `general.input_video_path` | Directory containing raw video files | `./data/raw_videos` |
| `general.output_path` | Output directory for curated clips | `./data/curated_output` |
| `clipping.method` | Clip extraction method: `transnetv2` or `fixed_stride` | `transnetv2` |
| `clipping.transnetv2.threshold` | Scene boundary detection confidence (lower = more splits) | `0.4` |
| `clipping.transnetv2.min_length_s` | Minimum clip duration in seconds | `2.0` |
| `clipping.transnetv2.max_length_s` | Maximum clip duration in seconds | `10.0` |
| `filtering.motion.global_mean_threshold` | Motion score cutoff for static clip removal | `0.00098` |
| `filtering.aesthetic.score_threshold` | Minimum CLIP aesthetic score (0-1) | `0.5` |
| `captioning.generation.caption_batch_size` | VLM inference batch size | `16` |
| `embedding.variant` | Cosmos-Embed1 resolution: `224p`, `336p`, `448p` | `336p` |
| `deduplication.n_clusters` | KMeans clusters for semantic dedup | `1000` |
| `deduplication.eps` | Similarity threshold for duplicate detection | `0.05` |
| `export.max_workers` | Thread pool size for output writing | `6` |

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Video Ingestion

Place your raw video files in a directory. Supported formats: MP4, AVI, MKV, MOV, WebM.

```bash
# The pipeline discovers all video files recursively
python scripts/run_pipeline.py --input /path/to/videos --output /path/to/output
```

#### 2. Clipping Strategy

Choose between scene-based and fixed-stride clipping:

```yaml
# In config/pipeline_config.yaml
clipping:
  method: "transnetv2"      # Scene detection (GPU required)
  # method: "fixed_stride"  # Uniform intervals (CPU only)
```

TransNetV2 produces clips aligned to scene boundaries, resulting in more semantically coherent clips. Fixed-stride produces uniform-length clips at regular intervals, which is simpler and doesn't require a GPU.

#### 3. Filtering Thresholds

Adjust filtering to balance quality vs. dataset size:

```yaml
filtering:
  motion:
    global_mean_threshold: 0.00098  # Increase to be stricter
  aesthetic:
    score_threshold: 0.5            # Increase for higher visual quality
    reduction: "min"                # "min" is more conservative than "mean"
```

#### 4. Captioning

The pipeline supports a two-stage captioning approach:
1. **Generation**: Qwen2.5-VL-7B produces initial captions from video frames
2. **Enhancement** (optional): Qwen2.5-14B refines captions for better coherence

#### 5. Semantic Deduplication

Controls the trade-off between dataset uniqueness and size:

```yaml
deduplication:
  n_clusters: 1000   # More clusters = finer grouping, slower processing
  eps: 0.05          # Lower eps = stricter dedup, removes more clips
```

### Advanced Options

```bash
# Skip deduplication (useful for small datasets)
python scripts/run_pipeline.py --input ./data/videos --output ./output --skip-dedup

# Verbose debug logging
python scripts/run_pipeline.py --config config/pipeline_config.yaml --log-level DEBUG
```

### Output Structure

After running the pipeline, the output directory contains:

```
output/
├── clips/              # H.264 MP4 clip files
│   ├── a1b2c3d4.mp4
│   └── ...
├── metas/              # Per-clip JSON metadata (timing, scores, captions)
│   ├── a1b2c3d4.json
│   └── ...
├── ce1_embd/           # Cosmos-Embed1 embedding pickle files
│   ├── a1b2c3d4.pkl
│   └── ...
├── ce1_embd_parquet/   # Embedding parquet for bulk retrieval
└── previews/           # WebP preview thumbnails
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The project follows standard Python conventions with type hints on all public APIs. Format with:

```bash
pip install ruff
ruff check src/ tests/
ruff format src/ tests/
```

---

## References

- [NVIDIA NeMo Curator Repository](https://github.com/NVIDIA/NeMo-Curator)
- [NeMo Curator Documentation](https://docs.nvidia.com/nemo-framework/user-guide/latest/datacuration/index.html)
- [TransNetV2: Fast Shot Transition Detection](https://arxiv.org/abs/2008.04838)
- [Cosmos-Embed1 Multimodal Embeddings](https://github.com/NVIDIA/Cosmos)
- [Qwen2.5-VL Vision-Language Model](https://github.com/QwenLM/Qwen2.5-VL)

---

## License

This project is provided under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).
Based on [NVIDIA NeMo Curator](https://github.com/NVIDIA/NeMo-Curator), which is licensed under Apache 2.0.

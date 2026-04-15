# sahi.rs

A high-performance Rust implementation of [SAHI (Slicing Aided Hyper Inference)](https://github.com/obss/sahi) for improved small object detection.

## What is SAHI?

Standard object detection models struggle with small objects in high-resolution images. When an image is resized to fit the model's input dimensions (e.g., 640x640), small objects lose critical detail and become undetectable.

SAHI solves this by **slicing the image into overlapping tiles**, running inference on each tile at full resolution, and then **merging the results** back into the original image coordinate space. This dramatically improves detection of small objects while maintaining the ability to detect larger ones.

Because overlapping tiles produce duplicate detections at tile boundaries, SAHI applies **postprocessing algorithms** (NMS, NMM, or GREEDYNMM) to merge or suppress these duplicates into clean, final results.

## Pipeline Overview

```mermaid
flowchart LR
    A["Input Image"] --> B["Slicer"]
    B -->|"overlapping tiles"| C["Backend\n(CPU / CUDA)"]
    C --> D["InferenceCallback\n(your model)"]
    D -->|"per-slice detections"| E["Postprocessor"]
    E -->|"translate + NMS"| F["Final Detections"]
```

## Why sahi.rs?

| | Python SAHI (obss/sahi) | sahi.rs |
|---|---|---|
| **Slice extraction** | Sequential CPU | Parallel (rayon) or GPU (CUDA kernels) |
| **Batch inference** | Sequential per-slice | `infer_batch()` for all slices at once |
| **GPU pipelining** | No | Extract chunk N+1 while inferring chunk N |
| **Multi-stream** | No | Configurable CUDA streams for concurrent extraction |
| **Python support** | Native | PyO3 bindings (accepts numpy arrays) |
| **Model support** | 10+ backends | Any model via callback + built-in YOLOv8 ONNX |
| **TensorRT** | Via wrapper | Native `onnx-tensorrt` feature |

## Documentation

| Page | Description |
|------|-------------|
| [[Architecture]] | System design, pipeline flow, module map, backend architecture |
| [[NMS Algorithms\|NMS-Algorithms]] | Non-Maximum Suppression variants with visual illustrations |
| [[Getting Started\|Getting-Started]] | Installation, build commands, feature flags, first example |
| [[Configuration]] | All configuration options and tuning guidance |
| [[Python Integration\|Python-Integration]] | PyO3 bindings, maturin setup, Python usage examples |
| [[API Reference\|API-Reference]] | Key types, method signatures, format conversions |
| [[Edge Deployment\|Edge-Deployment]] | TensorRT, Jetson, quantization, edge-cloud architectures |

## Quick Start

**Rust:**
```rust
use sahi::{Sahi, ImageData, callback};

let sahi = Sahi::builder()
    .slice_size(640, 640)
    .overlap(0.2, 0.2)
    .build();

let model = callback(|img: &ImageData| {
    Ok(vec![]) // Your model inference here
});

let detections = sahi.predict(&image, &model)?;
```

**Python:**
```python
from sahi_rs import Sahi, Detection, BoundingBox

sahi = Sahi(slice_width=640, slice_height=640)
detections = sahi.predict(image_numpy, your_detector)
```

## Links

- [GitHub Repository](https://github.com/danghoangnhan/sahi.rs)
- [Original SAHI (Python)](https://github.com/obss/sahi) -- the project that inspired this Rust implementation
- [SAHI Paper](https://arxiv.org/abs/2202.06934) -- Akyon et al., IEEE ICIP 2022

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

## Documentation

| Page | Description |
|------|-------------|
| [[Architecture]] | System design, pipeline flow, module map, backend architecture |
| [[NMS Algorithms\|NMS-Algorithms]] | Non-Maximum Suppression variants with visual illustrations |
| [[Getting Started\|Getting-Started]] | Installation, build commands, feature flags, first example |
| [[Configuration]] | All configuration options and tuning guidance |
| [[Python Integration\|Python-Integration]] | PyO3 bindings, maturin setup, Python usage examples |
| [[API Reference\|API-Reference]] | Key types, method signatures, format conversions |

## Links

- [Original SAHI (Python)](https://github.com/obss/sahi) — the project that inspired this Rust implementation
- [crates.io](https://crates.io/crates/sahi) — Rust package
- [docs.rs](https://docs.rs/sahi) — API documentation

# Architecture

## High-Level Pipeline

sahi.rs follows a four-stage pipeline: **slice**, **extract**, **infer**, **merge**.

```mermaid
flowchart LR
    A["Input Image\n(e.g. 1920x1080)"] --> B["Slicer"]
    B -->|"Vec&lt;Slice&gt;"| C["Backend\n(CPU / CUDA)"]
    C -->|"extract pixels"| D["InferenceCallback\n(your model)"]
    D -->|"per-slice\ndetections"| E["Postprocessor"]
    E -->|"translate coords\n+ NMS/NMM"| F["Final Detections\n(image coords)"]
```

## Module Map

```
src/
├── lib.rs           # Public API: Sahi, SahiBuilder, predict()
├── detection.rs     # Re-exports Detection/BoundingBox from annotation
├── slicer.rs        # Image slicing with configurable overlap
├── postprocess.rs   # NMS/NMM/GREEDYNMM result merging
├── inference.rs     # InferenceCallback trait, ImageData
├── error.rs         # Error types (thiserror)
├── annotation/
│   ├── mod.rs       # Exports: FullShape, Detection, BoundingBox
│   ├── bbox.rs      # BoundingBox, AnnotationBoundingBox (COCO/VOC)
│   ├── detection.rs # Detection (bbox, class_id, confidence)
│   ├── mask.rs      # Mask, Polygon, RLE for segmentation
│   └── object.rs    # ObjectAnnotation (bbox + mask + category)
├── model/
│   └── mod.rs       # DetectionModel trait, Category, Device, ModelConfig
├── backend/
│   ├── mod.rs       # Backend trait, factory functions
│   ├── cpu.rs       # CPU backend (sequential processing)
│   └── cuda.rs      # CUDA backend (GPU-accelerated, feature-gated)
└── onnx/            # ONNX Runtime support (feature-gated)
    ├── mod.rs
    ├── session.rs   # OnnxSession, OnnxSessionBuilder
    ├── processor.rs # ImageProcessor, Preprocessor, Letterbox
    └── yolov8/      # YOLOv8 detector implementation
        ├── mod.rs
        ├── model.rs
        └── processor.rs
```

## Data Flow

The full lifecycle of a `sahi.predict()` call:

```mermaid
sequenceDiagram
    participant User
    participant Sahi
    participant Slicer
    participant Backend
    participant Callback as InferenceCallback
    participant Post as Postprocessor

    User->>Sahi: predict(image, callback)
    Sahi->>Slicer: slice(width, height)
    Slicer-->>Sahi: Vec of Slice

    Sahi->>Backend: process_slices(image, slices, callback)

    loop Each slice or batch
        Backend->>Backend: extract_slice(image, slice)
        Backend->>Callback: infer(slice_image)
        Callback-->>Backend: Vec of Detection (slice coords)
    end

    Backend-->>Sahi: Vec of (Slice, Vec of Detection)

    alt include_full_image = true
        Sahi->>Callback: infer(full_image)
        Callback-->>Sahi: Vec of Detection
    end

    Sahi->>Post: stitch(slice_detections)
    Post->>Post: translate to image coords
    Post->>Post: filter by confidence
    Post->>Post: apply NMS / NMM / GREEDYNMM
    Post-->>Sahi: Vec of Detection (image coords)

    Sahi-->>User: final detections
```

## Image Slicing

The `Slicer` divides an image into overlapping rectangular tiles. Overlap ensures objects at tile boundaries are fully captured by at least one tile.

**Parameters:**
- `slice_width` / `slice_height` — tile dimensions (default: 640x640)
- `overlap_width_ratio` / `overlap_height_ratio` — fraction of overlap (default: 0.2, max: 0.9)

**Step calculation:**
```
step = slice_size * (1.0 - overlap_ratio)
```

**Example:** 1920x1080 image, 640x640 slices, 20% overlap

```mermaid
block-beta
    columns 4
    block:row1:4
        columns 4
        s0["Slice 0\n(0, 0)\n640x640"]
        space
        s1["Slice 1\n(512, 0)\n640x640"]
        space
    end
    block:row2:4
        columns 4
        space
        s2["Slice 2\n(1024, 0)\n640x640"]
        space
        s3["Slice 3\n(1280, 0)\n640x440"]
    end
```

```
step_x = 640 * 0.8 = 512
step_y = 640 * 0.8 = 512

Row 0: (0,0), (512,0), (1024,0), (1280,0)  — 4 slices
Row 1: (0,512), (512,512), (1024,512), (1280,512)  — 4 slices
Total: 8 slices with 128px overlap between adjacent tiles
```

Edge slices are clipped to the image boundary, so the last slice in each row/column may be smaller.

## Backend Architecture

Backends handle slice extraction and inference orchestration. The `Backend` trait abstracts CPU and GPU execution:

```mermaid
classDiagram
    class Backend {
        <<trait>>
        +process_slices(image, slices, callback) Vec~(Slice, Vec~Detection~)~
        +name() str
        +is_available() bool
    }

    class CpuBackend {
        -config: CpuBackendConfig
        +new() CpuBackend
    }

    class CudaBackend {
        -config: CudaBackendConfig
        -device: Option~CudaDevice~
        -kernel_loaded: bool
        +upload_image(data) CudaSlice
        +extract_slice_gpu(src, slice) CudaSlice
        +download(gpu_data) Vec~u8~
    }

    Backend <|.. CpuBackend : implements
    Backend <|.. CudaBackend : implements
```

### CPU Backend

Sequential processing: for each slice, extract pixels from the source image on CPU, then call the inference callback. Simple and always available.

### CUDA Backend

Optimized GPU path:

1. **Upload once** — the full image is transferred to GPU memory a single time
2. **GPU slice extraction** — a custom PTX kernel (`extract_slice_kernel`) runs on the GPU to crop each tile, avoiding CPU-GPU round-trips per slice
3. **Batch processing** — slices are processed in configurable batches (`max_batch_size`, default: 8)
4. **CPU fallback** — if the kernel fails to load, extraction falls back to CPU automatically

```mermaid
flowchart TD
    A["Full image on CPU"] --> B["Upload to GPU (once)"]
    B --> C{"Kernel loaded?"}
    C -->|Yes| D["Extract slices on GPU\n(PTX kernel, 16x16 blocks)"]
    C -->|No| E["Extract slices on CPU\n(fallback)"]
    D --> F["Download slice pixels"]
    E --> F
    F --> G["Run inference callback"]
    G --> H["Collect detections"]
```

The PTX kernel uses 16x16 thread blocks where each thread copies one pixel (all channels) from the source image at the correct offset to the destination slice buffer.

## Key Design Patterns

### Builder Pattern
`Sahi::builder()` provides a fluent API for configuration. All parameters have sensible defaults — you only set what you want to customize.

### Callback Pattern
Models are integrated via the `InferenceCallback` trait or closure-based `callback()` helper. This keeps sahi.rs model-agnostic — bring any detector (YOLO, DETR, custom, etc.).

### Trait Objects
`BoxedBackend` (`Box<dyn Backend>`) enables runtime backend selection. The `default_backend()` factory auto-selects CUDA if available, otherwise CPU.

### Coordinate Translation
Detections from each slice are in slice-local coordinates (0,0 at top-left of the tile). The `Postprocessor.stitch()` method translates them to full-image coordinates by adding the slice's (x, y) offset before applying NMS.

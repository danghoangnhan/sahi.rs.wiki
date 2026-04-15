# API Reference

## Core

### Sahi

Main entry point that orchestrates slicing, inference, and postprocessing.

```rust
let sahi = Sahi::builder()
    .slice_size(640, 640)
    .overlap(0.2, 0.2)
    .build();

let detections: Vec<Detection> = sahi.predict(&image, &callback)?;
```

| Method | Description |
|--------|-------------|
| `builder()` | Create a `SahiBuilder` for configuration |
| `predict(image, callback)` | Run sliced inference, returns merged detections |

### SahiBuilder

Fluent builder for `Sahi`. See [[Configuration]] for all options.

| Method | Description |
|--------|-------------|
| `slice_size(w, h)` | Tile dimensions |
| `overlap(w_ratio, h_ratio)` | Overlap ratios (clamped 0.0--0.9) |
| `match_threshold(t)` | Overlap score for merging/suppression |
| `confidence_threshold(t)` | Minimum confidence |
| `postprocess_type(t)` | `NMS`, `NMM`, or `GREEDYNMM` |
| `match_metric(m)` | `IOU` or `IOS` |
| `class_aware(b)` | Class-aware postprocessing |
| `include_full_image(b)` | Also infer on full image |
| `num_threads(n)` | CPU thread count (0 = auto, requires `parallel` feature) |
| `parallel_inference(b)` | Parallel inference calls (Rust-only callbacks) |
| `cpu()` | Force CPU backend |
| `cuda()` | Force CUDA backend |
| `backend(b)` | Custom backend |

---

## Slicing

### Slicer

Generates tile definitions for an image.

```rust
let slicer = Slicer::new(SlicerConfig::default());
let slices: Vec<Slice> = slicer.slice(1920, 1080);
```

### SlicerConfig

| Field | Type | Default |
|-------|------|---------|
| `slice_width` | `u32` | `640` |
| `slice_height` | `u32` | `640` |
| `overlap_width_ratio` | `f32` | `0.2` |
| `overlap_height_ratio` | `f32` | `0.2` |

### Slice

A tile definition within the source image.

| Field | Type | Description |
|-------|------|-------------|
| `x` | `u32` | X offset in source image |
| `y` | `u32` | Y offset in source image |
| `width` | `u32` | Tile width |
| `height` | `u32` | Tile height |
| `index` | `usize` | Sequential tile index |

---

## Inference

### InferenceCallback

Trait for model integration. Implement this or use the `callback()` helper.

```rust
pub trait InferenceCallback: Send + Sync {
    fn infer(&self, image: &ImageData) -> Result<Vec<Detection>>;
    fn infer_batch(&self, images: &[ImageData]) -> Result<Vec<Vec<Detection>>>;
}
```

`infer_batch` has a default implementation that calls `infer` sequentially. Override for batched inference.

### callback()

Helper to create an `InferenceCallback` from a closure:

```rust
let model = callback(|img: &ImageData| -> Result<Vec<Detection>> {
    // Your model inference here
    Ok(vec![])
});
```

### ImageData

Raw pixel buffer in HWC (Height-Width-Channel) format.

| Field | Type | Description |
|-------|------|-------------|
| `data` | `Vec<u8>` | Raw RGB bytes |
| `width` | `u32` | Image width |
| `height` | `u32` | Image height |
| `channels` | `u32` | Channels (typically 3) |

| Method | Description |
|--------|-------------|
| `from_rgb(data, w, h)` | Create from raw RGB bytes |
| `extract_slice(x, y, w, h)` | Extract a rectangular region |

---

## Detection Types

### Detection

A single detected object.

| Field | Type | Description |
|-------|------|-------------|
| `bbox` | `BoundingBox` | Bounding box |
| `class_id` | `u32` | Class identifier |
| `confidence` | `f32` | Confidence score (0.0-1.0) |
| `class_name` | `Option<String>` | Optional class name |

| Method | Description |
|--------|-------------|
| `new(bbox, class_id, confidence, class_name)` | Constructor |
| `translate(dx, dy)` | Shift bbox by offset (returns new Detection) |
| `clip(w, h)` | Clip bbox to image bounds |
| `area()` | Bounding box area |
| `iou(other)` | IoU with another detection |

### BoundingBox

Axis-aligned rectangle stored as `(x, y, width, height)`.

| Field | Type | Description |
|-------|------|-------------|
| `x` | `f32` | Top-left X coordinate |
| `y` | `f32` | Top-left Y coordinate |
| `width` | `f32` | Box width |
| `height` | `f32` | Box height |

| Method | Description |
|--------|-------------|
| `new(x, y, w, h)` | Constructor |
| `area()` | Width * height |
| `x2()` / `y2()` | Right / bottom edge |
| `iou(other)` | Intersection over Union |
| `ios(other)` | Intersection over Smaller |
| `translate(dx, dy)` | Shift by offset |
| `clip(w, h)` | Clip to bounds |
| `get_expanded(ratio, max_w, max_h)` | Expand by ratio, clipped to max |
| `to_coco()` | Convert to `[x, y, w, h]` array |
| `to_voc()` | Convert to `[xmin, ymin, xmax, ymax]` array |
| `from_corners(x1, y1, x2, y2)` | Create from corner coordinates |

#### Format Conversions

```rust
let bbox = BoundingBox::new(10.0, 20.0, 30.0, 40.0);

let coco: [f32; 4] = bbox.to_coco();   // [10, 20, 30, 40] — x, y, w, h
let voc: [f32; 4] = bbox.to_voc();     // [10, 20, 40, 60] — xmin, ymin, xmax, ymax

let from_voc = BoundingBox::from_corners(10.0, 20.0, 40.0, 60.0);
```

---

## Annotation

### ObjectAnnotation

Full annotation with bounding box, optional mask, and category. Used for instance segmentation.

```rust
let ann = ObjectAnnotation::from_coco_bbox(
    [100.0, 100.0, 50.0, 50.0],  // COCO bbox
    0,                            // category_id
    Some("person"),               // category_name
    [480, 640],                   // full_shape [h, w]
    Some([100.0, 200.0]),         // shift_amount
);

let shifted = ann.get_shifted();
let detection = shifted.to_detection(0.95);
```

### AnnotationBoundingBox

BoundingBox with shift tracking for coordinate translation through the SAHI pipeline.

| Field | Type | Description |
|-------|------|-------------|
| `minx` / `miny` | `f32` | Top-left corner |
| `maxx` / `maxy` | `f32` | Bottom-right corner |
| `shift_x` / `shift_y` | `f32` | Accumulated shift amount |

### Mask

Segmentation mask supporting multiple formats.

| Variant | Description |
|---------|-------------|
| `Polygon(Vec<Polygon>)` | List of polygon contours |
| `Rle(RleData)` | Run-length encoded mask |
| `Bool(Vec<Vec<bool>>)` | Boolean pixel mask |

### FullShape

Image dimensions as `[height, width]`.

---

## Postprocessing

### Postprocessor

Merges slice-relative detections into final image-coordinate results.

```rust
let postprocessor = Postprocessor::new(PostprocessConfig::default());
let results = postprocessor.stitch(&slice_detections);
```

### PostprocessType

| Variant | Description |
|---------|-------------|
| `NMS` | Suppress overlapping boxes, keep highest confidence |
| `NMM` | Merge overlapping boxes into union, average confidence |
| `GREEDYNMM` | Greedy merge with growing anchor (default) |

### MatchMetric

| Variant | Description |
|---------|-------------|
| `IOU` | Intersection over Union (default) |
| `IOS` | Intersection over Smaller area |

See [[NMS Algorithms|NMS-Algorithms]] for detailed explanations.

---

## Model

### DetectionModel

Trait for models with lifecycle management.

```rust
pub trait DetectionModel {
    fn config(&self) -> &ModelConfig;
    fn load(&mut self) -> Result<()>;
    fn is_loaded(&self) -> bool;
    fn unload(&mut self);
    fn predict(&self, image: &ImageData) -> Result<Vec<Detection>>;
    fn predict_batch(&self, images: &[ImageData]) -> Result<Vec<Vec<Detection>>>;
}
```

### ModelCallback

Adapter that wraps a `DetectionModel` as an `InferenceCallback`:

```rust
let callback = ModelCallback::new(my_model);
sahi.predict(&image, &callback)?;
```

### Category

Detection category with cheap cloning via `Arc<str>`.

| Field | Type | Description |
|-------|------|-------------|
| `id` | `u32` | Category ID |
| `name` | `Arc<str>` | Category name |

### Device

Execution device for model inference.

| Variant | Description |
|---------|-------------|
| `Cpu` | CPU execution |
| `Cuda(u32)` | CUDA GPU with device ID |
| `Mps` | Apple Metal Performance Shaders |
| `Auto` | Auto-select (CUDA if available, else CPU) |

Parseable from strings: `"cpu"`, `"cuda"`, `"cuda:0"`, `"mps"`, `"auto"`

---

## Backend

### Backend (trait)

```rust
pub trait Backend: Send + Sync + Debug {
    fn process_slices(&self, image: &ImageData, slices: &[Slice],
                      callback: &dyn InferenceCallback) -> Result<Vec<(Slice, Vec<Detection>)>>;
    fn name(&self) -> &'static str;
    fn is_available(&self) -> bool;
}
```

### CpuBackend

Always available. Sequential by default; parallel slice extraction with the `parallel` feature.

| Method | Description |
|--------|-------------|
| `new()` | Default configuration |
| `with_config(config)` | Custom `CpuBackendConfig` |
| `with_threads(n)` | Set thread count (builder-style) |
| `with_parallel_inference(b)` | Enable parallel inference (builder-style) |
| `config()` | Get current `CpuBackendConfig` |

### CpuBackendConfig

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `num_threads` | `usize` | `0` | Thread count (0 = auto). Requires `parallel` feature. |
| `parallel_inference` | `bool` | `false` | Parallel inference. **Not safe** with Python/GIL callbacks. |

### CudaBackend

GPU-accelerated backend (requires `cuda` feature). Uploads image once, extracts slices concurrently via CUDA streams, supports extract/infer pipelining.

| Method | Description |
|--------|-------------|
| `new()` | Default configuration |
| `with_config(config)` | Custom `CudaBackendConfig` |
| `device()` | Get CUDA device handle |
| `kernel_loaded()` | Check if PTX kernel is loaded |
| `config()` | Get current config |
| `upload_image(image)` | Upload image to GPU |
| `download(gpu_data)` | Download data from GPU |

### CudaBackendConfig

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `device_id` | `usize` | `0` | GPU device index |
| `num_streams` | `usize` | `2` | CUDA streams for concurrent extraction |
| `max_batch_size` | `usize` | `8` | Max slices per inference batch |
| `pipeline` | `bool` | `true` | Overlap GPU extraction with CPU inference across chunks |

### BoxedBackend

Type alias: `Box<dyn Backend>`. Used for runtime backend selection.

### default_backend()

Factory function: returns `CudaBackend` if available, otherwise `CpuBackend`.

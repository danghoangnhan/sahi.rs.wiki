# Configuration

## SahiBuilder

The primary way to configure sahi.rs. All parameters have sensible defaults.

```rust
let sahi = Sahi::builder()
    .slice_size(640, 640)
    .overlap(0.2, 0.2)
    .match_threshold(0.5)
    .confidence_threshold(0.25)
    .postprocess_type(PostprocessType::GREEDYNMM)
    .match_metric(MatchMetric::IOU)
    .class_aware(true)
    .include_full_image(false)
    .cpu()      // or .cuda()
    .build();
```

| Method | Type | Default | Description |
|--------|------|---------|-------------|
| `slice_size(w, h)` | `u32, u32` | `640, 640` | Tile dimensions in pixels |
| `overlap(w_ratio, h_ratio)` | `f32, f32` | `0.2, 0.2` | Overlap ratio (0.0-0.9) |
| `match_threshold(t)` | `f32` | `0.5` | Overlap score above which boxes are merged/suppressed |
| `confidence_threshold(t)` | `f32` | `0.25` | Minimum confidence to keep a detection |
| `postprocess_type(t)` | `PostprocessType` | `GREEDYNMM` | Algorithm: `NMS`, `NMM`, or `GREEDYNMM` |
| `match_metric(m)` | `MatchMetric` | `IOU` | Overlap metric: `IOU` or `IOS` |
| `class_aware(b)` | `bool` | `true` | Only compare detections of the same class |
| `include_full_image(b)` | `bool` | `false` | Also run inference on the full (unsliced) image |
| `cpu()` | — | — | Force CPU backend |
| `cuda()` | — | — | Force CUDA backend (requires `cuda` feature) |
| `backend(b)` | `BoxedBackend` | auto | Provide a custom backend |

## SlicerConfig

Controls how the image is divided into tiles.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `slice_width` | `u32` | `640` | Width of each tile |
| `slice_height` | `u32` | `640` | Height of each tile |
| `overlap_width_ratio` | `f32` | `0.2` | Horizontal overlap (clamped to 0.9 max) |
| `overlap_height_ratio` | `f32` | `0.2` | Vertical overlap (clamped to 0.9 max) |

**Step formula:** `step = slice_size * (1.0 - overlap_ratio)`

Larger overlap catches more boundary objects but increases the number of slices (and inference cost).

## PostprocessConfig

Controls how duplicate detections are merged after sliced inference.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `match_threshold` | `f32` | `0.5` | Overlap score threshold for merging/suppressing |
| `confidence_threshold` | `f32` | `0.25` | Discard detections below this confidence |
| `class_aware` | `bool` | `true` | Only compare within the same class |
| `postprocess_type` | `PostprocessType` | `GREEDYNMM` | `NMS`, `NMM`, or `GREEDYNMM` |
| `match_metric` | `MatchMetric` | `IOU` | `IOU` or `IOS` |

See [[NMS Algorithms|NMS-Algorithms]] for detailed explanations of each algorithm and metric.

## CudaBackendConfig

Configuration for the CUDA backend (requires `cuda` feature).

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `device_id` | `u32` | `0` | GPU device index |
| `num_streams` | `u32` | `2` | Number of CUDA streams for concurrent execution |
| `max_batch_size` | `usize` | `8` | Maximum slices per inference batch |

## ModelConfig

Configuration for models implementing the `DetectionModel` trait.

```rust
let config = ModelConfig::builder()
    .model_path("/path/to/model.onnx")
    .device(Device::Cuda(0))
    .confidence_threshold(0.5)
    .mask_threshold(0.5)
    .image_size(640)
    .add_category(0, "person")
    .add_category(1, "car")
    .load_at_init(true)
    .build();
```

| Method | Type | Default | Description |
|--------|------|---------|-------------|
| `model_path(p)` | `String` | `None` | Path to model weights |
| `config_path(p)` | `String` | `None` | Path to model config file |
| `device(d)` | `Device` | `Cpu` | Execution device: `Cpu`, `Cuda(id)`, `Mps`, `Auto` |
| `confidence_threshold(t)` | `f32` | `0.3` | Model-level confidence threshold |
| `mask_threshold(t)` | `f32` | `0.5` | Segmentation mask threshold |
| `image_size(s)` | `u32` | `None` | Model input size (e.g., 640) |
| `add_category(id, name)` | `u32, &str` | empty | Add a category mapping |
| `load_at_init(b)` | `bool` | `true` | Load model weights on construction |

**Device strings:** `"cpu"`, `"cuda"`, `"cuda:0"`, `"cuda:1"`, `"mps"`, `"auto"`

## Tuning Tips

### Slice Size
- Match your model's input size (e.g., 640 for YOLOv8) to avoid unnecessary resizing
- Smaller slices = better small object detection but more inference calls
- Larger slices = faster but may miss small objects

### Overlap Ratio
- 0.2 (20%) is a good default for most cases
- Increase to 0.3-0.4 if objects frequently straddle tile boundaries
- Higher overlap = more slices = more inference cost

### Match Threshold
- Lower values (0.3-0.4) = more aggressive merging, fewer output boxes
- Higher values (0.6-0.7) = more conservative, may retain near-duplicates
- 0.5 is a balanced default

### Confidence Threshold
- Set based on your model's typical output distribution
- Lower = more detections (including false positives)
- Higher = fewer, more reliable detections

### IOU vs IOS
- Use **IOU** (default) for general detection tasks
- Use **IOS** when small objects may be fully contained inside larger detections (nested boxes)

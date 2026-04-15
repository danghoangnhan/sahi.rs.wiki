# Getting Started

## Prerequisites

- **Rust** toolchain (1.70+) — [install via rustup](https://rustup.rs/)
- **CUDA toolkit** (12.x) — only if using the `cuda` feature

## Add as Dependency

```toml
[dependencies]
sahi = "0.1"

# With CPU parallelism
sahi = { version = "0.1", features = ["parallel"] }

# With CUDA support
sahi = { version = "0.1", features = ["cuda"] }

# With ONNX model support
sahi = { version = "0.1", features = ["models"] }
```

## Build Commands

```bash
cargo check                        # Check compilation (CPU only)
cargo check --features parallel    # With CPU parallelism (rayon)
cargo check --features cuda        # With CUDA support
cargo test                         # Run all tests
cargo run --example basic          # Run example
```

## Feature Flags

| Feature | Description |
|---------|-------------|
| `parallel` | CPU parallelism via rayon for slice extraction |
| `cuda` | GPU acceleration via cudarc (requires CUDA toolkit) |
| `python` | PyO3 Python bindings |
| `onnx` | ONNX Runtime support for model inference (CPU) |
| `onnx-cuda` | ONNX Runtime with CUDA execution provider |
| `onnx-tensorrt` | ONNX Runtime with TensorRT execution provider |
| `image-processing` | Image loading and preprocessing utilities |
| `models` | Combined: `onnx` + `image-processing` |
| `models-cuda` | Combined: `models` + `onnx-cuda` |
| `models-tensorrt` | Combined: `models` + `onnx-tensorrt` |

## Quick Example

```rust
use sahi::{Sahi, ImageData, Detection, BoundingBox, callback};

fn main() -> sahi::error::Result<()> {
    // Create a SAHI instance with default config (640x640 slices, 20% overlap)
    let sahi = Sahi::builder()
        .slice_size(640, 640)
        .overlap(0.2, 0.2)
        .match_threshold(0.5)
        .confidence_threshold(0.25)
        .build();

    // Define your model as a callback
    let model = callback(|img: &ImageData| {
        // Replace with your actual model inference
        Ok(vec![Detection::new(
            BoundingBox::new(100.0, 100.0, 50.0, 50.0),
            0,
            0.85,
            Some("person".to_string()),
        )])
    });

    // Create or load an image
    let image = ImageData::from_rgb(
        vec![0u8; 1920 * 1080 * 3],
        1920,
        1080,
    );

    // Run sliced inference
    let detections = sahi.predict(&image, &model)?;

    for det in &detections {
        println!(
            "{}: {:.2} at ({:.0}, {:.0}, {:.0}, {:.0})",
            det.class_name.as_deref().unwrap_or("unknown"),
            det.confidence,
            det.bbox.x, det.bbox.y, det.bbox.width, det.bbox.height,
        );
    }

    Ok(())
}
```

## Using with DetectionModel

For models with lifecycle management (load/unload), implement the `DetectionModel` trait:

```rust
use sahi::model::{DetectionModel, ModelConfig, ModelCallback};

// Implement DetectionModel for your model type
impl DetectionModel for MyModel {
    fn config(&self) -> &ModelConfig { &self.config }
    fn load(&mut self) -> Result<()> { /* load weights */ Ok(()) }
    fn is_loaded(&self) -> bool { self.loaded }
    fn unload(&mut self) { self.loaded = false; }
    fn predict(&self, image: &ImageData) -> Result<Vec<Detection>> {
        // Your inference logic
        Ok(vec![])
    }
}

// Wrap in ModelCallback adapter for use with SAHI
let callback = ModelCallback::new(my_model);
let detections = sahi.predict(&image, &callback)?;
```

## Using with YOLOv8 (ONNX)

With the `models` feature, you can use the built-in YOLOv8 detector:

```rust
use sahi::onnx::yolov8::{YOLOv8Detector, YOLOv8Config};
use sahi::model::{DetectionModel, ModelCallback};

let config = YOLOv8Config {
    model_path: "yolov8n.onnx".into(),
    num_classes: 80,
    input_size: 640,
    confidence_threshold: 0.25,
    ..Default::default()
};

let mut detector = YOLOv8Detector::new(config);
detector.load()?;

let callback = ModelCallback::new(detector);
let detections = sahi.predict(&image, &callback)?;
```

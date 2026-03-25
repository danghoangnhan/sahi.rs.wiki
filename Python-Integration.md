# Python Integration

sahi.rs provides Python bindings via [PyO3](https://pyo3.rs/), exposing the full SAHI pipeline as a native Python module.

## Installation

### From PyPI

```bash
pip install sahi-rs
```

### Building from Source

```bash
# Install build dependencies
pip install maturin[patchelf] pytest pillow numpy ruff

# Build and install in development mode
maturin develop --features python,models

# Build with CUDA support
maturin develop --features python,models-cuda

# Build release wheel
maturin build --release --features python,models -o dist
pip install dist/sahi_rs-*.whl
```

### Verify Installation

```bash
python -c "from sahi_rs import Sahi, BoundingBox, Detection; print('OK')"
python -c "import sahi_rs; print(dir(sahi_rs))"
```

## Quick Start

```python
import numpy as np
from sahi_rs import Sahi, BoundingBox, Detection

# Create SAHI instance
sahi = Sahi(slice_width=640, slice_height=640)

# Define your detector callback
def my_detector(image):
    # image is a numpy array (H, W, C), dtype=uint8, RGB
    # Return a list of Detection objects
    return [Detection(
        bbox=BoundingBox(x=100.0, y=100.0, width=50.0, height=50.0),
        class_id=0,
        confidence=0.9,
        class_name="person"
    )]

# Run prediction on a numpy image
image = np.zeros((1080, 1920, 3), dtype=np.uint8)
results = sahi.predict(image, my_detector)

for det in results:
    print(f"{det.class_name}: {det.confidence:.2f} at "
          f"({det.bbox.x:.0f}, {det.bbox.y:.0f}, "
          f"{det.bbox.width:.0f}, {det.bbox.height:.0f})")
```

## Sahi Constructor

```python
sahi = Sahi(
    slice_width=640,                            # Tile width
    slice_height=640,                           # Tile height
    overlap_width=0.2,                          # Horizontal overlap ratio
    overlap_height=0.2,                         # Vertical overlap ratio
    postprocess_type=PostprocessType.GREEDYNMM, # NMS, NMM, or GREEDYNMM
    postprocess_match_metric=MatchMetric.IOU,   # IOU or IOS
    postprocess_match_threshold=0.5,            # Overlap threshold
    confidence_threshold=0.25,                  # Min confidence
    class_aware=True,                           # Class-aware postprocessing
    include_full_image=False,                   # Also infer on full image
)
```

## Detector Callback Contract

Your callback function receives a numpy array and must return a list of `Detection` objects:

```python
def detector(image: np.ndarray) -> list[Detection]:
    """
    Args:
        image: numpy array, shape (H, W, C), dtype uint8, RGB format
               H and W match the slice dimensions (or full image size)

    Returns:
        List of Detection objects with coordinates relative to the input image
        (SAHI handles translation to full-image coordinates)
    """
    ...
```

## Available Types

| Type | Description |
|------|-------------|
| `Sahi` | Main entry point, configures and runs sliced inference |
| `BoundingBox` | Rectangle with `x`, `y`, `width`, `height` (floats) |
| `Detection` | Detection result: `bbox`, `class_id`, `confidence`, `class_name` |
| `ImageData` | Raw image wrapper (usually created internally from numpy) |
| `PostprocessType` | Enum: `NMS`, `NMM`, `GREEDYNMM` |
| `MatchMetric` | Enum: `IOU`, `IOS` |
| `Category` | Category with `id` and `name` |
| `YOLOv8Detector` | Built-in YOLOv8 ONNX detector (requires `models` feature) |

## Using YOLOv8Detector

With the `models` feature, you can use the built-in ONNX YOLOv8 detector directly from Python:

```python
from sahi_rs import Sahi, YOLOv8Detector

# Load a YOLOv8 ONNX model
detector = YOLOv8Detector("yolov8n.onnx")

# Create SAHI instance
sahi = Sahi(slice_width=640, slice_height=640)

# Run inference
results = sahi.predict(image, detector)
```

## Development & Testing

```bash
# Run Python tests
pytest tests/python/ -v

# Lint Python code
ruff check python/ --fix
ruff format python/
```

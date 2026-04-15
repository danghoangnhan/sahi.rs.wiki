# Edge Deployment

## TensorRT Integration

sahi.rs supports TensorRT through the ONNX Runtime TensorRT execution provider via the `onnx-tensorrt` feature.

### Setup

```toml
[dependencies]
sahi = { version = "0.1", features = ["models-tensorrt"] }
```

```rust
use sahi::onnx::yolov8::{YOLOv8Detector, YOLOv8Config};
use sahi::model::{DetectionModel, ModelCallback, Device};

let config = YOLOv8Config {
    model_path: "yolov8n.onnx".into(),
    num_classes: 80,
    input_size: 640,
    confidence_threshold: 0.25,
    ..Default::default()
};

let mut detector = YOLOv8Detector::new(config);
detector.load()?;  // Auto-selects TensorRT EP when available

let callback = ModelCallback::new(detector);
let detections = sahi.predict(&image, &callback)?;
```

The ONNX Runtime TensorRT EP compiles the ONNX graph into an optimized TensorRT engine on first load (cached for subsequent runs). Expect ~5--15% latency overhead vs native TensorRT C API.

### How TensorRT Optimizes SAHI

TensorRT applies three key optimizations that compound across SAHI's multiple inference passes:

| Optimization | Effect | SAHI Impact |
|---|---|---|
| **Layer fusion** (Conv-BN-ReLU → single kernel) | 30--50% latency reduction per inference | Multiplied across all slices |
| **Kernel auto-tuning** (profile hundreds of implementations) | Selects fastest kernel for target GPU | One-time build, reused for all slices |
| **Precision reduction** (FP16/INT8) | 2--4x throughput | Largest single speedup for tiled inference |

### Dynamic Batch Sizes

SAHI's slice count varies with image resolution. TensorRT handles this via optimization profiles:

```
min: (1, 3, 640, 640)     // single slice
opt: (16, 3, 640, 640)    // typical 1080p grid
max: (49, 3, 640, 640)    // 4K image (7x7 grid)
```

**Recommendation:** Pad edge slices to uniform 640x640 rather than using dynamic spatial dimensions. Dynamic shapes trigger kernel reselection with 10--100x latency spikes.

## Precision and Quantization

### FP16 vs INT8 for SAHI

Small objects are **disproportionately affected by quantization** -- their features have lower signal-to-noise ratios, so INT8 rounding errors destroy more discriminative information.

| Precision | mAP50-95 | Inference (ms) | Engine Size | Recommendation |
|-----------|----------|----------------|-------------|----------------|
| FP32 | 0.477 | 7.01ms | 11.4 MB | Development only |
| **FP16** | **0.479** | **4.13ms** | **8.0 MB** | **Safe default for SAHI** |
| INT8 | 0.449 | 3.49ms | 5.5 MB | When latency budget demands it |

*Benchmarks: YOLO26n on Jetson Orin NX 16GB, 640x640 input.*

FP16 preserves accuracy within 0.002 mAP while cutting latency 41%. INT8 saves an additional 15% but costs ~3 mAP. For a 20-slice SAHI pipeline, FP16 saves ~58ms total vs FP32.

### INT8 Calibration for SAHI

If using INT8, calibrate with **sliced crops matching your inference dimensions**. Using full-resolution images for calibration but sliced crops at inference creates a distribution mismatch.

- **Sample count:** 500+ images minimum, 1000+ recommended
- **Algorithm:** MinMax (Ultralytics validated, fast) or Entropy (precision-critical)
- **Mixed precision:** Set both INT8 and FP16 flags -- TensorRT automatically falls back to FP16 for sensitive layers (detection heads, sigmoid)

### QAT vs PTQ

| Approach | Accuracy | Effort | When to Use |
|----------|----------|--------|-------------|
| **PTQ** (Post-Training) | Moderate drop | No retraining | First attempt |
| **QAT** (Quantization-Aware) | Near-FP32 | 10--20 epochs | When PTQ drops >2 mAP |

## Edge Hardware

### NVIDIA Jetson

| Module | TOPS (INT8) | Memory | Power | SAHI Viability |
|--------|-------------|--------|-------|----------------|
| Orin Nano 8GB | 40 | 8GB | 7--15W | Good -- **15 FPS 1080p proven** |
| Orin NX 16GB | 100 | 16GB | 10--25W | Very good |
| AGX Orin 64GB | 275 | 64GB | 15--60W | Excellent |

**Per-slice inference latency (TensorRT, 640x640):**

| Model | Orin Nano INT8 | Orin NX FP16 | Orin NX INT8 |
|-------|---------------|--------------|--------------|
| YOLOv8n | 23.2ms | 5.3ms | 4.5ms |
| YOLOv8s | 28.3ms | 7.9ms | 6.1ms |
| YOLO11n | -- | 5.3ms | 4.5ms |

**Estimated SAHI pipeline latency:**

| Image | Slices | Orin Nano INT8 | Orin NX FP16 |
|-------|--------|---------------|--------------|
| 1080p | ~8 | ~50ms | ~47ms |
| 4K | ~28 | ~180ms (seq) | ~30ms (batch) |

### Memory Budget (Jetson Unified Memory)

CPU and GPU share the same physical RAM on Jetson. SAHI + TensorRT on 4K:

| Component | Size |
|-----------|------|
| TensorRT engine (FP16 YOLOv8n) | ~8 MB |
| Activation memory (batch=28) | ~200--400 MB |
| Detection buffers | ~50--100 MB |
| **Total** | **~500 MB--1 GB** |

### Power Modes

| Power | Use Case |
|-------|----------|
| 7W | Battery-constrained, low-res SAHI (<5 slices) |
| 15W | Standard edge deployment, 1080p SAHI ~15 FPS |
| 25W (Super Mode) | Maximum throughput, 4K batched SAHI |

Sustained inference above 15W requires active cooling. Throttling engages at 80C.

### Other Edge Hardware

| Device | TOPS | Power | Notes |
|--------|------|-------|-------|
| **Hailo-8 + RPi5** | 26 | ~5W | 128 FPS per-slice YOLOv8n, best TOPS/watt |
| **Qualcomm QCS8550** | 52 | ~12W | Competitive, less mature toolchain |
| **Apple M4 (ANE)** | ~38 | varies | Good for iOS/macOS via CoreML |
| **Rockchip RK3588** | 6 | ~8W | Limited -- low slice counts only |
| Google Coral | 4 | 2W | **Abandoned** -- not recommended |
| Intel Movidius | 4 | ~1W | **Discontinued** |

## Edge-Cloud Collaborative Architectures

For scenarios where edge compute is insufficient for full SAHI, split the pipeline:

| Stage | Location | Rationale |
|-------|----------|-----------|
| Slicing | Device/Edge | Lightweight, no model needed |
| Tile filtering | Device/Edge | Reduces bandwidth (skip empty tiles) |
| Inference | Edge server / Cloud | GPU-intensive |
| NMS/Merging | Edge or Device | Relatively lightweight |

**EdgeDuet** [Wang et al., IEEE INFOCOM 2021] demonstrated this split: large objects detected locally, high-priority tiles offloaded for small object detection. Results: +233% small object accuracy, -34.2% latency.

## DeepStream Integration

Native SAHI plugins for DeepStream 8.0 + TensorRT 10 (2025) showed +222% to +3600% detection count improvement for crowded scenes:

```
nvstreammux → nvsahipreprocess → nvinfer → nvsahipostprocess → sink
```

## Rust Cross-Compilation for Jetson

```bash
# Using cross-rs
cross build --target aarch64-unknown-linux-gnu --release --features models

# cudarc on Jetson: dynamic loading mode works with JetPack CUDA libraries
# ort on Jetson: build ONNX Runtime from source for aarch64 + CUDA
```

**Crate compatibility on aarch64:**

| Crate | Jetson Status |
|-------|---------------|
| **cudarc** | Native aarch64 support, dynamic loading with JetPack |
| **ort** | No prebuilt binary -- build ONNX Runtime from source |
| **rayon** | Works out of the box |

## NMS on Edge GPUs

Traditional CPU NMS is O(n^2) and can bottleneck SAHI pipelines with many detections. GPU alternatives:

- **NMS-Raster** [Fluendo, 2025] -- reframes NMS as GPU rendering with Z-buffer depth testing. Linear scalability, sub-ms for 4000 boxes.
- **Work-Efficient Parallel NMS** [Oro et al.] -- map/reduce with adjacency matrix. Tegra X1: 7.36ms for ~3000 detections.
- **NMS-free detectors** (YOLO26, RT-DETR) -- eliminate NMS entirely, but tiled inference still produces tile-boundary duplicates requiring merging.

## Industry Deployments

| Domain | Setup | Performance |
|--------|-------|-------------|
| **Drone surveillance** | YOLOv8s + SAHI + INT8, Orin Nano | 15 FPS 1080p |
| **Maritime** | SAR detection, mixed-precision TRT | 208 FPS 640x640 |
| **Search & rescue** | TEXSAR ADIAT, SAHI + YOLO + ONNX RT | 1280x1280 slices |
| **Agriculture** | SAHI + YOLOv10n, UAV orthophoto maps | 410K annotations |
| **Industrial QC** | YOLOv8 Nano, RPi 500 | 0.932 precision |

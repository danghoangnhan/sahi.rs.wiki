# NMS Algorithms

## Why Postprocessing?

When SAHI slices an image into overlapping tiles, objects near tile boundaries appear in multiple slices. Each slice independently detects the object, producing **duplicate detections** with slightly different bounding boxes and confidence scores.

Postprocessing eliminates these duplicates by comparing all detections and either **suppressing** (removing) or **merging** (combining) overlapping boxes.

```mermaid
flowchart LR
    subgraph Before["Before Postprocessing"]
        B1["Slice 0: person 0.9\n(100, 200, 50, 80)"]
        B2["Slice 1: person 0.85\n(105, 198, 48, 82)"]
        B3["Slice 0: car 0.7\n(400, 300, 120, 60)"]
    end

    Before --> NMS["Postprocessor\n(NMS/NMM/GREEDYNMM)"]

    subgraph After["After Postprocessing"]
        A1["person 0.9\n(100, 200, 50, 80)"]
        A2["car 0.7\n(400, 300, 120, 60)"]
    end

    NMS --> After
```

## Match Metrics

Before comparing detections, a **match score** quantifies how much two boxes overlap. sahi.rs supports two metrics:

### IOU (Intersection over Union)

The standard overlap metric. Measures the ratio of the intersection area to the total area covered by both boxes.

```
IOU = Intersection Area / Union Area
    = Intersection / (Area_A + Area_B - Intersection)
```

```mermaid
flowchart LR
    subgraph IOU["IOU: Intersection / Union"]
        direction TB
        I1["Box A (large)"] --- X1["Overlap region"]
        I2["Box B (large)"] --- X1
        X1 --> R1["IOU = overlap / total covered area"]
    end
```

**Use when:** General purpose. Good default for most detection tasks.

### IOS (Intersection over Smaller)

Measures the ratio of the intersection to the **smaller** box's area. Returns 1.0 when the smaller box is fully contained inside the larger one.

```
IOS = Intersection Area / min(Area_A, Area_B)
```

```mermaid
flowchart LR
    subgraph IOS["IOS: Intersection / Smaller Area"]
        direction TB
        I3["Box A (large)"] --- X2["Overlap region"]
        I4["Box B (small, nested)"] --- X2
        X2 --> R2["IOS = overlap / small box area\n= 1.0 if B is inside A"]
    end
```

**Use when:** Detecting nested objects (e.g., a person inside a vehicle), where IOU would be low but the small object is clearly a duplicate.

## Algorithm 1: NMS (Non-Maximum Suppression)

The classic approach. **Keeps only the highest-confidence detection** in each overlapping group, suppressing (removing) all others.

### How It Works

```
1. Sort all detections by confidence (descending)
2. Take the highest-confidence detection — mark it as KEPT
3. Compare it against all remaining detections:
   - If overlap > threshold AND same class → SUPPRESS (remove)
4. Move to the next unsuppressed detection, repeat from step 2
5. Return all KEPT detections
```

### Step-by-Step Example

```mermaid
flowchart TD
    subgraph Input["Input: 4 detections"]
        D1["A: person, conf=0.92"]
        D2["B: person, conf=0.84\n(overlaps A, IoU=0.72)"]
        D3["C: car, conf=0.78"]
        D4["D: car, conf=0.61\n(overlaps C, IoU=0.65)"]
    end

    Input --> Sort["Sort by confidence:\nA(0.92) > B(0.84) > C(0.78) > D(0.61)"]

    Sort --> Step1["Process A (0.92):\n✅ KEEP A\n❌ Suppress B (IoU=0.72 > 0.5)"]

    Step1 --> Step2["Process C (0.78):\n✅ KEEP C\n❌ Suppress D (IoU=0.65 > 0.5)"]

    Step2 --> Output["Output: 2 detections\nA: person 0.92\nC: car 0.78"]
```

**Characteristics:**
- Preserves original bounding boxes (no modification)
- Confidence scores unchanged
- Best when you want the single most accurate box per object

## Algorithm 2: NMM (Non-Maximum Merging)

Instead of discarding overlapping boxes, NMM **groups** all overlapping detections and **merges** each group into a single detection with a union bounding box.

### How It Works

```
1. Sort all detections by confidence (descending)
2. Take the highest-confidence detection as anchor
3. Find ALL remaining detections that overlap the anchor:
   - If overlap > threshold AND same class → add to group
4. Merge the group:
   - BBox = union of all boxes (min x, min y, max x2, max y2)
   - Confidence = average of all confidences in group
5. Mark all group members as used
6. Repeat from step 2 with remaining unused detections
```

### Step-by-Step Example

```mermaid
flowchart TD
    subgraph Input["Input: 3 overlapping person detections"]
        D1["A: conf=0.90, box=(100, 100, 50, 80)"]
        D2["B: conf=0.82, box=(110, 105, 48, 78)"]
        D3["C: conf=0.75, box=(95, 98, 52, 82)"]
    end

    Input --> Group["Group: A overlaps B and C\nGroup = {A, B, C}"]

    Group --> Merge["Merge group:\nBBox = union(A, B, C)\n= (95, 98, 63, 87)\nConf = avg(0.90, 0.82, 0.75) = 0.823"]

    Merge --> Output["Output: 1 merged detection\nperson conf=0.823\nbox=(95, 98, 63, 87)"]
```

**Characteristics:**
- Bounding box grows to encompass all grouped detections (union)
- Confidence is averaged across the group
- Better spatial coverage than NMS (captures the full extent of the object)
- Compares against the **original anchor box** when building groups

## Algorithm 3: GREEDYNMM (Default)

A greedy variant of NMM that matches the original SAHI behavior. Like NMM, it merges overlapping boxes, but it does so **incrementally** — the anchor box grows as each merge happens, potentially capturing additional boxes.

### How It Works

```
1. Sort all detections by confidence (descending)
2. Take the highest-confidence detection as current box
3. For each remaining unused detection (in confidence order):
   - If overlap with CURRENT box > threshold AND same class:
     - Merge into current box (union)
     - Add confidence to running sum
     - Mark as used
4. Set confidence = sum / merge_count
5. Add current box to results
6. Repeat from step 2 with remaining unused detections
```

### Key Difference from NMM

The critical distinction: GREEDYNMM compares against the **growing merged box**, while NMM compares against the **original anchor**.

```mermaid
flowchart TD
    subgraph NMM_Compare["NMM: Compare against original anchor"]
        A1["Anchor (fixed)"] -->|"compare"| B1["Box B"]
        A1 -->|"compare"| C1["Box C"]
        A1 -->|"compare"| D1["Box D\n(far from anchor)"]
        D1 -.->|"no overlap\nwith anchor"| X1["❌ NOT merged"]
    end

    subgraph GREEDY_Compare["GREEDYNMM: Compare against growing box"]
        A2["Anchor"] -->|"merge B"| AB2["Anchor+B\n(grown)"]
        AB2 -->|"merge C"| ABC2["Anchor+B+C\n(grown more)"]
        ABC2 -->|"compare"| D2["Box D\n(overlaps grown box)"]
        D2 -->|"now overlaps!"| ABCD2["✅ Merged into group"]
    end
```

### Step-by-Step Example

```mermaid
flowchart TD
    subgraph Input["Input: 4 detections in a chain"]
        D1["A: conf=0.90\nbox=(100, 100, 50, 50)"]
        D2["B: conf=0.80\nbox=(130, 100, 50, 50)\noverlaps A"]
        D3["C: conf=0.70\nbox=(160, 100, 50, 50)\noverlaps B but NOT A"]
        D4["D: conf=0.60\nbox=(300, 300, 50, 50)\nisolated"]
    end

    Input --> Step1["Start: current = A (0.90)"]
    Step1 --> Step2["B overlaps current → merge\ncurrent = (100,100,80,50)\nsum = 1.70, count = 2"]
    Step2 --> Step3["C overlaps current (grown) → merge\ncurrent = (100,100,110,50)\nsum = 2.40, count = 3"]
    Step3 --> Step4["D does NOT overlap → skip"]
    Step4 --> Result1["Result 1: box=(100,100,110,50)\nconf = 2.40/3 = 0.80"]

    Step4 --> Step5["Next: current = D (0.60)\nno remaining overlaps"]
    Step5 --> Result2["Result 2: box=(300,300,50,50)\nconf = 0.60"]

    Result1 --> Final["Output: 2 detections"]
    Result2 --> Final
```

Notice how **C was captured** even though it didn't overlap the original anchor A — it overlapped the grown box after merging B. NMM would have missed this chain.

## Comparison

| | NMS | NMM | GREEDYNMM (default) |
|---|---|---|---|
| **Action** | Suppress (remove) | Merge (union) | Greedy merge (union) |
| **Box output** | Original box | Union of group | Growing union |
| **Confidence** | Unchanged | Averaged | Averaged |
| **Comparison** | Against keeper | Against original anchor | Against growing box |
| **Chain detection** | No | No | Yes |
| **Best for** | Precise single boxes | Full spatial coverage | General use (SAHI default) |

## Class-Aware Filtering

By default, postprocessing is **class-aware**: only detections of the **same class** are compared for overlap. A "person" detection will never suppress or merge with a "car" detection, even if their boxes overlap significantly.

```rust
// Disable class-aware filtering (compare across all classes)
Sahi::builder()
    .class_aware(false)
    .build();
```

## Configuration

```rust
use sahi::{Sahi, PostprocessType, MatchMetric};

let sahi = Sahi::builder()
    .postprocess_type(PostprocessType::GREEDYNMM)  // NMS, NMM, or GREEDYNMM
    .match_metric(MatchMetric::IOU)                 // IOU or IOS
    .match_threshold(0.5)                           // overlap threshold (0.0-1.0)
    .confidence_threshold(0.25)                     // min confidence to keep
    .class_aware(true)                              // only match within same class
    .build();
```

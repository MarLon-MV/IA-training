# Hand Gesture Classifier on Arduino Nano 33 BLE Sense

An edge AI project that classifies the hand gestures `open_hand`, `peace_sign`, and `thumbs_up` from custom-captured photos, running on an Arduino Nano 33 BLE Sense with an OV7675 camera.

**Goal:** Deploy a compact CNN directly onto the microcontroller while preserving accuracy as much as possible. To fit within the Arduino's strict memory and compute limits, the model is compressed using **knowledge distillation**, **node pruning** (50% fewer filters), and **int8 quantization**.

## Project Structure

| File / Folder | Purpose |
| --- | --- |
| `code.py` | Training, knowledge distillation, and node-pruning script — **executed in Edge Impulse (Expert Mode)** |
| `data/` | Dataset of **900 samples** across the three hand gestures (80/20 train/validation split) |
| `test_images/` | **15 external test photos** (5 per gesture) used for offline evaluation |
| `arduino/` | Arduino Nano 33 BLE Sense sketch (`arduino.ino`) and int8 CNN inference headers (`edge_cnn.h`, `model_data.h`, `camera_capture.h`) |

## Running Training in Edge Impulse (Expert Mode)

All training code in `code.py` relies on Edge Impulse's built-in dataset variables and callbacks and was executed directly in **Edge Impulse Studio**:

1. Open your project in **Edge Impulse Studio** and navigate to **Impulse design → Classifier** (the Neural Network training block).
2. Click the three-dots menu (`⋮`) in the top-right corner of the training view and select **Switch to Keras (expert) mode**.
3. Replace the editor contents with `code.py` and click **Start training**.

## Dataset & Hyperparameters

The models were trained and evaluated on **900 samples** (located in `data/`) using an **80/20 train/validation split** (20% validation set) on **GPU**:

- **Epochs:** `70`
- **Learning rate:** `0.0003` (Adam optimizer)
- **Batch size:** `64`
- **Knowledge Distillation:** Teacher model (32 → 64 Conv2D filters with BatchNormalization and EarlyStopping, patience `10`) distilling into a 50% node-pruned student model (8 → 16 Conv2D filters) with **temperature `T = 2`** and **loss weight `α = 0.5`**

## Optimization Results (Edge Impulse Benchmarks)

Comparison of all compression steps evaluated on the 900-sample dataset (Edge Impulse hardware estimates for the Arduino Nano 33 BLE Sense):

| Model | Precision | Accuracy | Peak RAM | Flash | Latency | Fits? |
| --- | --- | --- | --- | --- | --- | --- |
| Base model | float32 | 97.2% | 721.6 KB | 257.4 KB | 10.8 s | ✗ |
| KD (distilled student) | float32 | 97.2% | 721.7 KB | 257.4 KB | 8.8 s | ✗ |
| KD + edge pruning (50%) | float32 | 92.4% | 721.7 KB | 257.4 KB | 16.2 s | ✗ |
| KD + node pruning (50%) | float32 | 97.2% | 397.7 KB | 134.9 KB | 9.0 s | ✗ |
| **KD + node pruning + int8** | **int8** | **97.2%** | **101.4 KB** | **57.3 KB** | **0.52 s** | **✓** |
| **Final vs. base** | — | **0.0%** | **−86%** | **−78%** | **~21× faster** | — |

## On-Device Results (Arduino Nano 33 BLE Sense)

### Live Camera Mode (`USE_CAMERA 1`)

> **Prerequisite:** Install the **`Arduino_OV767X`** library via the Arduino IDE Library Manager before compiling with `USE_CAMERA 1` for the OV7675 camera.

| Metric | Result | Limit / Notes |
| --- | --- | --- |
| **Program Storage (Flash)** | 126,888 bytes (12%) | Maximum: 983,040 bytes |
| **Dynamic Memory (RAM / Global Variables)** | 186,568 bytes (71%) | Maximum: 262,144 bytes (75,576 bytes left for local variables) |
| **Inference Latency** | ~2,175 ms | Measured range: `2,174–2,176 ms` on-device |

### Offline Test Mode — 15 External Test Images (`USE_CAMERA 0`)

When live classification is disabled (`#define USE_CAMERA 0` in `arduino/arduino.ino`), the Arduino loops in **random order** over **15 completely unseen external test images (5 per gesture)** from `test_images/` (embedded in flash via `arduino/test_dataset.h`). Because all 15 images are stored on the device, the flash footprint is much higher than in live camera mode.

| Metric | Result | Limit / Notes |
| --- | --- | --- |
| **Program Storage (Flash)** | 560,336 bytes (57%) | Maximum: 983,040 bytes |
| **Dynamic Memory (RAM / Global Variables)** | 145,944 bytes (55%) | Maximum: 262,144 bytes (116,200 bytes left for local variables) |
| **Inference Latency** | ~2,393 ms | Measured range: `2,392–2,394 ms` per image |
| **Test Accuracy (`test_images/`)** | **10/15 (66.7%)** | `open_hand`: 5/5, `peace_sign`: 4/5, `thumbs_up`: 1/5 (out-of-distribution external photos; `thumbs_up` is sensitive to unseen angles/backgrounds without data augmentation) |

## Group Members & Other Branches

The experiments and results from the other group members are available in separate Git branches:

- **Robbe:** [robbe branch](https://github.com/MarLon-MV/IA-training/tree/robbe)
- **Brandon:** [Brandon branch](https://github.com/MarLon-MV/IA-training/tree/Brandon)
- **Main:** [main branch](https://github.com/MarLon-MV/IA-training/tree/main)

# Hand Gesture Classifier on Arduino Nano 33 BLE Sense

An edge AI project that classifies the hand gestures `open_hand`, `peace_sign`, and `thumbs_up` from custom-captured photos, running on an Arduino Nano 33 BLE Sense with an OV7675 camera.

**Goal:** Deploy a compact CNN directly onto the microcontroller while preserving accuracy as much as possible. To fit within the Arduino's strict memory and compute limits, the model is compressed using **knowledge distillation**, **node pruning** (50% fewer filters), and **int8 quantization**.

## Project Structure

| File / Folder | Purpose |
| --- | --- |
| `code.py` | Training, knowledge distillation, and node-pruning script — **executed in Edge Impulse (Expert Mode)** |
| `arduino/` | Arduino Nano 33 BLE Sense sketch (`arduino.ino`) and int8 CNN inference headers (`edge_cnn.h`, `model_data.h`, `camera_capture.h`, `test_dataset.h`) |

## Running Training in Edge Impulse (Expert Mode)

All training code in `code.py` relies on Edge Impulse's built-in dataset variables and callbacks and was executed directly in **Edge Impulse Studio**:

1. Open your project in **Edge Impulse Studio** and navigate to **Impulse design → Classifier** (the Neural Network training block).
2. Click the three-dots menu (`⋮`) in the top-right corner of the training view and select **Switch to Keras (expert) mode**.
3. Replace the editor contents with `code.py` and click **Start training**.

## On-Device Results (Arduino Nano 33 BLE Sense)

| Metric | Result | Limit / Notes |
| --- | --- | --- |
| **Program Storage (Flash)** | 143,704 bytes (14%) | Maximum: 983,040 bytes |
| **Dynamic Memory (RAM / Global Variables)** | 145,936 bytes (55%) | Maximum: 262,144 bytes (116,208 bytes left for local variables) |
| **Inference Latency** | `TBD ms` | *Update with measured on-device latency* |

## Group Members & Other Branches

The experiments and results from the other group members are available in separate Git branches:

- **Group Member 1:** [Branch link](LINK_TO_BRANCH_1)
- **Group Member 2:** [Branch link](LINK_TO_BRANCH_2)
- **Group Member 3:** [Branch link](LINK_TO_BRANCH_3)

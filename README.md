# Hand gesture recognition on the Arduino Nano 33 BLE Sense

This project trains an image classifier that recognises three hand gestures and fits it on the
Arduino Nano 33 BLE Sense from the Arduino Tiny ML kit (256 KB RAM, 1 MB flash):

| Class        | Images |
|--------------|--------|
| `open_hand`  | 100    |
| `peace_sign` | 100    |
| `thumbs_up`  | 100    |

The base model is too big to run on the board. Four optimisation steps are applied one after another:
knowledge distillation, edge pruning, node pruning and int8 quantization. Each step is measured for accuracy,
memory and speed.

## Files

| File | What it does |
|------|--------------|
| [capture_photos.py](capture_photos.py) | Takes photos with the board's OV7675 camera and saves them to `data/<label>/`. |
| [knowledge-distillation.py](knowledge-distillation.py) | Trains a large teacher CNN, then distils it into the small student model. |
| [kd-edge-pruning.py](kd-edge-pruning.py) | Distillation, then **unstructured** pruning: 50% of the individual weights are set to zero. |
| [kd-node-pruning.py](kd-node-pruning.py) | Distillation, then **structured** pruning: 50% of the conv filters are removed. |
| [data/](data/) | The collected 160×120 RGB photos, one folder per class. |
| [results.docx](results.docx) | The full report with screenshots, explanation and conclusion. |

### 1. Collecting data: `capture_photos.py`

The board runs the standard Edge Impulse firmware, so no Arduino code is needed. The script sends
`AT+SNAPSHOT` over serial, decodes the base64 image and shows a live preview, which refreshes about
every 3 seconds.

```bash
pip install pyserial opencv-python numpy
python capture_photos.py thumbs_up      # label as argument
```

Keys: `SPACE` saves the frame, `D` deletes the last photo and `Q`/`ESC` quits. Numbering continues where it
stopped, so existing photos are never overwritten. Close the Edge Impulse daemon or Serial Monitor first,
because only one program can use the port.

### 2. Training scripts (Edge Impulse expert mode)

The three training scripts are written for the **Keras expert mode** of an Edge Impulse learning block. They do
not run on their own: Edge Impulse provides `train_dataset`, `validation_dataset`, `classes`, `callbacks`,
`args` and `BatchLoggerCallback`, and then saves and quantizes the variable `model`. To use one, paste it into
the expert editor. All three share the same first stage:

- **Teacher:** a larger CNN (32-64-128 filters, BatchNorm, dropout, flip/rotate/zoom augmentation), trained for 60 epochs.
- **Student:** the same architecture as the base model: Conv(16) → Pool → Conv(32) → Pool → Flatten → Dropout → Dense.
- **Distillation:** the `Distiller` class trains the student on `α · hard-label loss + (1 − α) · KL(teacher ‖ student) · T²`
  with temperature `T = 4` and `α = 0.3`, for 50 epochs.
- **KeepBest** callback: restores the weights of the epoch with the best validation accuracy.

The scripts differ only in what happens after distillation:

- **`kd-edge-pruning.py`:** the `MagnitudePruning` callback zeroes the smallest-magnitude weights in every
  Conv/Dense layer. It ramps the share of zeros up to 50% during 15 fine-tuning epochs and re-applies the
  mask after every batch.
- **`kd-node-pruning.py`:** ranks the filters of each conv layer by L1 norm and keeps the strongest half
  (16 → 8 and 32 → 16). It copies the remaining weights into a new, smaller network, including the matching
  rows of the Dense layer, and fine-tunes it with the teacher for 30 epochs.

Quantization to int8 is done by Edge Impulse itself when the model is deployed, so it needs no separate script.

Training settings: 50 training cycles, learning rate 0.0005, batch size 32, 20% validation set (145 images), trained on GPU.

## Results

Peak RAM, flash and latency are Edge Impulse's estimates for the Nano 33 BLE Sense.

| Model                              | Precision | Accuracy | Peak RAM | Flash  | Latency     | Fits on Nano? |
|------------------------------------|-----------|----------|----------|--------|-------------|---------------|
| Base model                         | float32   | 96.6%    | 722 KB   | 257 KB | 15.0 s      | ✗ |
| KD (distilled student)             | float32   | 95.2%    | 722 KB   | 257 KB | 14.8 s      | ✗ |
| KD + edge pruning (50% weights)    | float32   | 95.9%    | 722 KB   | 257 KB | 14.8 s      | ✗ |
| KD + node pruning (50% filters)    | float32   | 92.4%    | 398 KB   | 135 KB | 8.7 s       | ✗ |
| **KD + node pruning + int8**       | **int8**  | **93.8%**| **101 KB**| **57 KB** | **0.49 s** | **✓** |
| *Final vs base*                    |           | −2.8 pp  | −86%     | −78%   | ~31× faster |   |

**What each step contributed:**

- **Knowledge distillation:** the teacher reached 99.3%, but the student did not improve (95.2% vs 96.6%, about two
  validation images). The base model was already accurate on three gestures, so the teacher had little to add.
  Resources stay the same because the architecture is the same.
- **Edge pruning:** half of the weights could be removed without losing accuracy. It saves nothing on the device,
  though, because TensorFlow Lite still stores and multiplies the zeros.
- **Node pruning:** accuracy dropped to 62.1% right after removing the filters. It recovered to 92.4% after
  fine-tuning with the teacher. The network is now really smaller: RAM −45%, flash −48% and latency −41%.
- **Quantization (int8):** the biggest gain. RAM fell from 398 KB to 101 KB, flash from 135 KB to 57 KB, and
  inference became about 18× faster. It is the only version that fits in the Nano's 256 KB RAM.

**Conclusion:** combining these techniques turns a model that cannot run on the microcontroller into one that
classifies gestures in real time (~0.5 s per image), at a cost of about 3 percentage points of accuracy.
Quantization and node pruning give the actual savings. Distillation and edge pruning mainly help keep the accuracy up.
See [results.docx](results.docx) for the full discussion and screenshots.

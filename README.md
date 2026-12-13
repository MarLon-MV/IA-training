# Image classifier on Arduino Nano 33 BLE Sense

Classifies the hand gestures `open_hand`, `peace_sign` and `thumbs_up` from our own
photos, to run with an OV7675 camera.

**Goal:** that the model works on the board losing little accuracy. There is no assignment statement;
we use knowledge distillation, pruning and quantization. Minimum accuracy and maximum time are not
defined yet.

## The two parts

| Folder | Purpose | Guide |
|---|---|---|
| `optimization/` | Notebooks to train, shrink and compare models | [optimization/README.md](optimization/README.md) |
| `board/` | PlatformIO project to test on the Arduino | [board/README.md](board/README.md) |

## Current state

The final model is `optimization/models/final_int8.tflite`. The board programs still use the old
Edge Impulse library (object classes, not gestures): taking the new model to the board is pending.

## How a model goes from one folder to the other (not tested yet)

```
optimization/models/final_int8.tflite
   -> import it into a NEW Edge Impulse project (the original is not touched)
   -> download the "Arduino library"
   -> unzip it into board/lib/
   -> compile and upload to the Arduino
```

Copying the `.tflite` is not enough: the program uses the Edge Impulse library.
If the library name or the image size changes, `main.cpp` must be reviewed.

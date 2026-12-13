# Image classifier on Arduino Nano 33 BLE Sense

Classifies the hand gestures `open_hand`, `peace_sign` and `thumbs_up` from our own
photos, to run with an OV7675 camera.

**Goal:** that the model works on the board losing little accuracy. There is no assignment statement;
we use knowledge distillation, pruning and quantization. Minimum accuracy and maximum time are not
defined yet.

## The two parts

| Folder | Purpose | Guide |
| --- | --- | --- |
| `optimization/` | Notebooks to train, shrink and compare models | [optimization/README.md](optimization/README.md) |
| `board/` | PlatformIO project to test on the Arduino | [board/README.md](board/README.md) |

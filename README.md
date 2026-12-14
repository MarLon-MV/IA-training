# Hand gesture recognition on the Arduino Nano 33 BLE Sense

This repository is a group project for the AI Edge Computing course. The goal is to train an image
classifier that recognises three hand gestures (`open_hand`, `peace_sign` and `thumbs_up`) from photos
taken with the OV7675 camera, and to make it small and fast enough to run on the Arduino Nano 33 BLE Sense
(256 KB RAM, 1 MB flash) while losing as little accuracy as possible.

To shrink the model we use techniques such as knowledge distillation, pruning and int8 quantization,
and measure each step for accuracy, memory and speed.

## Branches

Each team member worked on their own branch, with their own code, data and results. The `main` branch
holds only this overview. Open a branch to see that person's work and its README:

| Branch | Author | Link |
| --- | --- | --- |
| `robbe` | Robbe | [Open branch](https://github.com/MarLon-MV/IA-training/tree/robbe) |
| `Brandon` | Brandon | [Open branch](https://github.com/MarLon-MV/IA-training/tree/Brandon) |
| `Senne` | Senne | [Open branch](https://github.com/MarLon-MV/IA-training/tree/Senne) |

To work with a branch locally:

```bash
git clone https://github.com/MarLon-MV/IA-training.git
cd IA-training
git checkout robbe      # or Brandon, Senne
```

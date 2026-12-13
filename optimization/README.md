# Optimization: notebooks

Here a gesture classifier is trained with our photos and shrunk so that it fits on the Arduino.
The tests on the Arduino are done in `../board/`.

## Opening the notebooks

In a terminal, from `optimization/`:

```bash
uv sync              # installs the versions stored in uv.lock
uv run jupyter lab   # opens Jupyter in the browser
```

In VS Code, choose the Python in `optimization/.venv` as the *kernel*.
Run the cells from top to bottom.

## Notebooks

| Notebook | Purpose |
| --- | --- |
| `00_data` | Load the photos, split them and save them in `data/data.npz` |
| `01_model_optimization` | Baseline model, distillation, edge pruning, node pruning, int8 quantization and comparison |

They are run in that order.

## Data

One folder per class inside `data/`. Now: `no_gesture`, `open_hand`,
`peace_sign` and `thumbs_up`, in 160×120 photos:
300 of each gesture. The prefixes `s2_` and `s3_` mark photos copied from two
other folders, which repeated names. The `s3_` ones are nearly identical to each other.

## Before a commit

This repository includes the photos, and `00_data` shows some of them in its outputs.
Check new photos before committing them: the repository is public.

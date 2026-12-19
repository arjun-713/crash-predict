# Dashcam collision anticipation

Predict whether a road-facing dashcam clip is approaching a collision or near miss using frames available before the event. The project evaluates models on recorded footage and produces a timestamped risk-score timeline for offline review.

The benchmark compares three CPU baselines with three neural models that share a frozen ResNet-18 encoder. See the [project plan](PLAN.md) and [dataset and evaluation protocol](docs/data-and-evaluation.md).

## Setup

Install [uv](https://docs.astral.sh/uv/) and sync the environment.

```sh
uv sync --locked
uv run dashcam --help
uv run pytest
```

Get the [official Nexar competition data](https://www.kaggle.com/competitions/nexar-collision-prediction/data) after accepting its terms. Extract it under `data/nexar/` so the training CSV is at `data/nexar/train.csv` and the training videos are at `data/nexar/train/<id>.mp4`. The loader preserves leading zeroes in IDs. The dataset and generated artifacts are ignored by Git.

## Run the baseline

```sh
uv run dashcam prepare --data data/nexar --output runs/folds.json
uv run dashcam extract --data data/nexar --output runs/features.npz
uv run dashcam benchmark --features runs/features.npz --splits runs/folds.json --output runs/baseline --holdout 4
```

Add `--fold 0` to develop against one fold. Keep `--holdout 4` on development commands to reserve the last fold from both training and evaluation. Feature extraction runs once for all folds. The benchmark writes `metrics.json`, `predictions.csv`, and one model per fold and feature mode. Local AP at 0.5, 1.0, and 1.5 seconds measures anticipation at each lead time, and mean AP summarizes the three.

## Compare against neural models

```sh
uv sync --locked --extra neural
uv run --locked --extra neural dashcam encode --data data/nexar --output runs/embeddings.npz --device mps
uv run --locked --extra neural dashcam benchmark-neural --features runs/embeddings.npz --splits runs/folds.json --output runs/neural --holdout 4 --device mps
uv run dashcam compare --predictions runs/baseline/predictions.csv runs/neural/predictions.csv --output runs/comparison.json
```

The first encode downloads the pretrained ResNet-18 weights. The encoder is frozen, so one embedding cache can serve all folds and heads. The neural benchmark fits a last-frame linear head, a mean-pooled linear head, and a forward-only GRU. `--device auto` selects MPS or CUDA if available and otherwise uses CPU. Use explicit `--device mps` on the M5 to catch unavailable GPU access immediately. In the comparison, run both benchmarks with the same `--fold` and `--holdout` selections.

After freezing the model recipe on development folds, run its benchmark with `--fold 4 --mode <selected-mode>` and omit `--holdout` to train on folds 0–3 and score fold 4. Use a fresh output directory for that final run.

## Replay a CPU baseline

Score an offline video with a locally produced model. For a labeled dataset clip, choose the model whose validation fold contains that clip.

```sh
uv run dashcam replay --video path/to/dashcam.mp4 \
  --model runs/baseline/fold0-rgb_flow.joblib --output runs/replay.json
```

The JSON contains scores at 250 ms intervals after a full context window is available. These are baseline model scores from a balanced research dataset. Use recorded footage for the demo and evaluate calibration and false alerts before interpreting the scores as probabilities.

# Dashcam collision anticipation

Predict whether a road-facing dashcam clip is approaching a collision or near miss using frames available before the event. The project evaluates models on recorded footage and produces a timestamped risk-score timeline for offline review.

The first runnable model is a CPU baseline. It compares logistic regression on pooled RGB, dense optical flow, and both together, with the same video splits and time cutoffs. The next model will add a learned temporal encoder. See the [project plan](PLAN.md) and [dataset and evaluation protocol](docs/data-and-evaluation.md).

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
uv run dashcam benchmark --features runs/features.npz --splits runs/folds.json --output runs/baseline
```

Add `--fold 0` to the benchmark command to fit only the first fold. Feature extraction runs once for all folds. The benchmark writes `metrics.json`, `predictions.csv`, and one model per fold and feature mode. Local AP at 0.5, 1.0, and 1.5 seconds measures anticipation at each lead time, and mean AP summarizes the three.

Score an offline video with a locally produced model. For a labeled dataset clip, choose the model whose validation fold contains that clip.

```sh
uv run dashcam replay --video path/to/dashcam.mp4 \
  --model runs/baseline/fold0-rgb_flow.joblib --output runs/replay.json
```

The JSON contains scores at 250 ms intervals after a full context window is available. These are baseline model scores from a balanced research dataset. Use recorded footage for the demo and evaluate calibration and false alerts before interpreting the scores as probabilities.

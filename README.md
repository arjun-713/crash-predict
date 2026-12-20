# Dashcam collision anticipation

Predict whether a road-facing dashcam clip is approaching a collision or near miss using frames available before the event. The project evaluates models on recorded footage and produces a timestamped risk-score timeline for offline review.

The benchmark compares three CPU baselines, three ResNet-18 heads and six DINOv2 variants. The current development model is a DINOv2 ensemble. The [decision log](decision_reasons.md) explains the experiments and their limitations. See the [project plan](PLAN.md) and [dataset and evaluation protocol](docs/data-and-evaluation.md).

## Setup

Install [uv](https://docs.astral.sh/uv/) and sync the environment.

```sh
uv sync --locked
uv run dashcam --help
uv run pytest
```

Get the [official Nexar competition data](https://www.kaggle.com/competitions/nexar-collision-prediction/data) after accepting its terms. Extract it under `data/nexar/` so the training CSV is at `data/nexar/train.csv` and the training videos are at `data/nexar/train/<id>.mp4`. The loader preserves leading zeroes in IDs. The dataset and generated artifacts are ignored by Git.

## Watch training live

Start the dashboard in one terminal and open [localhost:8765](http://127.0.0.1:8765) in a browser.

```sh
uv run --locked dashcam dashboard
```

Run the commands below in a second terminal with `--events runs/training.jsonl`. The dashboard reads new events about once a second. It follows the latest active run. Choose a stage or a run to inspect its history. **Replay training** plays recorded measurements and sample clips without starting another fit. **Back to live** returns to the current feed.

- **Learning curves** shows training and validation loss per epoch, sampled batch loss, AP by lead time, and encoding speed. Select a model and fold, then hover or use the left and right arrows for values. A timestamp identifies charts from another recorded run. Neural development runs log validation results after every epoch. The final test command skips those intermediate evaluations.
- **Clip review** loops local footage leading up to the selected cutoff. During supported training runs this pane follows a sampled source. Use **Review validation clips** to browse predictions instead. The preview includes up to 3.5 seconds of context. The score belongs to the cutoff, not every frame in the preview.
- **Validation explorer** needs a completed development comparison exported with `--operating-points --dashboard-data runs/review.json`. Select a model and lead time. Drag the cutoff to recompute counts, accuracy, precision, recall, F1 and false-positive rate. Click any outcome to inspect those clips. The default is the model's pooled 80% early-recall cutoff. The slider affects only the browser. AP is the mean of per-fold APs and is independent of the slider.
- **Model comparison** ranks the exported development models when the feed is idle. During training or when a run is pinned it shows the selected run's results. The activity log includes optional batch details.

The server listens on loopback and serves videos only for IDs in the development review export. Use `--data` to change the Nexar folder, `--review` to choose a review export and `--events` to choose a telemetry log. By default the server looks for `review.json` beside the log. The review export contains source IDs, scores and labels. Keep it local with the recordings.

## Run the baseline

```sh
uv run dashcam prepare --data data/nexar --output runs/folds.json --events runs/training.jsonl
uv run dashcam extract --data data/nexar --output runs/features.npz --events runs/training.jsonl
uv run dashcam benchmark --features runs/features.npz --splits runs/folds.json --output runs/baseline --holdout 4 --events runs/training.jsonl
```

Add `--fold 0` to develop against one fold. Keep `--holdout 4` on development commands to reserve the last fold from both training and evaluation. Feature extraction runs once for all folds. The benchmark writes `metrics.json`, `predictions.csv`, and one model per fold and feature mode. Local AP at 0.5, 1.0, and 1.5 seconds measures anticipation at each lead time, and mean AP summarizes the three.

## Compare against neural models

```sh
uv sync --locked --extra neural
uv run --locked --extra neural dashcam encode --data data/nexar --output runs/embeddings.npz --device mps --events runs/training.jsonl
uv run --locked --extra neural dashcam benchmark-neural --features runs/embeddings.npz --splits runs/folds.json --output runs/neural --holdout 4 --device mps --events runs/training.jsonl
uv run dashcam compare --predictions runs/baseline/predictions.csv runs/neural/predictions.csv --output runs/comparison.json --events runs/training.jsonl
```

The first encode downloads the pretrained ResNet-18 weights. The encoder is frozen, so one embedding cache can serve all folds and heads. The neural benchmark fits a last-frame linear head, a mean-pooled linear head, and a forward-only GRU. `--device auto` selects MPS or CUDA if available and otherwise uses CPU. Use explicit `--device mps` on the M5 to catch unavailable GPU access immediately. In the comparison, run both benchmarks with the same `--fold` and `--holdout` selections.

The original ResNet experiment used `--fold 4 --mode resnet_mean` without `--holdout` for its one-time test. That result is recorded in the [decision log](decision_reasons.md).

## Reproduce the DINOv2 experiment

Use the split manifest and the CPU and ResNet predictions from the steps above. Only the comparison needs those older predictions. The encoder downloads and verifies the ViT-S/14 checkpoint on first use. It processes folds 0–3 on MPS. The classifiers use the cached features on CPU.

```sh
uv run --locked --extra neural dashcam encode-dino --data data/nexar --splits runs/folds.json --holdout 4 --output runs/dino.npz --device mps --events runs/training.jsonl
uv run --locked --extra neural dashcam benchmark-dino --features runs/dino.npz --splits runs/folds.json --holdout 4 --refit dino_ensemble --output runs/dino-dev --events runs/training.jsonl
uv run --locked --extra neural dashcam compare --predictions runs/baseline/predictions.csv runs/neural/predictions.csv runs/dino-dev/predictions.csv --operating-points --output runs/comparison-v2.json --dashboard-data runs/review.json --events runs/training.jsonl
```

The comparison includes a fixed 0.5 cutoff and a diagnostic cutoff chosen on pooled development scores at 80% early recall. For thresholds fitted separately inside each training split, read `runs/dino-dev/inner-calibration.json`. Fold 4 was used for the first ResNet test. Keep it excluded and use fresh labeled footage for an independent evaluation of the new model.

Replay a new recording using the model fitted on all development videos. For an out-of-fold example, replace the model with the matching `fold<N>-dino_ensemble.joblib`. The replay returns a score every 250 ms after 1.5 seconds of history, along with the research threshold.

```sh
uv run --locked --extra neural dashcam replay --video path/to/dashcam.mp4 \
  --model runs/dino-dev/development-dino_ensemble.joblib --device mps --output runs/dino-replay.json
```

## Compare negative sampling strategies

Use the same development folds. The first command caches four extra windows per normal video. The second compares fixed sampling with mining the two highest-scoring windows from each training source. The last command refreshes the explorer with all 12 variants.

```sh
uv run --locked --extra neural dashcam encode-dino --negatives --data data/nexar --splits runs/folds.json --holdout 4 --output runs/negative-windows.npz --device mps --events runs/training.jsonl
uv run --locked --extra neural dashcam benchmark-dino --features runs/dino.npz --extra-negatives runs/negative-windows.npz --splits runs/folds.json --holdout 4 --output runs/mining-dev --events runs/training.jsonl
uv run --locked --extra neural dashcam compare --predictions runs/baseline/predictions.csv runs/neural/predictions.csv runs/dino-dev/predictions.csv runs/mining-dev/predictions.csv --operating-points --output runs/comparison-v3.json --dashboard-data runs/review.json --events runs/training.jsonl
```

## Replay a CPU baseline

Score an offline video with a locally produced model. For a labeled dataset clip, choose the model whose validation fold contains that clip.

```sh
uv run dashcam replay --video path/to/dashcam.mp4 \
  --model runs/baseline/fold0-rgb_flow.joblib --output runs/replay.json
```

The JSON contains scores at 250 ms intervals after a full context window is available. These are baseline model scores from a balanced research dataset. Use recorded footage for the demo and evaluate calibration and false alerts before interpreting the scores as probabilities.

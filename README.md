# Dashcam collision anticipation

Given the last few seconds of a road-facing video, can a model anticipate a collision or near miss? This project trains and compares models on Nexar footage, then replays complete recordings to reveal missed events and false warnings.

**Offline research only.** The original benchmark’s best clip ranker was V-JEPA 2 + DINOv2, with **0.8217 mean average precision** on 1,200 development videos. Its cutoff, estimated inside training folds, caught 475 of 600 events at 1.5 seconds and flagged 217 of 600 normal midpoints. A separate 160-recording DINOv2 replay exposed frequent errors. Model scores are uncalibrated. Do not use this application to guide driving.

[Accuracy tuning](decision.md) · [Original 56 configurations](docs/results.md) · [Decision log](decision_reasons.md) · [Evaluation protocol](docs/data-and-evaluation.md) · [Project status](PLAN.md)

## Open an existing run

From the repository root with [uv](https://docs.astral.sh/uv/) installed, run the following commands. The second starts a loopback server. The default device setting uses MPS on supported Macs, CUDA where available, and otherwise CPU.

```sh
uv sync --locked --extra neural --extra video
.venv/bin/dashcam dashboard
```

- [Video review](http://127.0.0.1:8765/replay) opens out-of-fold DINOv2 examples. Select a caught event, miss, false alarm or clear drive. Click the curve to seek or use the arrow keys. Switch **Alert rule** without losing the playhead. **Export JSON** saves scores and warning times.
- For a new recording, choose **V-JEPA 2 + DINOv2** under **Upload model** for the leading clip ranker or **DINOv2** for faster inference. Click **Open video**. Use a browser-playable MP4, ideally H.264, up to 512 MiB, ten minutes and 4K. DINOv2 requires more than 1.5 seconds and fusion more than two seconds. Each returns four scores per second. The server accepts one job at a time and removes the temporary video after analysis. Uploaded footage has no ground truth.
- [Training dashboard](http://127.0.0.1:8765/) displays recorded and live training metrics, threshold controls, validation clips and vehicle attention. The [network view](http://127.0.0.1:8765/#network) shows hidden-unit growth and pruning.

## Build the artifacts from a fresh checkout

Get the [official Nexar competition data](https://www.kaggle.com/competitions/nexar-collision-prediction/data) after accepting its terms. Extract it under `data/nexar/` so the training CSV is at `data/nexar/train.csv` and the training videos are at `data/nexar/train/<id>.mp4`. The loader preserves leading zeroes in IDs. The dataset and generated artifacts are ignored by Git.

The original data and trained weights stay local. The first build downloads pretrained checkpoints. Use the [reproduction script](scripts/reproduce.sh) for a fresh build. It installs the locked dependencies, writes under `runs/` and refuses to overwrite an existing split. Run **one** of the following commands.

| Command | Output |
|---|---|
| `scripts/reproduce.sh full mps` | Full 56-row development comparison, both upload models, DINOv2 replay study, eight-video fusion check, dashboard data and audit |
| `scripts/reproduce.sh demo mps` | DINOv2 only, including the replay study and its four main clip classifiers |
| `scripts/reproduce.sh refresh` | Rebuild the full dashboard comparison and audit from completed predictions without retraining |

Omit `mps` for automatic device selection. Large encoders run on the selected accelerator. Scikit-learn classifiers and decoding use CPU. The main comparison includes seed 42 for growth and pruning. The separate repeat seeds and the historical ResNet test are documented below and excluded from the full script.

The audit writes the aggregate table to `runs/results.md`. The checked-in snapshot is [docs/results.md](docs/results.md). For a local quality check run `.venv/bin/pytest -q` and `.venv/bin/ruff check src tests scripts`. Only load local, trusted checkpoints and joblib files.

## Watch training live

Start the dashboard in one terminal and open [localhost:8765](http://127.0.0.1:8765) in a browser.

```sh
.venv/bin/dashcam dashboard
```

Run the commands below in a second terminal with `--events runs/training.jsonl`. The dashboard reads new events about once a second. It follows the latest active run. Choose a stage or a run to inspect its history. **Replay training** plays recorded measurements and sample clips without starting another fit. **Back to live** returns to the current feed.

- **Learning curves** shows training and validation loss per epoch, sampled batch loss, AP by lead time, and encoding speed. Select a model and fold, then hover or use the left and right arrows for values. A timestamp identifies charts from another recorded run. The original neural benchmark logs validation results after each development epoch. Fixed-schedule video models report training loss each epoch and evaluate after fitting.
- **Clip review** loops local footage leading up to the selected cutoff. During supported training runs this pane follows a sampled source. Use **Review validation clips** to browse predictions instead. The preview includes up to 3.5 seconds of context. The score belongs to the cutoff, not every frame in the preview.
- **Validation explorer** needs a completed development comparison exported with `--operating-points --dashboard-data runs/review.json`. Select a model and lead time. Drag the cutoff to recompute counts, accuracy, precision, recall, F1 and false-positive rate. Click any outcome to inspect those clips. The default is the model's pooled 80% early-recall cutoff. The slider affects only the browser. AP is the mean of per-fold APs and is independent of the slider.
- **Model comparison** ranks the exported development models when the feed is idle. During training or when a run is pinned it shows the selected run's results. The activity log includes optional batch details.

The server listens on loopback and serves dataset videos only for IDs listed in the development review or replay report. Use `--data` to change the Nexar folder, `--review` to choose a review export and `--events` to choose a telemetry log. By default the server looks for `review.json` beside the log. The review export contains source IDs, scores and labels. Keep it local with the recordings.

## Run individual stages

The commands below are alternatives to a full rebuild. Each writes to its named output directory. Intermediate comparisons replace the dashboard’s active review data. On an existing full run, use `scripts/reproduce.sh refresh` to restore the complete comparison.

## Run the baseline

```sh
.venv/bin/dashcam prepare --data data/nexar --output runs/folds.json --events runs/training.jsonl
.venv/bin/dashcam extract --data data/nexar --output runs/features.npz --events runs/training.jsonl
.venv/bin/dashcam benchmark --features runs/features.npz --splits runs/folds.json --output runs/baseline-dev --holdout 4 --events runs/training.jsonl
```

Add `--fold 0` to develop against one fold. Keep `--holdout 4` on development commands to reserve the last fold from both training and evaluation. Feature extraction runs once for all folds. The benchmark writes `metrics.json`, `predictions.csv`, and one model per fold and feature mode. Local AP at 0.5, 1.0, and 1.5 seconds measures anticipation at each lead time, and mean AP summarizes the three.

## Compare against neural models

```sh
.venv/bin/dashcam encode --data data/nexar --output runs/embeddings.npz --device mps --events runs/training.jsonl
.venv/bin/dashcam benchmark-neural --features runs/embeddings.npz --splits runs/folds.json --output runs/neural-dev --holdout 4 --device mps --events runs/training.jsonl
.venv/bin/dashcam compare --predictions runs/baseline-dev/predictions.csv runs/neural-dev/predictions.csv --output runs/comparison.json --events runs/training.jsonl
```

The first encode downloads the pretrained ResNet-18 weights. The encoder is frozen, so one embedding cache can serve all folds and heads. The neural benchmark fits a last-frame linear head, a mean-pooled linear head, and a forward-only GRU. `--device auto` selects MPS or CUDA if available and otherwise uses CPU. Use explicit `--device mps` on the M5 to catch unavailable GPU access immediately. In the comparison, run both benchmarks with the same `--fold` and `--holdout` selections.

The original ResNet experiment used `--fold 4 --mode resnet_mean` without `--holdout` for its one-time test. That result is recorded in the [decision log](decision_reasons.md).

## Reproduce the DINOv2 experiment

Use the split manifest and the CPU and ResNet predictions from the steps above. Only the comparison needs those older predictions. The encoder downloads and verifies the ViT-S/14 checkpoint on first use. It processes folds 0–3 on MPS. The classifiers use the cached features on CPU.

```sh
.venv/bin/dashcam encode-dino --data data/nexar --splits runs/folds.json --holdout 4 --output runs/dino.npz --device mps --events runs/training.jsonl
.venv/bin/dashcam benchmark-dino --features runs/dino.npz --splits runs/folds.json --holdout 4 --refit dino_ensemble --output runs/dino-dev --events runs/training.jsonl
.venv/bin/dashcam compare --predictions runs/baseline-dev/predictions.csv runs/neural-dev/predictions.csv runs/dino-dev/predictions.csv --operating-points --output runs/comparison-v2.json --dashboard-data runs/review.json --events runs/training.jsonl
```

The comparison includes a fixed 0.5 cutoff and a diagnostic cutoff chosen on pooled development scores targeting at least 80% early recall. Ties at the cutoff can raise actual recall. For thresholds fitted separately inside each training split, read `runs/dino-dev/inner-calibration.json`. Fold 4 was used for the first ResNet test. Keep it excluded and use fresh labeled footage for an independent evaluation of the new model.

Replay a new recording using the model fitted on all development videos. For an out-of-fold example, replace the model with the matching `fold<N>-dino_ensemble.joblib`. The replay returns a score every 250 ms after 1.5 seconds of history, along with the research threshold.

```sh
.venv/bin/dashcam replay --video path/to/dashcam.mp4 \
  --model runs/dino-dev/development-dino_ensemble.joblib --device mps --output runs/dino-replay.json
```

## Compare negative sampling strategies

Use the same development folds. The first command caches four extra windows per normal video. The second compares fixed sampling with mining the two highest-scoring windows from each training source. The last command refreshes the explorer with the first 12 variants.

```sh
.venv/bin/dashcam encode-dino --negatives --data data/nexar --splits runs/folds.json --holdout 4 --output runs/negative-windows.npz --device mps --events runs/training.jsonl
.venv/bin/dashcam benchmark-dino --features runs/dino.npz --extra-negatives runs/negative-windows.npz --splits runs/folds.json --holdout 4 --output runs/mining-dev --events runs/training.jsonl
.venv/bin/dashcam compare --predictions runs/baseline-dev/predictions.csv runs/neural-dev/predictions.csv runs/dino-dev/predictions.csv runs/mining-dev/predictions.csv --operating-points --output runs/comparison-v3.json --dashboard-data runs/review.json --events runs/training.jsonl
```

## Compare early stopping, vehicle geometry and attention

Start with the ResNet and DINOv2 caches above. Each sequence model selects an epoch on a source-disjoint subset of its training videos, then restarts and fits the full training fold. Tracking downloads frozen SSDLite weights on first use. It samples seven moments at 4 Hz ending at each prediction cutoff. The motion measures describe movement in the image, without measured depth or speed.

```bash
.venv/bin/dashcam benchmark-sequence --features runs/embeddings.npz --splits runs/folds.json --holdout 4 --device mps --output runs/gru-dev --events runs/training.jsonl
.venv/bin/dashcam track --data data/nexar --splits runs/folds.json --holdout 4 --device mps --output runs/tracks.npz --events runs/training.jsonl
.venv/bin/dashcam benchmark-dino --features runs/dino.npz --tracks runs/tracks.npz --splits runs/folds.json --holdout 4 --output runs/road-dev --events runs/training.jsonl
.venv/bin/dashcam benchmark-sequence --features runs/dino.npz --tracks runs/tracks.npz --splits runs/folds.json --holdout 4 --device mps --batch-size 64 --output runs/attention-dev --events runs/training.jsonl
.venv/bin/dashcam compare --predictions runs/{baseline-dev,neural-dev,dino-dev,mining-dev,gru-dev,road-dev,attention-dev}/predictions.csv --operating-points --dashboard-data runs/review.json --attention runs/attention-dev --output runs/comparison-v4.json --events runs/training.jsonl
```

The comparison command uses Bash or Zsh brace expansion. Use the directories from your previous benchmark commands. The vehicle runs compare boxes against geometry and uniform averaging against learned attention. Each fold saves its sequence checkpoints and validation predictions. The attention run additionally saves the fold's scene model and per-window vehicle and time weights. See [the decision log](decision_reasons.md#12-vehicle-and-temporal-attention) for the selection criteria and limitations.

In **Clip review**, choose **Switch to vehicle attention** to keep the same source and see its vehicle-only prediction. Click one of the seven bars to pause at a sample. The percentages on the bars give the time weights. The boxes show track IDs and vehicle weights within the selected sample. IDs reset at each cutoff. Playback shows the nearest sample at 4 Hz. For **Scene + vehicle attention**, the display covers just the vehicle branch. These weights describe pooling over the entire pre-cutoff window. They are neither risk probabilities nor causal explanations. Omit `--attention` for a smaller export without overlays.

## Watch a neural network grow

Use the existing DINOv2 cache. This run trains small neural heads on the Mac GPU, keeping the video encoder frozen. Keep the dashboard open and select **Network**. The first command emits live measurements. The second refreshes the outer validation explorer after training.

```bash
.venv/bin/dashcam benchmark-growth --features runs/dino.npz --splits runs/folds.json --holdout 4 --device mps --epochs 60 --output runs/growth-dev --events runs/training.jsonl
.venv/bin/dashcam compare --predictions runs/{baseline-dev,neural-dev,dino-dev,mining-dev,gru-dev,road-dev,attention-dev,growth-dev}/predictions.csv --operating-points --dashboard-data runs/review.json --attention runs/attention-dev --output runs/comparison-v5.json --events runs/training.jsonl
```

- **Play epochs** replays the chosen fold and network. **Lowest loss** jumps to the best available inner validation epoch. The buttons below the slider jump to the first epoch at each width.
- Select a dot to trace one hidden neuron. The three inputs show each feature group's contribution before the ReLU activation. The output weight times the activation gives the neuron's contribution to the logit. The clip score is the sigmoid of the summed contributions plus the output bias. Color intensity is relative to the largest absolute contribution at that epoch. **View** opens the recorded clip.
- The diagram tracks one fixed inner validation event per fold at 1.5 seconds before the event. Its false alarm count covers the 90 normal inner videos with a fresh threshold per epoch. **Validation explorer** covers the outer predictions across 600 normal videos after refitting. The growing and fixed 16-neuron networks share a starting point and can produce identical early checkpoints.
- To repeat the experiment, change the base seed with `--seed 142` or `--seed 242` and use a separate output directory for each. Compare each run separately because the model names repeat. See [the results and decision](decision_reasons.md#13-does-a-growing-neural-network-reduce-false-alarms).

## Compare growth and pruning

Run the growth benchmark above first. This adds nine checkpoint comparisons for three pruning strategies. The final command preserves earlier runs and vehicle overlays in the explorer. Use the baseline and neural output directory names from your previous commands.

```bash
.venv/bin/dashcam benchmark-growth --prune --features runs/dino.npz --splits runs/folds.json --holdout 4 --device mps --epochs 60 --output runs/prune-dev --events runs/training.jsonl
.venv/bin/dashcam compare --predictions runs/{baseline-dev,neural-dev,dino-dev,mining-dev,gru-dev,road-dev,attention-dev,growth-dev,prune-dev}/predictions.csv --operating-points --dashboard-data runs/review.json --attention runs/attention-dev --output runs/comparison-v6.json --events runs/training.jsonl
```

In the [network visualizer](http://127.0.0.1:8765/#network), select **Grow + prune**. Jump between epochs **45** and **46**. Dashed circles mark removed neurons at their original positions. Solid gray circles are surviving neurons that are inactive for this example. **Best after pruning** finds the lowest inner validation loss after removal. For a comparison at equal training duration, choose the **final** rows in the validation explorer. The per-fold checkpoints store compact block widths, original neuron IDs and training normalization statistics. Load the model with `GrowingHead.from_checkpoint` and normalize its input features using the saved mean and scale.

For the two additional seeds, repeat the training command with `--seed 142` and `--seed 242` and separate output directories. Pair each with the matching growth run in its own comparison. [The decision log](decision_reasons.md#14-can-we-remove-neurons-without-increasing-false-alarms) records the results and the reason for keeping the existing model.

## Replay a CPU baseline

Score an offline video with a locally produced model. For a labeled dataset clip, choose the model whose validation fold contains that clip.

```sh
.venv/bin/dashcam replay --video path/to/dashcam.mp4 \
  --model runs/baseline-dev/fold0-rgb_flow.joblib --output runs/replay.json
```

The JSON contains scores at 250 ms intervals after a full context window is available. These are baseline model scores from a balanced research dataset. Use recorded footage for the demo and evaluate calibration and false alerts before interpreting the scores as probabilities.


## Video encoders and the selected model

This stage needs the split, CPU flow and DINOv2 feature caches. Run the ResNet history experiment first because it produces the student inputs. The video stages verify checkpoint hashes and train each head using the same fold assignments.

```bash
for backbone in resnet4 videomae vjepa2; do
  .venv/bin/dashcam encode-video --backbone "$backbone" --device mps \
    --output "runs/$backbone.npz" --events runs/training.jsonl
  .venv/bin/dashcam benchmark-video --features "runs/$backbone.npz" \
    --splits runs/folds.json --holdout 4 --device mps --output "runs/$backbone-dev" \
    --events runs/training.jsonl
done
.venv/bin/dashcam fit-fusion --events runs/training.jsonl
```

The refit writes the upload model, one out-of-fold replay model per development fold and the threshold report under `runs/vjepa2-dev/`. For a new MP4, the command-line equivalent of the fusion player is

```sh
.venv/bin/dashcam replay --video path/to/dashcam.mp4 --device mps \
  --model runs/vjepa2-dev/development-vjepa2_scene.joblib --output runs/new-video.json
```

## Rebuild the replay study

For labeled data, the following commands use each recording’s out-of-fold classifier. The first two commands produce the examples and two alert policies used in the player. The third runs a small fusion check with one event and one normal video per fold. It saves separate traces and reports both policies.

```sh
.venv/bin/dashcam evaluate-alerts --device mps --events runs/training.jsonl
.venv/bin/dashcam calibrate-alerts
.venv/bin/dashcam evaluate-alerts --mode vjepa2_scene --per-class 1 \
  --output runs/fusion-smoke --device mps --events runs/training.jsonl
```

For a matched 160-recording fusion study, use `--per-class 20` with the same default seed and write to `runs/fusion-alerts`. The eight-video check verifies the replay pipeline only. Neither study measures normal driving exposure on independent trips.

## Accuracy study

[Decision log for the accuracy study](decision.md) covers the subsequent 46 configurations and four cutoff policies. These experiments save their own classifiers under `runs/tuning/`. The player and the original 56-row dashboard comparison stay on their existing models.

On a fresh full build, run these steps in order. The evaluation step freezes both development-selected models before opening the previously used holdout. It will refuse to repeat a completed holdout comparison. The final audit rechecks the saved counts and model hashes without refitting.

```sh
.venv/bin/python scripts/encode_context.py --device mps
.venv/bin/python scripts/tune.py --context --device mps
.venv/bin/python scripts/evaluate_tuned.py --device mps
.venv/bin/python scripts/audit_tuning.py
```

The full development report is `runs/tuning/full.json`. The model hashes and cutoffs are in `runs/tuning/locked.json`. The holdout report and source-level scores are in `runs/tuning/holdout.json` and `runs/tuning/holdout-scores.npz`. Treat this as a comparison on a reused split. Future tuning needs new independent test data.

For offline analysis of a new MP4, use either saved research model. The output contains the frozen threshold, timestamped scores and sustained alerts. Use a video longer than 3.75 seconds. The first command prioritizes accuracy and the second targets 80% development recall.

```sh
.venv/bin/dashcam replay --model runs/tuning/accuracy.joblib --device mps \
  --video path/to/new.mp4 --output runs/accuracy-replay.json
.venv/bin/dashcam replay --model runs/tuning/guarded.joblib --device mps \
  --video path/to/new.mp4 --output runs/guarded-replay.json
```

## Alert-aware sampling and MViT

This study adapts [Paul Endresen’s first-place approach](https://3lc.ai/nexar-dashcam-kaggle-challenge/). See [the sampling decisions](decision.md#how-did-we-adapt-the-winning-kaggle-solution) for the experimental controls. On frozen V-JEPA 2 features, every resampling policy ranked below the fixed control (mean AP 0.7115–0.7870 versus 0.8155); the [negative result](decision.md#what-did-the-sampling-comparison-show) is recorded in the decision log. Both paths use development folds 0–3 only.

### Compare training examples

Start from the full benchmark’s `runs/folds.json`, `runs/vjepa2.npz` and pretrained weights. Repeating the encode command after interruption reuses completed batches of 24 recordings. The comparison validates the cached endpoints, labels, source order and checkpoint identity. Remove or move stale batches before re-encoding if the footage changes.

```sh
.venv/bin/python scripts/alert_study.py encode --device mps
.venv/bin/python scripts/alert_study.py compare
.venv/bin/dashcam compare --predictions runs/alert-study/predictions.csv \
  --operating-points --output runs/alert-study/comparison.json \
  --dashboard-data runs/alert-study/review.json
.venv/bin/dashcam dashboard --port 8767 --review runs/alert-study/review.json
```

Open [the sampling review](http://127.0.0.1:8767/) after starting that dashboard. Each model has 3,600 validation scores. The interactive cutoff uses pooled development scores for exploration. Use `runs/alert-study/metrics.json` for the reported results, which calibrate the cutoff separately inside each training split. Each model also has an NPZ with inner and outer predictions and a joblib refit for research. These refits use the short V-JEPA 2 input and do not replace the upload models.

### Fine-tune a video transformer

The pilot checks decoding, full-backbone gradient updates, validation and saving. It draws 24 training clips and validates on six normal and six event videos. Its metrics cannot establish model quality. Torchvision downloads generic Kinetics-400 weights on first use. Run the pilot separately from feature extraction to limit unified memory use.

```sh
.venv/bin/python scripts/train_mvit.py --pilot --device mps
```

For a longer experiment, the following starts five epochs on one development split with all 300 validation sources. Expect hours per epoch on an M5 Air. Select a different validation fold with `--fold 1`, `2` or `3`. Change the budget with `--samples` and `--epochs`.

```sh
.venv/bin/python scripts/train_mvit.py --fold 0 --samples 6000 --epochs 5 --batch 2 --device mps
```

Add `--resume` to the same command after an interruption. The runner saves the latest model, optimizer and random states every 100 batches and after validation. It writes training draws and validation scores for each epoch under `runs/mvit-finetune-0/`. Pilot artifacts use `runs/mvit-pilot-0/`. A new fit needs a fresh output directory. Use `--output` to keep a separate run. All stages emit progress to `runs/training.jsonl`.

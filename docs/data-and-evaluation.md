# Data and evaluation

## Dataset source

Nexar’s Kaggle challenge provides 1,500 labeled training videos and 1,344 challenge test videos. Positive examples cover collisions and near misses. The training labels include the time of the event and a separate, subjective time at which intervention becomes warranted. The supplied challenge test footage is already cut before the event, and Kaggle’s test CSV contains IDs rather than labels. Keep challenge test records outside model development. [Competition files and rules](https://www.kaggle.com/competitions/nexar-collision-prediction/data) · [Dataset paper](https://arxiv.org/abs/2503.03848)

The starter consumes the Kaggle CSV and MP4 layout. It requires `id,target,time_of_event,time_of_alert`, with both timestamps blank for negatives. Nexar also publishes a separate Hugging Face release with scene, lighting, and weather fields and its own access terms. That release needs a format adapter before it can be used with the starter CLI. [Hugging Face dataset card](https://huggingface.co/datasets/empiricearth/nexar_collision_prediction)

## Local protocol

- Sort source IDs and stratify five folds by binary target with seed 42. All windows from one video share its fold. The Kaggle training CSV lacks the condition fields used for slice analysis. If another release is joined, inspect sparse combinations before changing the split. Related recordings with different IDs can still leak across folds, so group by drive or deduplicate when provenance allows it.
- The CPU model uses pooled RGB from the final sampled frame and pooled dense flow between the last four sampled frames. The window loader also returns the earlier samples for temporal models.
- End every positive benchmark window 500, 1000, or 1500 ms before its annotated event. Decode frames by presentation timestamp and choose the latest frame at or before each sample time. When a cutoff leaves less than 16 frames of history, repeat the frame at time zero for the missing samples. Positive windows may precede the subjective alert annotation. Their benchmark label still describes the future event at the chosen horizon.
- Use a source midpoint window for each normal video and reuse its score at all three horizons. The loader and sampler fail on a missing file or an unusable requested window. Investigate these errors before choosing an exclusion policy.
- Compute AP separately for each synthetic horizon cohort and average the three. Each local positive contributes at every horizon, whereas the challenge provides a single pre-cut clip per test ID. Use local scores for model comparisons and label leaderboard results separately. [Official metric](https://www.kaggle.com/competitions/nexar-collision-prediction/overview#evaluation)

## Model selection and final evaluation

Use fold 4 as a final local test and pass `--holdout 4` during development. Each development model trains on three of folds 0–3 and evaluates on the fourth. The comparison command requires identical source assignments, reserved fold, and labeled evaluation windows across methods. Compare mean AP and AP at 1.5 seconds, and inspect per-fold variability. Freeze the selected architecture and training settings before fitting on folds 0–3 and scoring fold 4 once.

The first neural benchmark uses fixed-epoch AdamW and binary cross-entropy with a frozen ImageNet encoder. It records the seed, device, epochs, and batch size. Model scores on curated windows measure ranking. Operational false-alert rate and alert lead time require separate evaluation on complete recordings.

## DINOv2 development evaluation

The original ResNet test has used fold 4. The next encoder skips that fold entirely. It samples four frames at 0.5-second intervals, ending at the same cutoffs as the original benchmark. It preserves aspect ratio at 392 × 224. Each development source contributes three rows, with identical scores for the three negative windows. See the [decision log](../decision_reasons.md) for the model comparison.

The comparison reports the mean of per-fold AP values. Accuracy, precision, recall, F1 and false-positive rate pool the out-of-fold predictions separately at each horizon. The matched-recall table uses a cutoff estimated on those same predictions, so use it to compare models at equal sensitivity. The inner calibration report estimates each cutoff from the three training folds, rotating through them to generate scores. It then applies that cutoff to the fourth development fold. Model selection still used development results. Independent testing of the selected recipe needs fresh sources.

## Follow-up protocol for operational metrics

Use a separate calibration split or calibrate within each training fold. At each frame, allow only observations up to that frame. Report the first sustained threshold crossing before impact and the fraction of positives that triggered. A threshold selected to target 80% recall can yield different recall on the evaluation split. Report the achieved recall alongside the false-positive rate. Measure alert episodes per hour on long unselected negative recordings before drawing conclusions about alert frequency in normal driving.

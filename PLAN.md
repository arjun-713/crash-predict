# Dashcam collision anticipation project status

The offline project asks whether a model can distinguish an approaching collision or near miss from normal driving, and how often a sustained alert arrives early enough to count. The [results table](docs/results.md) covers clip ranking. The [decision log](decision_reasons.md) records why we chose each method, what failed and how the replay study differs from ranking.

## Completed work

| Stage | What we ran | Where to inspect it |
|---|---|---|
| Source and timestamp checks | 1,500 labeled sources, five stratified folds, three pre-event cutoffs, exact duplicate check | [Audit script](scripts/audit.py) and [protocol](docs/data-and-evaluation.md) |
| Baselines | RGB, flow, their combination, frozen ResNet-18 heads and GRU | [Benchmark](docs/results.md) |
| Spatial and motion features | DINOv2 scene and patch changes, hard-negative mining, tracking, vehicle geometry and attention | [Validation explorer](http://127.0.0.1:8765/) |
| Network capacity | Fixed and growing heads, contribution-based and random pruning, three seeds | [Network visualizer](http://127.0.0.1:8765/#network) |
| Temporal experiments | History length, last-block fine-tuning, exponential loss, smoothness, VideoMAE, V-JEPA 2 and student models | [Training code](src/dashcam_anticipation/video_benchmark.py) |
| Selection | Compared 56 configurations and checkpoints, calibrated thresholds inside training folds, refit V-JEPA 2 + DINOv2 | [Fusion model](src/dashcam_anticipation/fusion.py) |
| Offline review | 160 DINOv2 replays, eight fusion checks, both operating rules, local MP4 inference with either model, JSON export | [Replay player](http://127.0.0.1:8765/replay) |

## Scope of the evidence

The original 56 rows and the [accuracy study](decision.md) use folds 0–3 for development. Fold 4 has been used for ResNet-18, the original fusion model and a follow-up comparison of two locked candidates. Fresh labeled drives are needed for a final independent estimate of the selected model.

The Kaggle training CSV has no verified camera, drive, weather or lighting identifiers. Exact duplicate detection cannot rule out related recordings. Night, rain, highway and urban comparisons require reliable metadata. Any transfer study on CCD or DoTA must first align ego involvement and event definitions.

The replay study exposed frequent false alerts and missed events. Before considering live use, lock the candidate and alert rule, measure them on independent long drives, report false episodes per hour by driving condition and include the delay between capture and alert. The current player is for recorded footage only.

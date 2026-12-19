# Dashcam collision anticipation plan

Train an ego-centric video model to rank impending collisions and near misses above normal driving. The main experiment is whether motion and longer temporal context help at the 1.5-second horizon while keeping false alerts low.

## 1. Establish the baseline

- Run the Nexar loader and deterministic five-fold split at the source video level. Audit label counts, usable windows, and the latest sampled timestamp relative to impact. Record any missing videos or annotations before fitting models.
- Extract 16 frames at 8 FPS. The starter projects the input to 96×96 with its aspect ratio preserved for fast CPU feature extraction. Benchmark RGB only, Lucas-Kanade flow only, and their combination with logistic regression. All three use the same source folds and endpoint policy.
- Inspect out-of-fold errors by horizon. Save the metrics, split seed, and predictions so the next model can use exactly the same evaluation examples.

**First milestone.** Run the three feature modes on a labeled Nexar fold, produce AP at all three lead times, and replay a held-out positive and a held-out negative. Verify that no positive evaluation window includes impact footage.

## 2. Compare learned spatial and temporal strategies

- Use a frozen ImageNet ResNet-18 to embed the same 16 sampled frames. Compare a linear classifier on the last frame, a linear classifier on the mean of all frames, and a forward-only GRU. The two linear heads test whether seeing more frames helps. The GRU adds ordering and model capacity. If it wins, add a capacity-matched pooled head or an order ablation before attributing the gain to temporal order.
- Keep fold 4 reserved during model selection. Within folds 0–3, compare mean AP and AP at 1.5 seconds per fold, inspect false positives, and favor the simpler recipe when differences are small or inconsistent. Freeze the winner before evaluating fold 4.
- After this comparison, try fine-tuning ResNet-18 and adding a flow stream. Keep endpoint and split policies fixed. Compare 1-, 2-, and 4-second histories and test exponential anticipation loss against binary cross-entropy. Mine hard negatives inside training folds and keep a buffer before the alert annotation.
- If the smaller models plateau, compare a frozen VideoMAE, MViT, or V-JEPA2 backbone before attempting full fine-tuning. Match protocols before comparing published scores. [BADAS paper](https://arxiv.org/abs/2510.14876) · [BADAS 2.0 benchmark](https://www.nexar-ai.com/badas-20)

## 3. Evaluate alerts on complete recordings

- Define a sustained-alert rule on held-out tuning videos. Count its delay when calculating lead time. Report recall alongside mean time to accident among detected events so missed events remain visible.
- Report false-positive rate at a validation-selected threshold targeting 80% recall. Also report alerts per hour on representative continuous negative footage. The curated Nexar benchmark alone cannot estimate the latter.
- Report slice counts for night, rain, urban, and highway where metadata is available. Investigate duplicate drives and group by drive or camera when a reliable identifier exists. For DoTA or CCD transfer tests, check ego involvement and align label definitions before comparing scores.

## 4. Build an offline playback demo

Show a recorded video alongside its score timeline, with clickable timestamps and the first sustained alert marked. Use held-out examples that include a correct early alert, a miss, and a false alert. Benchmark end-to-end decode and inference on the available hardware before any ONNX or edge performance claims. Keep the prototype on recorded footage while measuring reliability.

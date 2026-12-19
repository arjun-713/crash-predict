# Dashcam collision anticipation plan

Train an ego-centric video model to rank impending collisions and near misses above normal driving. The main experiment is whether motion and longer temporal context help at the 1.5-second horizon while keeping false alerts low.

## 1. Establish the baseline

- Run the Nexar loader and deterministic five-fold split at the source video level. Audit label counts, usable windows, and the latest sampled timestamp relative to impact. Record any missing videos or annotations before fitting models.
- Extract 16 frames at 8 FPS. The starter projects the input to 96×96 with its aspect ratio preserved for fast CPU feature extraction. Benchmark RGB only, Lucas-Kanade flow only, and their combination with logistic regression. All three use the same source folds and endpoint policy.
- Inspect out-of-fold errors by horizon. Save the metrics, split seed, and predictions so the next model can use exactly the same evaluation examples.

**First milestone.** Run the three feature modes on a labeled Nexar fold, produce AP at all three lead times, and replay a held-out positive and a held-out negative. Verify that no positive evaluation window includes impact footage.

## 2. Learn a short temporal model

- Train a pretrained ResNet-18 RGB model on the same windows, then measure the value of adding a second flow stream. Increase the image size only after measuring its cost. Compare the small network against the CPU baseline and record training time and inference latency.
- Add a causal GRU over per-frame features. Compare 1-, 2-, and 4-second histories, keeping window endpoints fixed. Start with binary cross-entropy. Evaluate the exponential anticipation loss as a separate experiment and keep its time scale in seconds. Use only prefixes before impact. When mining hard negatives from positive recordings, require separation from the alert annotation and keep the source in its original fold.
- If the simpler models plateau, try a frozen video backbone with a lightweight head before fine-tuning. Compare with VideoMAE, MViT, or V-JEPA2 on the same split and report the extra compute. Published BADAS results provide reference points. Match the data and evaluation protocol before drawing comparisons. [BADAS paper](https://arxiv.org/abs/2510.14876) · [BADAS 2.0 benchmark](https://www.nexar-ai.com/badas-20)

## 3. Evaluate alerts on complete recordings

- Define a sustained-alert rule on held-out tuning videos. Count its delay when calculating lead time. Report recall alongside mean time to accident among detected events so missed events remain visible.
- Report false-positive rate at a validation-selected threshold targeting 80% recall. Also report alerts per hour on representative continuous negative footage. The curated Nexar benchmark alone cannot estimate the latter.
- Report slice counts for night, rain, urban, and highway where metadata is available. Investigate duplicate drives and group by drive or camera when a reliable identifier exists. For DoTA or CCD transfer tests, check ego involvement and align label definitions before comparing scores.

## 4. Build an offline playback demo

Show a recorded video alongside its score timeline, with clickable timestamps and the first sustained alert marked. Use held-out examples that include a correct early alert, a miss, and a false alert. Benchmark end-to-end decode and inference on the available hardware before any ONNX or edge performance claims. Keep the prototype on recorded footage while measuring reliability.

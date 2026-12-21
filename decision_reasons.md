# Decision reasons

This log explains the major decisions in the dashcam collision anticipation project. Add an entry when we choose or change the dataset, labels, splits, preprocessing, encoder, model, training recipe, metrics, alert policy, or deployment approach. Write each entry as a question and answer. Record what we chose, why, which alternatives we tried or deferred, what evidence we used, and what would change the decision. Keep earlier entries when a later result changes our mind.

## 1. Project and dataset

### What are we predicting, and why?

**Answer.** We predict whether the camera vehicle is approaching a collision or near miss from its road-facing dashcam footage. We want to know whether a model can recognize the lead-up early enough to be useful. The input ends before the event, so the model cannot use the impact itself as evidence.

### Which dataset did we choose, and why?

**Answer.** We chose Nexar’s Kaggle release because it provides ego-centric footage, event and alert timestamps, and an evaluation protocol at 0.5, 1.0, and 1.5 seconds before impact. We verified all 1,500 labeled training videos, split evenly between normal driving and collisions or near misses. The Kaggle layout also matches our loader. CCD and DoTA remain candidates for testing generalization after we align ego involvement and event labels. We have left the separate Kaggle competition test set outside the local workflow. [Nexar dataset](https://www.kaggle.com/competitions/nexar-collision-prediction/data) · [Local data protocol](docs/data-and-evaluation.md)

### How did we split training, validation, and testing?

**Answer.** We used five stratified folds of 300 source videos with seed 42. Every window from the same source stays in its fold, which prevents overlapping clips from appearing on both sides of a split. Each development model trains on 900 videos and validates on 300. We rotate the validation fold through folds 0–3 and reserve fold 4 from both supervised fitting and model selection. We used the 300 reserved videos once for the original ResNet experiment described below. Later model choices require fresh data for independent testing. The split groups by source ID. If we later obtain reliable drive IDs, we can check whether related recordings share a fold. [Evaluation protocol](docs/data-and-evaluation.md)

## 2. Inputs and training

### What video context did we choose, and why?

**Answer.** We sample 16 frames at 8 FPS, giving about two seconds of context. We resize and pad each frame to 96 × 96 while preserving its aspect ratio. This was a practical starting point for the first benchmark on the MacBook Air. All methods share the same cutoffs. Each positive gets a window at each of the three pre-impact horizons. Each normal video supplies one midpoint window reused across the three horizons.

The first real run exposed one short-history clip, `00383`. At its 1.5-second cutoff, the requested window started before the recording. We repeat the frame at time zero for those missing samples so the recording stays in every comparison and every frame still precedes the cutoff. We also added backward keyframe seeking to reduce decode work. The optimized and from-start decoders returned identical sampled frames on the 12 Nexar videos checked. [Sampler](src/dashcam_anticipation/video.py)

### Which encoder did we choose, and why?

**Answer.** We chose a frozen ResNet-18 initialized with ImageNet weights. It gives each frame a 512-dimensional feature vector and ran successfully on the M5 through PyTorch MPS. Freezing it lets us cache features once and give each prediction head the same representation. That keeps the first experiment focused on how the heads use the available frames. We deferred fully fine-tuning the encoder and trying VideoMAE, MViT, or V-JEPA2. None of those options has been evaluated on our split yet. [Encoder implementation](src/dashcam_anticipation/neural.py)

### Which training strategies did we compare, and why?

**Answer.** We trained six strategies on the same development split. Three CPU logistic regression baselines use pooled RGB from the final frame, Lucas-Kanade optical flow across the last four frames, or both. They give us inexpensive reference points and test whether the current motion features add signal.

The three neural strategies use the same frozen features. The last-frame linear head tests how far one frame can go. The mean-pooled linear head averages every frame and tests whether seeing more of the scene helps. The forward-only GRU learns from the ordered sequence and also has more trainable parameters. For the neural comparison we used binary cross-entropy, AdamW, 10 epochs, and batches of 32. We kept exponential anticipation loss and alternate window lengths for later controlled experiments. [Training implementation](src/dashcam_anticipation/neural.py)

## 3. Model selection

### What did we measure, and why did we start with AP?

**Answer.** We measured average precision at 0.5, 1.0, and 1.5 seconds before impact, then averaged the three values. AP compares ranking quality across thresholds and matches the type of metric used by Nexar. We look at mean AP and AP at 1.5 seconds because a model with more warning time is the research goal. Accuracy and F1 answer threshold-dependent questions and were outside this comparison. [Nexar evaluation](https://www.kaggle.com/competitions/nexar-collision-prediction/overview#evaluation)

### Which model did we choose to take into the final local test, and why?

**Answer.** We selected the **frozen ResNet-18 with mean pooling and a linear head** using development results. It led on the first development fold and on three of the four development folds overall. It had the highest four-fold mean AP and the highest AP at 1.5 seconds. Its mean AP lead over the last-frame ResNet was only 0.0033, so the size of the benefit from using multiple frames is still uncertain. We froze the choice before the final local test described below.

| Strategy | AP at 0.5 s | AP at 1.0 s | AP at 1.5 s | Mean AP |
|---|---:|---:|---:|---:|
| ResNet mean pool | 0.6911 | 0.6785 | 0.6709 | 0.6802 |
| ResNet last frame | 0.6932 | 0.6746 | 0.6630 | 0.6769 |
| ResNet GRU | 0.6600 | 0.6481 | 0.6424 | 0.6502 |
| RGB logistic regression | 0.6091 | 0.5976 | 0.5831 | 0.5966 |
| RGB and flow logistic regression | 0.5728 | 0.5854 | 0.5581 | 0.5721 |
| Flow logistic regression | 0.5674 | 0.5760 | 0.5486 | 0.5640 |

These results come from the local benchmark across folds 0–3. The run artifacts are kept in the Git-ignored `runs/` directory. [Fold 0 comparison](runs/comparison-fold0.json) · [Four-fold comparison](runs/comparison-dev.json)

### Why did we pass on the other models for this test?

**Answer.** The last-frame ResNet won at 0.5 seconds and remains a close alternative. Mean pooling got the nod because it did better at the earlier 1.5-second horizon and across horizons on average. The GRU fit the training data more closely on fold 0 without improving validation AP over mean pooling. We passed on that GRU configuration and would revisit it with an experiment that separates sequence order from model capacity. RGB logistic regression remains our strongest CPU reference. Our pooled optical-flow features lowered mean AP when added to RGB, so we dropped that combination from the final-test candidate list. Other motion features and fusion methods remain untested.

## 4. Final local test

### How did we pick an alert threshold, and why?

**Answer.** We pooled the 1,200 out-of-fold development scores at 1.5 seconds and selected the highest threshold that achieved at least 80% recall. This choice favors catching events early and limits false positives as far as the target recall allows for a single threshold. The threshold was **0.373003**. It caught 480 of 600 positives and flagged 363 of 600 normal clips in development. We saved the threshold and training settings before opening fold 4, then applied the same cutoff at all three test horizons. A score at or above the threshold counts as a positive. [Frozen configuration](runs/holdout-config.json)

### How did the selected model do on fold 4?

**Answer.** We retrained only the selected head on all 1,200 development videos with the frozen recipe and evaluated it on 300 test videos. Mean AP was **0.6837**. The model found **116 of 150** positives at 1.5 seconds and flagged **87 of 150** normal clips. The shorter horizons reuse the same negative clips and scores, so their false-positive rates match.

| Lead time | AP | Precision | Recall | F1 | Accuracy | False-positive rate |
|---|---:|---:|---:|---:|---:|---:|
| 0.5 s | 0.7004 | 57.8% | 79.3% | 0.669 | 60.7% | 58.0% |
| 1.0 s | 0.6848 | 57.4% | 78.0% | 0.661 | 60.0% | 58.0% |
| 1.5 s | 0.6658 | 57.1% | 77.3% | 0.657 | 59.7% | 58.0% |

The test mean AP is close to the development mean AP of 0.6802. The fixed threshold missed the 80% recall target on fold 4 and generated too many false positives for an alerting prototype. We keep this model and threshold as the benchmark reference. The rates above describe balanced, curated clips. Alerts per hour and mean alert lead time require testing on complete recordings. [Fixed-threshold results](runs/holdout-fold4/fixed-threshold-results.json)

## 5. Reducing false alarms on the development folds

### What was going wrong with ResNet-18?

**Answer.** At 1.5 seconds, 363 of 600 normal development clips crossed the original threshold. A simple brightness or motion filter looked unpromising. For example, the middle half of the false alarms had mean normalized optical-flow magnitudes from 0.0046 to 0.0115. The middle half of correctly detected events ranged from 0.0042 to 0.0093. That overlap motivated a test of **where the scene changes** alongside **what the latest frame shows**. These measurements do not identify the cause of individual errors.

### Why did we change the encoder and frame sampling?

**Answer.** We chose a frozen DINOv2 ViT-S/14 for the next experiment. It gives us a grid of image features, so we can compare the same parts of the road across frames. The old 96 × 96 input left about 54 pixels of image height for a typical widescreen video. We now preserve the aspect ratio inside 392 × 224 pixels. To limit GPU work, we sample four frames at 0, 0.5, 1.0 and 1.5 seconds before each window ends. We keep the same source IDs and pre-event endpoints. At the 1.5-second evaluation horizon the entire input runs from 3.0 to 1.5 seconds before the event.

We encoded only folds 0–3 on the Mac's MPS GPU and cached the features. Each frame is encoded independently. Each window selects its four frames before computing temporal differences. Neither the timestamp, video ID, fold, nor annotation is a classifier input. We changed the encoder, resolution, sampling and head together, so this comparison cannot isolate the benefit of DINOv2 alone. [Encoder and replay](src/dashcam_anticipation/dino.py)

### What did we train, and which parts helped?

**Answer.** We averaged patch features across the latest frame and across its central road region. That gives the spatial classifier 768 inputs. We also measured cosine distance between corresponding patches in consecutive frames. We summarized the changes over a 4 × 7 grid and across the full image, including their spread and how they evolved. These 164 features describe visual change, which can include camera movement.

We fitted a regularized logistic regression to the spatial features and then to all 932 features. Each scaler learned from its own training split. We also trained 100 shallow gradient-boosted trees on the change features alone. The selected **DINOv2 ensemble** averages the combined logistic score with the tree score, giving them 70% and 30% weight respectively. The heads train on CPU from the GPU cache. [Classifier recipes](src/dashcam_anticipation/probes.py)

| Development model | AP at 0.5 s | AP at 1.0 s | AP at 1.5 s | Mean AP | False positives at 80% early recall |
|---|---:|---:|---:|---:|---:|
| ResNet-18 mean pool | 0.6911 | 0.6785 | 0.6709 | 0.6802 | 363 / 600 |
| DINOv2 spatial only | 0.7746 | 0.7384 | 0.7082 | 0.7404 | 276 / 600 |
| DINOv2 changes only, trees | 0.6604 | 0.6641 | 0.6557 | 0.6601 | 367 / 600 |
| DINOv2 spatial and changes, logistic | 0.8049 | 0.7742 | 0.7478 | 0.7756 | 254 / 600 |
| **DINOv2 ensemble** | **0.8112** | **0.7856** | **0.7607** | **0.7858** | **252 / 600** |

Adding change features to the spatial logistic model raised mean AP by 0.0352. The ensemble then improved mean AP on all four folds, though its lead over the combined logistic model on fold 2 was just 0.0006. It prevented only two more false positives overall at matched recall. Keep the combined logistic model as a simpler alternative if inference cost matters.

We explored different pooling methods, regularization strengths, kernel ridge regression, motion weights and blends on these same development folds. With tree weights of 15%, 30% and 50%, mean AP was 0.7844, 0.7858 and 0.7781. We chose 30% for its mean AP and 1.5-second AP. The small lead over 15% may be sampling noise. These are model-selection results. [Comparison of ten models](runs/comparison-v2.json)

### Did accuracy, precision and F1 improve at the same recall?

**Answer.** Yes. We pooled each model's out-of-fold scores and picked its highest cutoff reaching 80% recall at 1.5 seconds. Each model caught 480 of 600 events. The ensemble corrected 177 old false alarms and introduced 66 new ones, for **111 fewer false alarms**. It also recovered 64 missed events while missing 64 events ResNet had caught. Equal recall does not mean both models found the same events.

| At 1.5 seconds | Accuracy | Precision | Recall | F1 | False-positive rate |
|---|---:|---:|---:|---:|---:|
| ResNet at matched recall | 59.75% | 56.94% | 80.00% | 0.6653 | 60.50% |
| Ensemble at matched recall | 69.00% | 65.57% | 80.00% | 0.7207 | 42.00% |
| ResNet at 0.5 cutoff | 61.50% | 61.31% | 62.33% | 0.6182 | 39.33% |
| Ensemble at 0.5 cutoff | 69.33% | 68.41% | 71.83% | 0.7008 | 33.17% |

The 0.5 cutoff improves accuracy slightly over the ensemble's matched-recall cutoff but misses 49 additional events. We kept the early-recall objective. For future offline replay, we fitted the ensemble on all 1,200 development sources and saved the pooled cutoff of **0.444884** with it. The scores come from a balanced sample and should not be read as real-world crash probabilities.

### How did we check the threshold without using the evaluation fold's labels?

**Answer.** The matched-recall table sets and measures each cutoff on the same development predictions. To check how well a cutoff transfers, we also held out one outer fold at a time. Within the remaining three folds, we trained on two and scored the third in rotation. We chose the 80% early-recall cutoff from those inner predictions, fitted the model again on all three training folds and applied that cutoff unchanged to the outer fold at every horizon.

| Outer validation horizon | Accuracy | Precision | Recall | F1 | False-positive rate |
|---|---:|---:|---:|---:|---:|
| 0.5 s | 70.67% | 66.53% | 83.17% | 0.7393 | 41.83% |
| 1.0 s | 70.75% | 66.58% | 83.33% | 0.7402 | 41.83% |
| 1.5 s | 68.92% | 65.57% | 79.67% | 0.7193 | 41.83% |

At 1.5 seconds we caught 478 of 600 events and flagged 251 of 600 normal clips. The inner procedure isolates threshold fitting. We still used the development results to choose features and models. Fold 4 was already examined for the original ResNet test, so we left it out of this iteration. **We need fresh labeled footage to estimate the selected ensemble's test performance.** The remaining false alarms rule out live driving alerts. [Threshold results](runs/dino-dev/inner-calibration.json) · [Reproduction steps](README.md#reproduce-the-dinov2-experiment)

## 6. Decisions still open

### Which mistakes should we investigate next?

**Answer.** Start with the 186 normal clips flagged by both models and the 56 events both missed at matched recall. Review development footage to distinguish recurring traffic situations from camera or sampling artifacts. Test any hard-negative mining inside training folds, then measure alerts per hour on continuous normal footage and lead time on unseen events. Record new data, model, threshold and deployment decisions here. [Project plan](PLAN.md)

## 7. Testing more normal driving footage

### Did hard-negative mining reduce false alarms?

**Answer.** No. We kept the original DINOv2 ensemble. Training previously repeated the same midpoint three times per normal source, so we tested whether replacing the two duplicates with different footage would help. We cached four additional windows at 15%, 32%, 68% and 85% of each of the 600 normal development recordings. This gave us 2,400 candidates without adding new source videos.

The diverse variant took the first and last candidates. The hard-negative variant trained an initial ensemble on the current training split and took the two highest-scoring candidates from each training source. Every inner calibration split repeated that procedure using only its own training videos. We kept three windows per source, the same class balance, and the original validation windows. The saved outer selections each contain 450 normal training sources and exclude the validation and reserved folds.

| Normal training windows | Mean AP | AP at 1.5 s | False alarms at 80% early recall | Accuracy at that cutoff |
|---|---:|---:|---:|---:|
| Repeated midpoint | 0.7858 | 0.7607 | 252 / 600 | 69.00% |
| Midpoint and two fixed times | 0.7520 | 0.6992 | 303 / 600 | 64.75% |
| Midpoint and two hard examples | 0.7395 | 0.6813 | 332 / 600 | 62.33% |

The result also held with thresholds fitted inside each training split. The original ensemble made 251 false alarms, the diverse variant made 302 and the hard-negative variant made 331. Our validation negatives all come from the midpoint, so this comparison leaves open whether extra windows help on continuous drives. We should measure that separately before deciding which sampling strategy to use there. [Comparison](runs/comparison-v3.json) · [Inner calibration](runs/mining-dev/inner-calibration.json)

## 8. Making training visible

### Why track training and validation loss together?

**Answer.** A falling training loss can hide a model getting worse on unseen clips. We reran the three neural heads on MPS across four development folds with telemetry enabled. All three reproduced their original mean APs. On fold 3 the GRU reached its lowest validation loss of 0.614 at epoch 2. By epoch 10 its training loss fell to 0.071 while validation loss rose to 1.396. We kept the fixed ten-epoch recipe for this comparison. If we test early stopping, we should choose the stopping point within training data before scoring the outer fold.

The dashboard records sampled batch loss, source IDs, cutoff times and epoch-level validation AP at the three horizons. It skips intermediate validation when there is no reserved fold, so the original final-test procedure stays intact. A recorded replay uses the event timestamps and skips startup time before measurements begin. It never launches training. [Training code](src/dashcam_anticipation/neural.py)

### What do the video and the interactive threshold show?

**Answer.** The video follows sampled training windows when available. In review mode it shows context leading up to an out-of-fold prediction. The explorer uses a separate, saved snapshot from the latest development comparison. Moving its threshold recalculates outcomes locally and leaves the model files and training settings unchanged. The comparison export rejects partial cohorts and reserved sources. This lets us inspect false alarms without drawing new examples from the old test fold. [Dashboard guide](README.md#watch-training-live)

## 9. Early stopping and regularization

### How did we choose when to stop without tuning on the evaluation clips?

**Answer.** On each of the four development runs, we divided the 900 training videos into 720 fitting sources and 180 stopping sources, stratified by label. We monitored binary cross-entropy for up to 15 epochs, allowing three epochs without an improvement of at least 0.0001. We then restarted from the same initialization and fitted all 900 training sources for the selected number of epochs. The 300 outer validation sources only entered scoring after refitting. The dashboard's epoch curves for these runs describe the inner split. The saved checkpoints include the inner source IDs and loss histories.

### Did the GRU benefit?

**Answer.** The original fixed ten-epoch GRU reached 0.6502 mean AP. The early-stopped GRU chose epochs 1, 1, 3 and 1 and reached **0.6899** mean AP and **0.6800** AP at 1.5 seconds. Adding 30% input dropout and increasing AdamW weight decay from 0.0001 to 0.01 selected epochs 2, 3, 1 and 1 and reached 0.6668 mean AP. We prefer the first stopping recipe for the GRU. The new training loop also shuffles batches differently, and the regularization run changes two settings together, so the scores cannot isolate every effect. [Training code](src/dashcam_anticipation/sequence.py) · [GRU results](runs/gru-dev/metrics.json)

## 10. Vehicle detection and tracking

### Why use a separate detector?

**Answer.** A changing image patch might be a moving car, a shadow or the camera turning. We added a frozen COCO SSDLite320 MobileNetV3 detector to identify cars, motorcycles, buses and trucks explicitly. It uses the existing torchvision dependency and runs on MPS. We retained up to 16 detections per frame above a 0.30 score cutoff, with overlap suppression at 0.45 IoU. These are starting settings. No vehicle boxes were manually labeled for training or verification.

We sample seven frames over 1.5 seconds at 4 Hz. The tracker matches each frame's boxes to active tracks using a one-to-one Hungarian assignment based on overlap, predicted center movement and size change. It tolerates one missed frame. Each window starts with an empty tracker, so a later window cannot change earlier IDs. The 3,600 windows matched the DINOv2 source IDs, cutoffs, labels and horizons exactly. Of these, 3,052 contained a detection and 2,354 had at least one track observed three or more times. The count includes repeated midpoint windows for normal clips. This is coverage, not an estimate of detection accuracy. [Implementation](src/dashcam_anticipation/tracking.py)

## 11. Relative motion and collision geometry

### Can tracked vehicles tell us whether a situation is becoming dangerous?

**Answer.** We measured normalized box size, road position, lateral and vertical motion, projected center crossing, and apparent expansion. After at least three observations, the tracker fits a straight line through up to five past and current measurements. For an expanding object, its apparent scale divided by its growth rate gives a time-to-contact proxy. We cap its influence at a ten-second horizon and supply a validity flag. Turns, camera motion, detector jitter and changing object orientation can all distort it. We have no ground-truth distance, lane geometry or vehicle speed. [Features](src/dashcam_anticipation/geometry.py)

We compared four variants with the original windows and reused the same inner calibration protocol. The box variants summarize detector outputs across time without relying on track identity. The geometry variants additionally use the matched tracks. When combined with DINOv2, the extra inputs go to both the regression and tree branches.

| Model | Mean AP | AP at 1.5 s | Early recall with inner cutoffs | False alarms out of 600 |
|---|---:|---:|---:|---:|
| Original DINOv2 ensemble | 0.7858 | 0.7607 | 79.7% | 251 |
| Boxes only | 0.6480 | 0.6320 | 78.7% | 343 |
| Boxes and geometry | 0.6574 | 0.6190 | 79.7% | 360 |
| DINOv2 with boxes | 0.7885 | 0.7582 | 79.3% | 261 |
| DINOv2 with boxes and geometry | 0.7854 | 0.7520 | 79.3% | 268 |

DINOv2 with boxes gained 0.0027 mean AP but lost early AP and made ten more false alarms. We kept the original ensemble for early warnings. We also verified offline replay on development video 00004 with the geometry model that excluded fold 0. [Scores](runs/road-dev/metrics.json) · [Threshold check](runs/road-dev/inner-calibration.json)

## 12. Vehicle and temporal attention

### Can the network learn which vehicles and moments to emphasize?

**Answer.** We trained a small network on each tracked vehicle's 22 box and motion features. One learned score weights the visible vehicles within each frame. A second weights the seven sampled moments using their features, counts and relative times. Padding and empty frames receive zero weight. A completely empty window leaves only the output bias. Our control uses uniform weights at both stages with the same feature encoder, dropout, optimizer and early stopping rule. We also tested a fixed blend of 80% scene ensemble and 20% vehicle score so the experiment could retain scene context. We did not search blend weights on the evaluation folds.

| Model | Mean AP | AP at 1.5 s | False alarms out of 600 at ≥80% early recall |
|---|---:|---:|---:|
| Vehicle mean | 0.6386 | 0.6117 | 390 |
| Vehicle attention | 0.6370 | 0.6043 | 418 |
| Scene with vehicle mean | 0.7868 | 0.7614 | 253 |
| Scene with vehicle attention | 0.7863 | 0.7591 | 254 |
| Original DINOv2 ensemble | 0.7858 | 0.7607 | 252 |

These cutoffs use pooled development predictions to catch at least 480 of 600 events at 1.5 seconds. The vehicle-only attention model caught 495 (82.5%). Its cutoff included a tie across 55 windows with no detected vehicles, including 16 events. All other models caught 480. This makes the standalone attention false alarm count less directly comparable. Section 11 uses training-only calibration, which explains the different counts. The comparison covers the same 1,200 development sources across four folds. Fold 4 stayed out of these experiments.

### Which model should we keep?

**Answer.** Keep the original scene ensemble for replay. The boxes model led on mean AP. Adding averaged vehicle scores gave the highest early AP by 0.0007 over the original, with one additional false alarm and a second inference pipeline. Learned weights did not beat averaging. These small differences give us little evidence of a reliable improvement. False alarms remain too frequent for driver alerts. The next evaluation needs independent footage and a fixed threshold. We saved the out-of-fold weights to inspect what the vehicle network emphasized. The weights alone cannot tell us which vehicle caused the incident or how the scene ensemble made its decision.

[Attention model](src/dashcam_anticipation/attention.py) · [All 22 methods](runs/comparison-v4.json)

## 13. Does a growing neural network reduce false alarms?

### Why grow just the classifier?

**Answer.** We kept the frozen DINOv2 encoder and used its 932 scene, center and motion features. This lets us change the classifier's capacity while holding the video input constant. We fit a standardizer on the training subset, applied 30% input dropout, then trained one ReLU hidden layer and a binary output with AdamW (learning rate 0.0003, weight decay 0.01, batch size 256). A training epoch here is a pass over cached feature vectors. It does not update DINOv2.

We compared fixed widths of 16 and 128 with a model that starts at 16 and doubles up to 128. After five consecutive epochs without a 0.0001 improvement in inner validation loss, it adds a block at the next epoch and resets the patience counter. The new units have random input weights and zero output weights. This preserves the score at expansion and the existing optimizer state. Training can subsequently change those weights. We do not remove units. All models had 60 epochs and the same minibatch order within a fold and seed. The cost per epoch varies with width.

### How did we separate the benefit of training longer from the benefit of growth?

**Answer.** In each outer training fold, 720 sources fit the model and 180 determined the expansion schedule and lowest-loss epoch. We restarted on all 900 training sources with the same schedule and recorded predictions at epoch 10, the selected epoch and epoch 60 on the other 300 sources. The same 1,200 development videos and inner split assignments were used for all three random seeds. Fold 4 stayed excluded. These are repeated fits on the same data, not three independent test datasets.

| Hidden layer | Epoch | False alarms, seeds 42 / 142 / 242 | Mean false alarms per 600 |
|---|---|---|---:|
| 16, before any growth | 10 | 263 / 265 / 265 | 264.3 |
| Fixed 16 | 60 | 257 / 254 / 270 | 260.3 |
| Growing 16 to 128 | 60 | 258 / 262 / 265 | 261.7 |
| Fixed 128 | 10 | 244 / 252 / 262 | 252.7 |
| Fixed 128 | 60 | 262 / 266 / 273 | 267.0 |
| Original scene ensemble | Reference | 252 (one deterministic fit per fold) | 252.0 |

For each method and seed we set the cutoff on pooled development scores to catch 480 of 600 events at 1.5 seconds. This diagnostic comparison holds recall constant. It does not estimate performance at an independently calibrated deployment threshold. A false alarm here means one flagged normal video at its midpoint, not an alert per hour.

### Did we keep the larger model?

**Answer.** No. The growing model reached 128 neurons in every run. All 12 inner selections favored a checkpoint before the first expansion. The full-length growing network made slightly fewer false alarms on average than it did at epoch 10, but a fixed 16-neuron network trained equally long did slightly better on average. The fixed 128-neuron head at epoch 10 beat our reference on one seed and tied it on another. Its advantage did not persist across seeds. We kept the existing scene ensemble. A future comparison needs independent footage and a locked cutoff.

[Implementation](src/dashcam_anticipation/growth.py) · [Main run](runs/comparison-v5.json) · [Seed 142](runs/growth-142/compare.json) · [Seed 242](runs/growth-242/compare.json)

## 14. Can we remove neurons without increasing false alarms?

### Which neurons did we remove and why?

**Answer.** After epoch 45 of 60, we ranked each hidden neuron by its mean absolute contribution to the output logit across fitting windows. For ReLU units this equals the mean activation multiplied by the absolute output weight. We kept the smallest set accounting for 90% of that total, with a floor of 16 neurons. This rule considers how often a neuron activates as well as the size of its outgoing weight. It can undervalue a neuron that responds only to a rare hazard. We chose the 90% budget before running the experiment.

We physically removed rows, columns and the corresponding AdamW state. Surviving neurons retained their optimizer history and had 15 epochs to adapt. A control removed random neurons to exactly the same width. Another model started at 128 and used the same contribution rule without growing. We stopped all further growth at the pruning boundary.

### How did we prevent leakage?

**Answer.** We reused section 13's source splits, optimizer, frozen encoder, seed offsets and minibatches. The 720 fitting sources determined the inner ranking. The 180 inner validation sources determined growth timing and the best epoch from 46 through 60. On each 900-source refit we recomputed importance using only those 900 sources. The diagram therefore shows a potentially different width from the refitted model. The 300 outer sources supplied only evaluation scores. We verified identical epoch 45 predictions between the two growing arms before removal. Fold 4 remained excluded.

### What happened at the same training duration and recall?

**Answer.** The primary comparison uses epoch 60 in all neural arms. Each seed's pooled development threshold caught 480 of 600 events at 1.5 seconds. Smaller false alarm counts are better. AP and width are means across the three seeds and four development folds. These runs reuse the same videos and do not constitute an independent test.

| Classifier | Mean hidden width | Mean AP | AP at 1.5 s | False alarms per 600, seeds 42 / 142 / 242 | Mean false alarms |
|---|---:|---:|---:|---|---:|
| Grow only | 128 | 0.7818 | 0.7515 | 258 / 262 / 265 | 261.7 |
| Grow then prune by contribution | 57 | 0.7811 | 0.7509 | 257 / 271 / 265 | 264.3 |
| Grow then remove at random | 57 | 0.7776 | 0.7479 | 268 / 264 / 255 | 262.3 |
| Start at 128 and prune | 110.9 | 0.7806 | 0.7499 | 257 / 277 / 267 | 267.0 |
| Fixed 128 | 128 | 0.7816 | 0.7512 | 262 / 266 / 273 | 267.0 |
| Current DINOv2 ensemble | — | 0.7858 | 0.7607 | 252 (deterministic) | 252.0 |

The contribution rule removed 55.5% of the growing head's hidden neurons on average, leaving 38 to 70. It kept all of the first 32 in every refit but only 21 of the 768 units added in the last expansion across the 12 refits. New units started with zero output weights and trained for fewer epochs, which may partly explain this pattern. The savings apply to the classifier alone. We did not measure end-to-end latency or change the video encoder.

### Should we switch models?

**Answer.** Keep the DINOv2 ensemble. The smaller growing head produced one fewer false alarm than growth alone on the first seed, nine more on the second and the same count on the third. The random control achieved fewer false alarms on average but lower early AP. We found no consistent improvement in false alarms from pruning. The selected post-pruning checkpoints for contribution-based removal averaged 268 false alarms. The selected random control varied considerably across seeds (245, 279, 249).

[Pruning code](src/dashcam_anticipation/pruning.py) · [Main comparison](runs/comparison-v6.json) · [Seed 142](runs/prune-142/compare.json) · [Seed 242](runs/prune-242/compare.json)

## 15. Which temporal information actually helped?

### Did a longer history or a different loss improve the GRU?

**Answer.** We used frozen ResNet-18 features sampled at 4 Hz, a 64-unit forward GRU and a linear risk head. Each of the four outer fits used a fixed three-epoch AdamW schedule and a fold-specific seed. Windows of 4, 8 and 16 frames cover nominal histories of 1, 2 and 4 seconds. The elapsed time between the first and last frames is one tick shorter. Each output sees only the current and earlier frames.

| Training objective and history | Mean AP | AP at 1.5 s | Normal clips flagged at 80% early recall |
|---|---:|---:|---:|
| Binary cross-entropy, 1 s | 0.7065 | 0.6903 | 319 |
| Binary cross-entropy, 2 s | 0.7050 | 0.6915 | 316 |
| Binary cross-entropy, 4 s | 0.7140 | 0.7035 | 310 |
| Time-weighted, 2 s | 0.7009 | 0.6849 | 309 |
| Time-weighted with smoothing, 2 s | 0.7011 | 0.6851 | 308 |

For each positive output we multiplied the loss by exp(−seconds to event / 2), including the time between the cutoff and the event. Normal outputs kept weight 1. Smoothing added 0.1 times the mean squared change in consecutive sigmoid scores. Longer context led this comparison. The time weighting reduced false positives at the selected operating point while lowering AP across the full ranking. We kept plain cross-entropy as the reference. These small single-seed differences could change with a longer training schedule.

### Did optical flow or tuning the encoder help?

**Answer.** Adding the existing flow features to a regularized last-frame probe raised mean AP from 0.6884 to 0.6926. In a separate controlled comparison, tuning only ResNet-18’s final residual block raised mean AP from 0.6919 to 0.7050. Both arms used the same last-frame feature maps, initialized head, batches and fixed batch-normalization statistics. Caching the earlier layers let us run this comparison on the Mac without repeatedly decoding the training videos.

### Why use two frozen video encoders?

**Answer.** We wanted to measure whether pretrained video features added predictive information beyond the DINOv2 scene and patch changes. We used [VideoMAE Base](https://huggingface.co/MCG-NJU/videomae-base-finetuned-kinetics) with 16 frames at 224 pixels and the encoder of [V-JEPA 2 ViT-L](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256) with eight frames at 256 pixels. Both grids span the last 1.875 seconds ending at the prediction cutoff. We preserved aspect ratio with padding, used half precision on MPS and averaged the output tokens. Both models used the same fold-local scaler and regularized logistic classifier. The different input resolutions and frame counts limit architectural comparisons.

We chose frozen encoders to fit local memory and keep the supervised comparison consistent across 900 fitting sources per fold. Full transformer fine-tuning and an attentive probe would change the training budget. We make no claim to reproduce a published challenge result. The [encoder loader](src/dashcam_anticipation/foundation.py) pins and verifies the pretrained files.

### Did a small student learn from the larger teachers?

**Answer.** Yes, with a sizable gap left. The student consumes the final ResNet embedding and the mean over eight frames at 4 Hz. It learned from equal parts hard labels and teacher probabilities. For each outer fit, teachers trained on two of the three fitting folds and scored the third in rotation. This kept each student target independent of its own label in the teacher fit. The hard-label student achieved 0.7001 mean AP. VideoMAE supervision raised this to 0.7176 and V-JEPA 2 supervision to 0.7132. Neither reached the respective teacher’s 0.7461 or 0.8155. We kept the larger model for offline analysis.

## 16. Which model should we use?

### Why change the recommendation from the DINOv2 ensemble?

**Answer.** V-JEPA 2 plus DINOv2 led the [56 development configurations and checkpoints](docs/results.md). Its mean AP exceeded the previous ensemble in each outer fold. We concatenate the frozen temporal embedding and DINOv2 features before standardization and logistic regression. At a pooled development cutoff matching 480 of 600 events at 1.5 seconds, the combined model flagged 220 normal midpoints, compared with 252 for the old ensemble. V-JEPA 2 alone ranked slightly better at 1.5 seconds and remains a useful single-encoder alternative. We chose the combined model for overall ranking and fewer false positives at matched recall.

| Model | AP at 0.5 s | AP at 1 s | AP at 1.5 s | Mean AP |
|---|---:|---:|---:|---:|
| DINOv2 ensemble | 0.8112 | 0.7856 | 0.7607 | 0.7858 |
| VideoMAE + DINOv2 | 0.8043 | 0.7780 | 0.7546 | 0.7789 |
| V-JEPA 2 | 0.8251 | 0.8199 | 0.8016 | 0.8155 |
| V-JEPA 2 + DINOv2 | 0.8424 | 0.8246 | 0.7980 | 0.8217 |

### How did we estimate errors when the cutoff must be chosen in advance?

**Answer.** We selected a cutoff separately within each outer training set using cross-fitted scores. The recall policy targets 80% of positives at 1.5 seconds. The stricter policy uses the 95th percentile of normal midpoint scores. The metrics below pool the outer validation predictions after applying those locked cutoffs.

| Fusion policy at 1.5 s | Correct alerts | Misses | False positives | True negatives | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Recall target | 475 | 125 | 217 | 383 | 71.5% | 68.6% | 79.2% | 73.5% |
| Stricter | 193 | 407 | 31 | 569 | 63.5% | 86.2% | 32.2% | 46.8% |

The [final refit](src/dashcam_anticipation/fusion.py) uses all 1,200 development videos and cutoffs of 0.3953 and 0.8182 estimated from development out-of-fold scores. These scores have no calibrated interpretation as crash probabilities. Fold 4 was already used in the original ResNet evaluation. We left it out and need fresh labeled drives for an independent test of this selection.

## 17. What happened when we replayed full recordings?

### Why do the results differ from a single prediction per clip?

**Answer.** The [replay study](src/dashcam_anticipation/alerts.py) used the earlier DINOv2 ensemble. We randomly sampled 20 events and 20 normal recordings per development fold with seed 42 and used each source’s out-of-fold model. Each scoring window ended strictly before the event or the end of the normal video. We confirmed a warning on the third consecutive high reading at 4 Hz, including the half-second confirmation delay. Three low readings rearmed the detector. A new warning in the final 3.5 seconds counted as a detection. An earlier warning that persisted into that interval did not count again. This rule can miss persistent high scores. A normal video has many chances to generate a false alert.

| DINOv2 rule | Events caught / 80 | Misses | Caught ≥1.5 s early | Mean lead when caught | Premature episodes | Normal videos flagged / 80 | False episodes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Recall target | 27 | 53 | 18 | 1.79 s | 123 | 73 | 245 |
| Stricter | 18 | 62 | 10 | 1.66 s | 69 | 25 | 57 |

We introduced the stricter rule after inspecting the first replay. Its cutoff uses only cross-fitted training negatives. The comparison remains exploratory because we evaluated both rules on the same recordings. The 0.814 hours of curated normal video cannot establish a real-world false-alert rate. Median warm processing time was 4.91 seconds per recording on MPS, with 4.34 seconds of scored footage per wall second in aggregate. This covers decoding and DINOv2 inference under concurrent load. It excludes loading weights and does not establish per-frame latency.

### What did we ship and what remains unverified?

**Answer.** The local player opens out-of-fold DINOv2 examples and accepts an MP4 for either the faster DINOv2 pipeline or the higher-ranking fusion model. It supports synchronized scores, threshold switching, alert jumps and JSON export. Fusion uses the same frame grids as training. We verified both upload paths on MPS. The 160-recording study covers DINOv2 only. Before considering any use while driving, the combined model would need independent continuous replay, a frozen operating rule, representative exposure across lighting and weather, and measured latency on the intended hardware. The project ends at offline research.

### Can we check the selected model on labeled recordings without reusing training clips?

**Answer.** Yes. The fusion fit now saves a separate bundle for each outer fold. Each includes the validation fold, reserved fold, source assignments and both thresholds learned inside the training folds. Replay verifies those assignments, starts at 2 seconds, scores every quarter second and stops before the annotated event. The player continues to use the all-development refit for new uploads.

We ran an MPS integration check with one event and one normal recording per development fold. The recall-targeted rule caught one of four events and flagged four of four normal videos. The stricter rule caught one of four and flagged one of four. These eight clips verify both scoring paths and expose failures. The sample is too small to compare reliability with the 160-recording DINOv2 study. The [audit](scripts/audit.py) checks both cohorts separately, including every timestamp, alert and summary count.

## 18. What changed when we optimized accuracy?

**Answer.** The [accuracy decision log](decision.md) records the 46 configurations, four threshold rules, two frozen finalists and paired results on the reused fold. The accuracy-first classifier reduced false alarms while missing more events. Neither gain was conclusive, so we kept the original player default. The new models remain available through the replay command.

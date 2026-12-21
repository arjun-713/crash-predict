# Accuracy experiments

This log continues the [original model decisions](decision_reasons.md). The goal is at least 95% accuracy **1.5 seconds before an event** on balanced, unseen sources. The unit is a single video at a single horizon. A positive is a collision or near miss. False alerts and misses both count as errors. AP measures ranking and cannot substitute for accuracy.

## What did we know before this round?

The previous V-JEPA 2 + DINOv2 classifier had 71.50% development accuracy, 79.17% recall and 0.8217 mean AP. Its final refit, at a previously fixed cutoff of 0.3953285003561049, scored 226/300 (75.33%) on fold 4. It caught 123 of 150 events and flagged 47 of 150 normal clips. A 95% score there would require at least 285 correct decisions, or 59 fewer errors. That holdout has already been seen in prior reporting. Fresh drives are needed for independent confirmation.

## How will we prevent an artificially high result?

Keep all 1,200 development videos and the existing four source folds. Within each outer fit, rotate the three remaining folds to choose thresholds from predictions on sources excluded from model fitting. Fit scalers on fitting sources only. Report one prediction per outer source at each lead time. Reuse the midpoint for normal clips. No filenames, durations, event timestamps, scores from after the cutoff, or horizon labels enter a prediction. The training objective may use the horizon to weight examples. No oversampling of easy examples, dropping difficult clips, or adapting to test results.

Compare every recipe at the historical 80% recall target, at 0.5, with the highest inner accuracy and with the highest inner accuracy subject to at least 80% inner recall. A tie favors higher recall and then the highest cutoff. Evaluate the selection procedure itself by choosing among recipes using only inner scores. Select the final recipe on development predictions and freeze before a single follow-up check on the reused holdout. Require 80% development recall for the recommended cutoff. Report unconstrained alternatives separately. No change to the default player based solely on development gains.

## Why change the input?

The old model compresses eight frames spanning 1.875 seconds into a single mean vector. Repeating the same setup over 3.75 seconds keeps frame count and resolution fixed and trades temporal density for more history. Also retain four time slices and twelve spatial regions per slice so an approaching car can affect the score even if most of the image stays unchanged. The outer two token rows at each edge are omitted from these regional summaries to reduce padding. The full-frame mean retains every token. Use the last available frame at each requested time, repeating the first frame when history is short.

## Which comparisons did we commit to before evaluating the holdout?

The first 13 configurations use the cached short window. Compare the existing model with L2 penalties of 200, 5,000 and 20,000 around the original 1,000. Test early-only fitting and weighting the three horizons 0.5, 0.5 and 2 so the 1.5-second rows contribute four times as much per row. Check unit-length features, temporal features alone, adding VideoMAE, retaining only the DINOv2 motion block and a nonlinear RBF support vector machine. The sigmoid of the SVM margin lets us average scores. It is uncalibrated.

The next 12 variants replace the short window or combine it with the longer window. Compare global, road-region, most recent, center, change and regional variation features. Test stronger regularization, early weighting and an RBF classifier on the combined representation. Compare a 64-unit neural head with uniform versus learned pooling over 48 local features. Each uses six epochs, dropout 0.35, AdamW at 0.0005 and equal averaging over seeds 42, 142 and 242. Test four equal-weight blends across kernel types, durations and pooling methods. No model selection on fold 4.

The initial short-window trials showed that a fixed 0.5 cutoff gained accuracy at a cost in recall. To measure the trade-off, freeze **two** finalists before the follow-up check. In each case pick the best attainable 1.5-second accuracy on pooled out-of-fold development predictions, breaking recipe ties by early AP. One search requires at least 80% recall on those predictions. The other optimizes accuracy without a recall floor. Use the same procedure inside each outer fold to quantify selection variability. These are separate objectives. The accuracy-only model is an experiment, and its threshold cannot qualify as a safety guarantee. Evaluate both in one pass with the old model as a control. Stop after that comparison to avoid tuning against the holdout.

## Why run another development round?

In the first pass, using both time spans without DINOv2 reached 75.00% accuracy at the inner accuracy cutoff. Weighting early decisions with both spans and DINOv2 reached 73.75% accuracy and 82.17% recall under the recall constraint. The road-region features also improved AP. These observations motivated one focused expansion before freezing the two finalists. No extra test pass is needed.

We vary regularization, row normalization and early weighting on two-span inputs. We test the road region without the scene encoder, then apply the same interventions with the scene encoder. Finally we test early weighting with recent, center and variation features, and three equal-weight blends. The expanded list is exploratory because earlier development results shaped it. The nested score includes selection from the final list, but it cannot undo those researcher decisions. We stop expanding the list after this round to avoid selecting increasingly small differences on the same footage.

## What did the development results show?

At 1.5 seconds the original recall-targeted threshold reached 71.50% accuracy and 79.17% recall. A fixed 0.5 cutoff raised accuracy to 73.33% while cutting recall to 74.17%. Selecting solely for accuracy on inner folds gave 72.17% accuracy and 74.33% recall. A cutoff change alone did little to separate events from normal driving.

Combining the two histories was more useful. The short-window temporal classifier scored 71.00% accuracy at the historical recall rule. The long-window version reached 69.92%. Their combined representation reached 72.00%, and adding the scene features reached 73.25%. The early-weighted version reached 73.67%. The learned attention head raised mean AP from 0.8310 to 0.8388 relative to uniform pooling, with identical 72.92% accuracy at the historical recall rule. The strongest ranking result came from averaging the attention and two-span scene models, at 0.8389 mean AP. We did not use that metric to choose the accuracy finalists.

### How did we choose the final two models?

Using all development out-of-fold scores, the accuracy-only search selected `spans_early`. It concatenates the two mean V-JEPA 2 vectors, weights early training rows four times as much as each later row and fits regularized logistic regression. Its frozen cutoff is 0.5843901038169861. The recall-constrained search selected `early_blend` at 0.43910123339874707. It equally averages four early-weighted classifiers using the short embedding and DINOv2 plus the long global mean, final regional time slice, road-region mean or lower central regions respectively. The original control uses the saved fusion classifier at 0.3953285003561049.

The classifier fits and both model selections excluded the 300 holdout videos. The [evaluation script](scripts/evaluate_tuned.py) records model hashes and thresholds before extracting the holdout inputs. It compares the original predictions and both finalists on the same videos. A correct classification of a normal video means the midpoint fell below threshold. Continuous driving warnings have a separate protocol.

### What if a different development fold had been held out?

When the entire recipe and cutoff search ran inside each training split, the preferred recipes changed from fold to fold. This makes small apparent differences between individual configurations uncertain.

| Search | Selected recipes by outer fold, 0 through 3 | Accuracy | Recall | Precision | F1 | False alarms | Misses |
|---|---|---:|---:|---:|---:|---:|---:|
| Accuracy only | spread_early, spans_early, spans_weak, change | 74.17% | 71.67% | 75.44% | 73.50% | 140 | 170 |
| Recall constrained | center, region_attention, road_video, early_blend | 72.33% | 81.83% | 68.77% | 74.73% | 223 | 109 |

The following table instead fixes each recipe and estimates its cutoffs inside each training split. This distinction explains why a selected row can outperform the end-to-end selection procedure. The fixed-cutoff column uses 0.5, and the target column uses the historical highest cutoff reaching 80% recall. The other two accuracy columns optimize inner accuracy with or without the recall constraint. Recall and accuracy are percentages at 1.5 seconds. Mean AP averages three lead times and four folds. All 46 rows use the same 1,200 videos. The 184 model and cutoff combinations are correlated.

Here video means the short V-JEPA 2 window, long is the longer window, scene includes DINOv2 spatial and motion features, and motion keeps just the change features. Road, late, center, change and spread refer to regional summaries of the longer window. The final number is the L2 penalty, or C for SVMs.

| Recipe | Inputs and change | Mean AP | Fixed acc. | Target acc. | Max acc. | Recall at max | Constrained acc. | Recall constrained |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `original` | video + scene · L2 1000 | 0.8217 | 73.33 | 71.50 | 72.17 | 74.33 | 71.17 | 80.17 |
| `weak_l2` | video + scene · L2 200 | 0.8179 | 72.58 | 71.50 | 71.92 | 70.00 | 71.25 | 79.50 |
| `strong_l2` | video + scene · L2 5000 | 0.8088 | 70.67 | 70.83 | 70.33 | 70.50 | 70.33 | 81.17 |
| `extra_l2` | video + scene · L2 20000 | 0.7795 | 69.75 | 68.58 | 69.50 | 72.50 | 68.42 | 81.00 |
| `early_only` | video + scene · early only 1000 | 0.8037 | 73.00 | 71.50 | 71.08 | 72.50 | 70.92 | 80.67 |
| `early_weight` | video + scene · early emphasis 1000 | 0.8191 | 72.83 | 71.92 | 72.42 | 71.33 | 72.08 | 80.17 |
| `unit_length` | video + scene · unit length 1000 | 0.8229 | 73.08 | 72.00 | 72.25 | 70.33 | 71.75 | 79.50 |
| `temporal` | video · L2 1000 | 0.8155 | 72.08 | 71.00 | 71.92 | 72.50 | 70.50 | 80.50 |
| `temporal_l2` | video · L2 5000 | 0.7844 | 70.17 | 68.83 | 69.67 | 70.50 | 68.42 | 80.83 |
| `two_video` | video + mae · L2 1000 | 0.8083 | 72.83 | 71.00 | 72.00 | 72.67 | 71.25 | 81.67 |
| `three_encoders` | video + scene + mae · L2 1000 | 0.8157 | 72.83 | 71.92 | 73.00 | 71.50 | 71.67 | 81.00 |
| `motion` | video + motion · L2 1000 | 0.8174 | 73.33 | 71.67 | 72.58 | 71.50 | 71.08 | 81.83 |
| `rbf` | video + scene · RBF SVM 1 | 0.8115 | 71.92 | 71.17 | 71.08 | 68.50 | 70.00 | 80.33 |
| `long_only` | long · L2 1000 | 0.7883 | 71.50 | 69.92 | 71.33 | 70.50 | 69.50 | 80.83 |
| `long_scene` | long + scene · L2 1000 | 0.8029 | 71.25 | 70.58 | 71.50 | 69.83 | 70.50 | 80.17 |
| `two_spans` | video + long · L2 1000 | 0.8244 | 74.17 | 72.00 | 75.00 | 73.83 | 72.42 | 80.83 |
| `both_scene` | video + scene + long · L2 1000 | 0.8289 | 73.50 | 73.25 | 72.92 | 69.33 | 73.08 | 81.67 |
| `both_l2` | video + scene + long · L2 5000 | 0.8165 | 71.75 | 72.00 | 71.58 | 70.33 | 71.58 | 80.83 |
| `both_early` | video + scene + long · early emphasis 1000 | 0.8252 | 73.83 | 73.67 | 73.33 | 68.00 | 73.75 | 82.17 |
| `road` | video + scene + road · L2 1000 | 0.8317 | 73.42 | 73.83 | 73.17 | 69.50 | 73.67 | 81.50 |
| `recent` | video + scene + late · L2 1000 | 0.8324 | 73.08 | 72.50 | 72.92 | 75.00 | 72.33 | 80.17 |
| `center` | video + scene + center · L2 1000 | 0.8298 | 74.25 | 73.42 | 73.00 | 71.67 | 73.00 | 80.83 |
| `change` | video + scene + long + change · L2 1000 | 0.8282 | 73.08 | 72.50 | 72.33 | 71.50 | 71.67 | 80.50 |
| `spread` | video + scene + long + spread · L2 1000 | 0.8326 | 74.00 | 72.83 | 73.75 | 68.00 | 72.83 | 80.50 |
| `long_rbf` | video + scene + long · RBF SVM 1 | 0.8149 | 72.08 | 70.83 | 72.58 | 70.00 | 69.58 | 80.33 |
| `spans_weak` | video + long · L2 300 | 0.8290 | 73.92 | 72.92 | 74.42 | 71.83 | 72.75 | 80.50 |
| `spans_strong` | video + long · L2 2500 | 0.8146 | 72.67 | 71.25 | 72.67 | 75.00 | 71.17 | 80.67 |
| `spans_unit` | video + long · unit length 1000 | 0.8221 | 74.50 | 72.50 | 74.50 | 72.17 | 72.33 | 80.33 |
| `spans_early` | video + long · early emphasis 1000 | 0.8219 | 74.00 | 72.75 | 75.08 | 71.17 | 72.92 | 81.33 |
| `road_video` | video + road · L2 1000 | 0.8270 | 74.17 | 72.50 | 74.92 | 74.17 | 72.42 | 80.33 |
| `road_weak` | video + scene + road · L2 300 | 0.8310 | 74.33 | 73.33 | 73.42 | 67.00 | 73.08 | 82.33 |
| `road_strong` | video + scene + road · L2 2500 | 0.8256 | 72.42 | 72.75 | 72.00 | 68.50 | 72.42 | 81.50 |
| `road_unit` | video + scene + road · unit length 1000 | 0.8307 | 73.67 | 72.92 | 73.83 | 73.50 | 72.83 | 81.00 |
| `road_early` | video + scene + road · early emphasis 1000 | 0.8282 | 73.75 | 73.83 | 74.08 | 70.67 | 73.67 | 82.33 |
| `recent_early` | video + scene + late · early emphasis 1000 | 0.8284 | 74.17 | 73.50 | 73.00 | 70.00 | 73.25 | 81.00 |
| `center_early` | video + scene + center · early emphasis 1000 | 0.8263 | 74.50 | 72.83 | 74.58 | 73.33 | 72.17 | 81.50 |
| `spread_early` | video + scene + long + spread · early emphasis 1000 | 0.8312 | 75.00 | 73.75 | 74.50 | 73.17 | 73.33 | 82.83 |
| `region_mean` | Short + scene + uniform pooling | 0.8310 | 72.17 | 72.92 | 72.25 | 70.50 | 72.50 | 82.00 |
| `region_attention` | Short + scene + attention | 0.8388 | 73.83 | 72.92 | 73.33 | 74.00 | 73.08 | 81.17 |
| `spans_blend` | Mean of two_spans, spans_early, spans_unit | 0.8250 | 74.58 | 72.25 | 74.42 | 71.33 | 72.25 | 80.67 |
| `road_blend` | Mean of road_unit, road_early, region_attention | 0.8384 | 74.92 | 73.33 | 74.08 | 73.50 | 73.00 | 81.50 |
| `early_blend` | Mean of both_early, recent_early, road_early, center_early | 0.8287 | 74.17 | 73.75 | 74.33 | 71.50 | 73.75 | 82.50 |
| `kernel_blend` | Mean of rbf, original | 0.8240 | 72.83 | 72.25 | 72.08 | 74.83 | 72.25 | 79.67 |
| `duration_blend` | Mean of original, long_scene | 0.8155 | 71.92 | 71.58 | 72.42 | 73.33 | 71.17 | 81.00 |
| `regional_blend` | Mean of region_attention, both_scene | 0.8389 | 74.25 | 73.08 | 73.50 | 74.83 | 72.92 | 80.00 |
| `multi_blend` | Mean of rbf, both_scene, region_attention, early_weight | 0.8351 | 74.17 | 72.83 | 73.00 | 72.67 | 72.58 | 80.00 |

### Are some decisions required before the annotated alert?

On the development positives, 321 of 600 cutoffs at 1.5 seconds came before the annotated time for driver intervention, while 279 came at or after it. We checked these labels only for error analysis. We kept both groups in every evaluation.

| Fixed recipe with inner cutoff | Events detected before annotated alert | Events detected at or after annotated alert |
|---|---:|---:|
| Original, recall target | 244 / 321 | 231 / 279 |
| Two spans, accuracy only | 218 / 321 | 209 / 279 |
| Four classifiers, recall constrained | 258 / 321 | 237 / 279 |

The accuracy-only recipe missed more positives in both groups. The intervention time reflects human judgment. It cannot establish that earlier prediction is impossible. We did not shift the evaluation closer to the event to inflate the number of correct decisions.

### What is saved and how can the experiment be repeated?

Run the [accuracy workflow](README.md#accuracy-study) after the main benchmark. The [feature extractor](src/dashcam_anticipation/context.py) preserves the pre-event endpoint. The [selection code](src/dashcam_anticipation/tuning.py) uses six pair fits and four triple fits per configuration, reusing a pair only to score the two folds it excluded. The [neural comparison](src/dashcam_anticipation/regional.py) uses three initializations for each fit. The logistic and SVM heads use CPU. Video feature extraction and the neural heads use MPS on this Mac. The RBF comparison uses a vectorized kernel matrix for speed. We checked its margins against a direct SVM on a small test problem. The [tests](tests/test_tuning.py) also check the temporal grids, source isolation, tied thresholds and regional pooling.

The original study is preserved separately. The new joblib files are local research artifacts. The replay command accepts either one for new videos. It uses complete history for each tick, with the first score at 3.75 seconds for both selected models. Local playback does not constitute a study of false warnings per hour.

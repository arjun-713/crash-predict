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

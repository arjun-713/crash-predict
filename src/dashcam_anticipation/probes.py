"""Compare frozen DINOv2 features with fold-local preprocessing and alert calibration."""

import json
from functools import partial

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .evaluation import benchmark_cache, classification_metrics, early_threshold, write_json


def calibrate_inner(features, targets, horizons, folds, train, make_model):
    """Estimate the operating point without accessing the outer validation labels."""
    available = np.unique(folds[train])
    if len(available) < 2:
        raise ValueError("Calibration needs at least two inner training folds")
    scores = np.full(len(targets), np.nan)
    for inner in available:
        fit = train & (folds != inner)
        evaluate = train & (folds == inner) & (horizons == 1500)
        model = make_model().fit(features[fit], targets[fit])
        scores[evaluate] = model.predict_proba(features[evaluate])[:, 1]
    return early_threshold(targets[train], horizons[train], scores[train])


MODES = ("dino_spatial", "dino_motion", "dino_fusion", "dino_ensemble")
SPATIAL_DIM = 768


def motion_features(changes):
    """Summarize three consecutive patch-change maps on a 4 by 7 grid."""
    cells = changes.reshape(len(changes), 3, 4, 4, 7, 4).mean((3, 5)).reshape(len(changes), 3, 28)
    first, last = cells[:, 0], cells[:, -1]
    log_change = np.log(0.001 + last) - np.log(0.001 + first)

    def quantiles(values):
        q = np.quantile(values, [0.1, 0.5, 0.9], axis=tuple(range(2, values.ndim)))
        return q.transpose(1, 0, 2).reshape(len(values), -1)

    return np.hstack(
        [
            cells.mean(1),
            last,
            last - first,
            cells.std(1),
            changes.mean((2, 3)),
            changes.std((2, 3)),
            quantiles(changes),
            quantiles(cells),
            log_change,
        ]
    )


def feature_matrix(cache):
    return np.hstack(
        [cache["patch"][:, -1], cache["center"][:, -1], motion_features(cache["changes"])]
    )


def spatial_only(x):
    return x[:, :SPATIAL_DIM]


def motion_only(x):
    return x[:, SPATIAL_DIM:]


def classifier(mode):
    # Scikit-learn 1.10 renamed inverse regularization C to regularization alpha.
    strength = {"alpha": 1000.0} if "alpha" in LogisticRegression().get_params() else {"C": 0.001}
    linear = make_pipeline(StandardScaler(), LogisticRegression(**strength, max_iter=300))
    trees = make_pipeline(
        FunctionTransformer(motion_only),
        HistGradientBoostingClassifier(
            learning_rate=0.07,
            max_iter=100,
            max_leaf_nodes=7,
            l2_regularization=5,
            early_stopping=False,
            random_state=42,
        ),
    )
    if mode == "dino_spatial":
        return make_pipeline(FunctionTransformer(spatial_only), linear)
    if mode == "dino_motion":
        return trees
    if mode == "dino_fusion":
        return linear
    if mode == "dino_ensemble":
        return VotingClassifier(
            [("fusion", linear), ("motion", trees)], voting="soft", weights=[7, 3]
        )
    raise ValueError(f"Unknown DINOv2 mode {mode}")


def benchmark_dino(args):
    if args.holdout is None:
        raise ValueError("Reserve a fold with --holdout for the DINOv2 development benchmark")
    modes = (args.mode,) if args.mode else MODES
    if not set(modes) <= set(MODES):
        raise ValueError(f"Mode must be one of {', '.join(MODES)}")
    if args.refit and (args.fold is not None or args.refit not in modes):
        raise ValueError("Refitting requires all development folds and a benchmarked mode")
    manifest = json.loads(args.splits.read_text())
    settings = {"threshold_target_recall": 0.8, "threshold_horizon_ms": 1500}
    results = {mode: {} for mode in modes}
    saved = {}

    def get_scorer(cache, targets):
        folds = np.array([manifest["folds"][key] for key in cache["ids"]])
        if np.any(folds == args.holdout):
            raise ValueError("Expected a development-only DINOv2 cache")
        horizons = cache["horizons"]
        features = feature_matrix(cache)
        settings["encoder_sha256"] = str(cache["weights"].item())
        saved.update(features=features, targets=targets, horizons=horizons, folds=folds)

        def score(fold, train, validation):
            for mode in modes:
                args.events.emit(
                    "model",
                    "Training classifier and inner calibration models",
                    model=mode,
                    fold=fold,
                    device="cpu",
                    train_windows=int(train.sum()),
                    val_windows=int(validation.sum()),
                )
                threshold = calibrate_inner(
                    features, targets, horizons, folds, train, partial(classifier, mode)
                )
                model = classifier(mode).fit(features[train], targets[train])
                scores = model.predict_proba(features[validation])[:, 1]
                results[mode][fold] = (threshold, scores)
                joblib.dump(
                    {"model": model, "mode": mode, "threshold": threshold, **settings},
                    args.output / f"fold{fold}-{mode}.joblib",
                )
                yield mode, scores

        return score

    benchmark_cache(args, ("patch", "center", "changes", "weights"), modes, get_scorer, settings)
    report = {}
    for mode, folds_scored in results.items():
        scores = np.concatenate([pair[1] for pair in folds_scored.values()])
        indices = np.concatenate([np.flatnonzero(saved["folds"] == f) for f in folds_scored])
        thresholds = {f: pair[0] for f, pair in folds_scored.items()}
        cutoffs = np.array([thresholds[f] for f in saved["folds"][indices]])
        y, h = saved["targets"][indices], saved["horizons"][indices]
        report[mode] = {
            "thresholds_by_outer_fold": thresholds,
            "pooled_outer_metrics": classification_metrics(y, h, scores, cutoffs),
        }
        if args.refit == mode:
            threshold = early_threshold(y, h, scores)
            args.events.emit("activity", "Refitting selected model on all development videos")
            model = classifier(mode).fit(saved["features"], saved["targets"])
            joblib.dump(
                {"model": model, "mode": mode, "threshold": threshold, **settings},
                args.output / f"development-{mode}.joblib",
            )
            report[mode]["refit_threshold"] = threshold
    write_json(args.output / "inner-calibration.json", report)

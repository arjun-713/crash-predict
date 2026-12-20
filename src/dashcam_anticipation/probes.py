"""Compare frozen DINOv2 features with fold-local preprocessing and alert calibration."""

import json
from dataclasses import dataclass

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .evaluation import benchmark_cache, classification_metrics, early_threshold, write_json
from .geometry import ROAD_MODES, agent_features, read_tracks, road_features


def calibrate_inner(features, targets, horizons, folds, train, fit_model):
    """Estimate the operating point without accessing the outer validation labels."""
    available = np.unique(folds[train])
    if len(available) < 2:
        raise ValueError("Calibration needs at least two inner training folds")
    scores = np.full(len(targets), np.nan)
    for inner in available:
        fit = train & (folds != inner)
        evaluate = train & (folds == inner) & (horizons == 1500)
        model = fit_model(fit)
        scores[evaluate] = model.predict_proba(features[evaluate])[:, 1]
    return early_threshold(targets[train], horizons[train], scores[train])


MODES = ("dino_spatial", "dino_motion", "dino_fusion", "dino_ensemble")
MINING = ("dino_diverse", "dino_hard")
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
    if mode in ("dino_fusion", "boxes_only", "geometry_only"):
        return linear
    if mode in ("dino_ensemble", "dino_boxes", "dino_geometry", *MINING):
        return VotingClassifier(
            [("fusion", linear), ("motion", trees)], voting="soft", weights=[7, 3]
        )
    raise ValueError(f"Unknown DINOv2 mode {mode}")


@dataclass
class NegativePool:
    ids: np.ndarray
    features: np.ndarray
    endpoints: np.ndarray

    @classmethod
    def load(cls, path, reference):
        with np.load(path, allow_pickle=False) as extra:
            ids = extra["ids"]
            keys, counts = np.unique(ids, return_counts=True)
            expected = np.unique(reference["ids"][reference["targets"] == 0])
            if (
                not np.array_equal(keys, expected)
                or not np.all(counts == 4)
                or np.any(extra["targets"] != 0)
                or np.any(extra["horizons"] != 0)
                or extra["weights"].item() != reference["weights"].item()
            ):
                raise ValueError(
                    "Expected four extra windows per development negative from the same encoder"
                )
            order = np.lexsort((extra["endpoints"], ids))
            ends = extra["endpoints"][order].reshape(-1, 4)
            if not np.all(np.diff(ends, axis=1) > 0):
                raise ValueError("Repeated or invalid mining endpoint")
            return cls(keys, feature_matrix(extra)[order].reshape(len(keys), 4, -1), ends)

    def select(self, training_ids, ranker=None):
        # Filter *before* scoring, including during every inner calibration fit.
        eligible = np.isin(self.ids, training_ids)
        x = self.features[eligible]
        if ranker is None:
            chosen = np.tile([0, 3], (len(x), 1))
        else:
            scores = ranker.predict_proba(x.reshape(-1, x.shape[-1]))[:, 1].reshape(-1, 4)
            chosen = np.argsort(-scores, axis=1, kind="stable")[:, :2]
        at = np.arange(len(x))[:, None], chosen
        return x[at].reshape(-1, x.shape[-1]), self.ids[eligible], self.endpoints[eligible][at]


def benchmark_dino(args):
    if args.holdout is None:
        raise ValueError("Reserve a fold with --holdout for the DINOv2 development benchmark")
    extra = getattr(args, "extra_negatives", None)
    track_path = getattr(args, "tracks", None)
    if extra and track_path:
        raise ValueError("Use tracking and negative mining in separate experiments")
    available = ROAD_MODES if track_path else MINING if extra else MODES
    modes = (args.mode,) if args.mode else available
    if not set(modes) <= set(available):
        raise ValueError(f"Mode must be one of {', '.join(available)}")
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
        ids = cache["ids"]
        pool = NegativePool.load(extra, cache) if extra else None

        def fit_model(mode, mask, fold=None):
            x, y = matrices.get(mode, features)[mask], targets[mask]
            if pool is not None:
                seed = classifier("dino_ensemble").fit(x, y) if mode == "dino_hard" else None
                selected, sources, ends = pool.select(ids[mask], seed)
                # Replace only the two duplicate copies of each midpoint. Keep equal source weight.
                keep = (targets == 1) | (horizons == 1500)
                if len(selected) != int((mask & ~keep).sum()):
                    raise ValueError("Missing training negatives or repeated source windows")
                x = np.vstack([features[mask & keep], selected])
                y = np.concatenate([targets[mask & keep], np.zeros(len(selected), dtype=y.dtype)])
                if fold is not None:
                    args.events.emit(
                        "mining",
                        "Selected normal driving windows",
                        fold=fold,
                        model=mode,
                        source=str(sources[0]),
                        endpoint_s=float(ends[0, 0]),
                        candidates=4 * len(sources),
                        selected=len(selected),
                    )
                    write_json(
                        args.output / f"fold{fold}-{mode}-windows.json",
                        dict(zip(sources.tolist(), ends.tolist(), strict=True)),
                    )
            return classifier(mode).fit(x, y)

        matrices = {}
        if track_path:
            args.events.emit("activity", "Deriving relative movement and expansion")
            agents = agent_features(read_tracks(track_path, cache))
            matrices = {key: road_features(key, features, agents) for key in modes}
        saved.update(fit=fit_model, targets=targets, horizons=horizons, folds=folds)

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

                def fit_inner(mask, current=mode, outer=fold):
                    args.events.emit(
                        "calibration",
                        "Fitting inner training split",
                        model=current,
                        fold=outer,
                        train_windows=int(mask.sum()),
                        val_windows=int((train & ~mask).sum()),
                    )
                    return fit_model(current, mask)

                matrix = matrices.get(mode, features)
                threshold = calibrate_inner(matrix, targets, horizons, folds, train, fit_inner)
                model = fit_model(mode, train, fold)
                scores = model.predict_proba(matrix[validation])[:, 1]
                results[mode][fold] = (threshold, scores)
                counts = classification_metrics(
                    targets[validation], horizons[validation], scores, threshold
                )
                args.events.emit(
                    "threshold",
                    "Checked early alerts",
                    model=mode,
                    fold=fold,
                    threshold=threshold,
                    classification=counts["1500"],
                )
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
            model = saved["fit"](mode, np.ones(len(saved["targets"]), dtype=bool))
            joblib.dump(
                {"model": model, "mode": mode, "threshold": threshold, **settings},
                args.output / f"development-{mode}.joblib",
            )
            report[mode]["refit_threshold"] = threshold
    write_json(args.output / "inner-calibration.json", report)

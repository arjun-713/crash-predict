"""Source-disjoint tuning for the 1.5-second decision, with a fixed operating policy."""

import json
from itertools import combinations

import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.svm import SVC

from .evaluation import classification_metrics, early_threshold, horizon_metrics
from .probes import classifier, feature_matrix

POLICIES = ("recall80", "fixed", "accuracy", "guarded")


def choose_cut(y, scores, min_recall=0.0):
    """Search attainable inclusive thresholds, grouping tied scores together."""
    if (
        set(y) != {0, 1}
        or len(scores) != len(y)
        or not np.isfinite(scores).all()
        or not 0 <= min_recall <= 1
    ):
        raise ValueError("Expected both classes, finite scores and a valid recall target")
    order = np.argsort(-scores, kind="stable")
    ranked = scores[order]
    end = np.r_[ranked[1:] != ranked[:-1], True]
    tp = np.cumsum(y[order])[end]
    tn = (y == 0).sum() - np.cumsum(1 - y[order])[end]
    valid = tp >= min_recall * y.sum()
    quality = np.where(valid, tp + tn, -1)
    top = np.flatnonzero(quality == quality.max())
    return float(ranked[end][top[tp[top].argmax()]])


def thresholds(y, h, scores):
    ix = h == 1500
    return {
        "recall80": early_threshold(y, h, scores),
        "fixed": 0.5,
        "accuracy": choose_cut(y[ix], scores[ix]),
        "guarded": choose_cut(y[ix], scores[ix], 0.8),
    }


def validate(cache, folds):
    ids, h, y = (cache[k] for k in ("ids", "horizons", "targets"))
    expected = {s for s, f in folds.items() if f != 4}
    if (
        set(ids) != expected
        or len(ids) != 3 * len(expected)
        or len(set(zip(ids, h, strict=True))) != len(ids)
        or set(h) != {500, 1000, 1500}
        or set(y) != {0, 1}
    ):
        raise ValueError("Expected one window per development source and horizon")
    if not np.all(np.isfinite(cache["endpoints"])):
        raise ValueError("Invalid endpoints")
    return np.array([folds[s] for s in ids])


def load_inputs(root, context=False):
    from .dino import WEIGHTS_SHA256
    from .foundation import BACKBONES

    folds = json.loads((root / "folds.json").read_text())["folds"]
    with np.load(root / "vjepa2.npz", allow_pickle=False) as v:
        groups = validate(v, folds)
        if v["weights"].item() != BACKBONES["vjepa2"][3]:
            raise ValueError("V-JEPA 2 checkpoint mismatch")
        meta = {k: v[k] for k in ("ids", "targets", "horizons", "endpoints")}
        blocks = {"video": v["features"]}
    for name, digest in (
        ("dino", WEIGHTS_SHA256),
        ("videomae", BACKBONES["videomae"][3]),
        ("context", BACKBONES["vjepa2"][3]),
    ):
        if name == "context" and not context:
            continue
        with np.load(root / f"{name}.npz", allow_pickle=False) as cache:
            if cache["weights"].item() != digest or any(
                not np.array_equal(cache[k], meta[k]) for k in meta
            ):
                raise ValueError(f"Misaligned inputs for {name}")
            if name == "dino":
                blocks["scene"] = feature_matrix(cache)
            elif name == "videomae":
                blocks["mae"] = cache["features"]
            else:
                from .context import SPAN

                if cache["span"].item() != SPAN:
                    raise ValueError("Unexpected context span")
                blocks["regions"] = cache["regions"]
                blocks.update(context_blocks(cache["long"], blocks["regions"]))
    return meta, groups, blocks


def context_blocks(long, regions):
    regions = regions.astype(np.float32, copy=False)
    return {
        "long": long,
        "road": regions.mean((1, 2, 3)),
        "late": regions[:, -1].mean((1, 2)),
        "change": (regions[:, -1] - regions[:, 0]).mean((1, 2)),
        "center": regions[:, :, 1:, 1:3].mean((1, 2, 3)),
        "spread": regions.std((1, 2, 3)),
    }


# (blocks, regularization strength, fitting objective)
FUSION = ("video", "scene")
BASE = {
    "original": (FUSION, 1000, "logit"),
    "weak_l2": (FUSION, 200, "logit"),
    "strong_l2": (FUSION, 5000, "logit"),
    "extra_l2": (FUSION, 20000, "logit"),
    "early_only": (FUSION, 1000, "early"),
    "early_weight": (FUSION, 1000, "weighted"),
    "unit_length": (FUSION, 1000, "unit"),
    "temporal": (("video",), 1000, "logit"),
    "temporal_l2": (("video",), 5000, "logit"),
    "two_video": (("video", "mae"), 1000, "logit"),
    "three_encoders": ((*FUSION, "mae"), 1000, "logit"),
    "motion": (("video", "motion"), 1000, "logit"),
    "rbf": (FUSION, 1.0, "rbf"),
}
LONG = {
    "long_only": (("long",), 1000, "logit"),
    "long_scene": (("long", "scene"), 1000, "logit"),
    "two_spans": (("video", "long"), 1000, "logit"),
    "both_scene": ((*FUSION, "long"), 1000, "logit"),
    "both_l2": ((*FUSION, "long"), 5000, "logit"),
    "both_early": ((*FUSION, "long"), 1000, "weighted"),
    "road": ((*FUSION, "road"), 1000, "logit"),
    "recent": ((*FUSION, "late"), 1000, "logit"),
    "center": ((*FUSION, "center"), 1000, "logit"),
    "change": ((*FUSION, "long", "change"), 1000, "logit"),
    "spread": ((*FUSION, "long", "spread"), 1000, "logit"),
    "long_rbf": ((*FUSION, "long"), 1.0, "rbf"),
    "spans_weak": (("video", "long"), 300, "logit"),
    "spans_strong": (("video", "long"), 2500, "logit"),
    "spans_unit": (("video", "long"), 1000, "unit"),
    "spans_early": (("video", "long"), 1000, "weighted"),
    "road_video": (("video", "road"), 1000, "logit"),
    "road_weak": ((*FUSION, "road"), 300, "logit"),
    "road_strong": ((*FUSION, "road"), 2500, "logit"),
    "road_unit": ((*FUSION, "road"), 1000, "unit"),
    "road_early": ((*FUSION, "road"), 1000, "weighted"),
    "recent_early": ((*FUSION, "late"), 1000, "weighted"),
    "center_early": ((*FUSION, "center"), 1000, "weighted"),
    "spread_early": ((*FUSION, "long", "spread"), 1000, "weighted"),
}


def matrix(blocks, recipe):
    from .probes import SPATIAL_DIM

    return np.hstack(
        [blocks["scene"][:, SPATIAL_DIM:] if k == "motion" else blocks[k] for k in recipe[0]]
    )


def fit_head(x, y, h, recipe):
    _, strength, objective = recipe
    if objective == "early":
        x, y, h = x[h == 1500], y[h == 1500], h[h == 1500]
    scaler = StandardScaler().fit(x)
    z = scaler.transform(x)
    if objective == "unit":
        z = normalize(z) * np.sqrt(z.shape[1])
    if objective == "rbf":
        # Vectorize distance computation. This is the same gamma as an SVC with gamma="scale".
        z = z.astype(np.float64)
        gamma = 1 / (z.shape[1] * z.var())
        model = SVC(C=strength, kernel="precomputed")
        model.fit(rbf_kernel(z, gamma=gamma), y)
        return {"model": model, "recipe": recipe, "scaler": scaler, "gamma": gamma, "fit": z}
    else:
        model = classifier("dino_fusion")[-1]
        params = {"alpha": strength} if "alpha" in model.get_params() else {"C": 1 / strength}
        model.set_params(**params)
    weights = np.where(h == 1500, 2.0, 0.5) if objective == "weighted" else None
    model.fit(z, y, sample_weight=weights)
    return {"scaler": scaler, "model": model, "recipe": recipe}


def predict_head(head, x):
    from scipy.special import expit

    z = head["scaler"].transform(x)
    if head["recipe"][2] == "unit":
        z = normalize(z) * np.sqrt(z.shape[1])
    if head["recipe"][2] == "rbf":
        z = rbf_kernel(z.astype(np.float64), head["fit"], gamma=head["gamma"])
    return expit(head["model"].decision_function(z))


def cross_fit(groups, predict):
    """Fit six pairs and four triples once each, reusing each pair for two inner folds."""
    folds = sorted(set(groups))
    if folds != [0, 1, 2, 3]:
        raise ValueError("Only the four development folds are allowed")
    outer = np.full(len(groups), np.nan)
    inner = np.full((4, len(groups)), np.nan)
    for size in (2, 1):
        for held in combinations(folds, size):
            test = np.isin(groups, held)
            scores = predict(~test, test)
            if size == 1:
                outer[test] = scores
            else:
                for fold in held:
                    inner[fold, test & (groups != fold)] = scores[groups[test] != fold]
    if not np.isfinite(outer).all() or not np.array_equal(
        np.isfinite(inner), groups[None, :] != np.arange(4)[:, None]
    ):
        raise ValueError("Incomplete cross-fit predictions")
    return outer, inner


def measure(y, h, groups, outer, inner):
    cuts = [thresholds(y[groups != f], h[groups != f], inner[f, groups != f]) for f in range(4)]
    aps = []
    for f in range(4):
        ix = groups == f
        aps.append(horizon_metrics(y[ix], h[ix], outer[ix]))
    result = {
        "ap": {k: float(np.mean([a[k] for a in aps])) for k in aps[0]},
        "cuts": cuts,
        "policies": {},
    }
    for key in POLICIES:
        t = np.array([cut[key] for cut in cuts])[groups]
        result["policies"][key] = classification_metrics(y, h, outer, t)
    return result


def rank(y, h, scores, min_recall):
    ix = h == 1500
    y, scores = y[ix], scores[ix]
    cut = choose_cut(y, scores, min_recall)
    return (float(np.mean((scores >= cut) == y)), float(average_precision_score(y, scores)))


NEURAL = ("region_mean", "region_attention")
BLENDS = {
    "spans_blend": ("two_spans", "spans_early", "spans_unit"),
    "road_blend": ("road_unit", "road_early", "region_attention"),
    "early_blend": ("both_early", "recent_early", "road_early", "center_early"),
    "kernel_blend": ("rbf", "original"),
    "duration_blend": ("original", "long_scene"),
    "regional_blend": ("region_attention", "both_scene"),
    "multi_blend": ("rbf", "both_scene", "region_attention", "early_weight"),
}


def fit_candidate(name, blocks, y, h, train, device):
    if name in NEURAL:
        from .regional import fit_regional

        x = matrix(blocks, BASE["original"])
        return fit_regional(x[train], blocks["regions"][train], y[train], name == NEURAL[1], device)
    recipe = (BASE | LONG)[name]
    return fit_head(matrix(blocks, recipe)[train], y[train], h[train], recipe)


def score_candidate(name, head, blocks, mask, device):
    if name in NEURAL:
        from .regional import predict_regional

        x = matrix(blocks, BASE["original"])
        return predict_regional(head, x[mask], blocks["regions"][mask], device)
    return predict_head(head, matrix(blocks, head["recipe"])[mask])


def nested_selection(y, h, groups, predictions, min_recall):
    choices = []
    nested, calibration = np.empty(len(y)), np.empty((4, len(y)))
    for f in range(4):
        train = groups != f
        best = max(
            predictions,
            key=lambda k: rank(y[train], h[train], predictions[k][1][f, train], min_recall),
        )
        choices.append(best)
        nested[~train] = predictions[best][0][~train]
        calibration[f] = predictions[best][1][f]
    selected = max(predictions, key=lambda k: rank(y, h, predictions[k][0], min_recall))
    return {
        "nested_choices": choices,
        "nested": measure(y, h, groups, nested, calibration),
        "selection": selected,
    }


def paired_change(y, original, candidate):
    """Paired source bootstrap with fixed class proportions at one horizon."""
    delta = (candidate == y).astype(int) - (original == y).astype(int)
    rng = np.random.default_rng(42)
    samples = np.zeros(10000)
    for label in (0, 1):
        changes = delta[y == label]
        samples += rng.choice(changes, size=(len(samples), len(changes))).sum(1)
    return {
        "corrected": int((delta == 1).sum()),
        "regressed": int((delta == -1).sum()),
        "delta": float(delta.mean()),
        "interval": np.quantile(samples / len(y), [0.025, 0.975]).tolist(),
    }

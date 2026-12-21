"""Source-disjoint, alert-aware training examples for the Nexar development folds."""

import csv
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from random import Random

import numpy as np

from .data import make_folds, read_recordings
from .video import sample_frames, video_duration


@dataclass(frozen=True)
class Window:
    role: str
    end: float

    @property
    def target(self):
        return int(self.role in ("jitter", "alert"))


def training_windows(rec, duration, seed=42, span=1.875):
    """One draw per stratum per source. Each seed gives a fresh set of endpoints."""
    if duration < span + 0.1 or (rec.target and rec.event > duration):
        raise ValueError(f"{rec.video_id}: invalid video duration")
    rng = Random(f"{seed}/{rec.video_id}")
    if not rec.target:
        return [Window("normal", rng.uniform(span, duration - 0.1))]
    windows = []
    if rec.event >= 1.5:
        windows.append(Window("jitter", rec.event - rng.uniform(0.5, 1.5)))
    gap = rec.event - rec.alert
    if gap > 0:
        # Keep a quarter second away from impact for longer warnings. For very
        # brief alerts keep at least half a frame (at 30 fps) when possible.
        margin = 0.25 if gap >= 0.5 else min(gap, 1 / 60)
        windows.append(Window("alert", rng.uniform(rec.alert, rec.event - margin)))
    if rec.alert - 3 >= span:
        windows.append(Window("early", rng.uniform(span, rec.alert - 3)))
    return windows


def development(data, root):
    records = read_recordings(data)
    folds = json.loads((root / "folds.json").read_text())["folds"]
    if make_folds(records, 5, 42) != folds:
        raise ValueError("Unexpected source split")
    return [r for r in records if folds[r.video_id] != 4], folds


def decode_windows(rec, windows, count, size, span):
    """Decode each disjoint stretch separately to avoid decoding long unused gaps."""
    if not windows:
        raise ValueError("No clips requested")
    grids = np.maximum(0, np.array([w.end for w in windows])[:, None] - np.linspace(span, 0, count))
    times, inverse = np.unique(grids.round(9), return_inverse=True)
    frames = []
    for chunk in np.split(times, np.where(np.diff(times) > 1.0)[0] + 1):
        frames.extend(sample_frames(rec.video_path, chunk.tolist(), size=(size, size)))
    return np.stack(frames)[inverse.reshape(grids.shape)]


def _decode_extra(rec, seed):
    windows = training_windows(rec, video_duration(rec.video_path), seed)
    return rec, windows, decode_windows(rec, windows, 8, 256, 1.875)


def extract(records, root, folder, events, requested_device, seed=42):
    from .foundation import BACKBONES, encode_clips, load_video_encoder
    from .neural import select_device

    device = select_device(requested_device)
    model = load_video_encoder("vjepa2", root, device)
    folder.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for start in range(0, len(records), 24):
            path = folder / f"part-{start:04}.npz"
            batch = records[start : start + 24]
            if path.exists():
                continue
            rows, features = [], []
            for rec, windows, clips in pool.map(partial(_decode_extra, seed=seed), batch):
                rows.extend((rec.video_id, w.role, w.end, w.target) for w in windows)
                features.append(encode_clips(model, "vjepa2", clips, device))
            ids, roles, ends, targets = zip(*rows, strict=True)
            with path.with_suffix(".tmp").open("wb") as handle:
                np.savez(
                    handle,
                    ids=ids,
                    roles=roles,
                    endpoints=ends,
                    targets=targets,
                    features=np.concatenate(features),
                    seed=seed,
                    weights=BACKBONES["vjepa2"][3],
                )
            path.with_suffix(".tmp").replace(path)
            i = start + len(batch)
            events.emit(
                "progress",
                "Encoding alert and background clips",
                current=i,
                total=len(records),
                unit="videos",
                device=str(device),
                source=rec.video_id,
                endpoint_s=windows[-1].end,
            )
            print(f"Encoded {i}/{len(records)} sources", flush=True)


# Each class has mass 0.5. With early negatives the negative mass is
# split 2:1 between early and normal sources. A repeated midpoint counts once
# per horizon in the baseline, as in the original temporal-only experiment.
POLICIES = {
    "fixed": {"positive": 1, "midpoint": 1},
    "diverse": {"positive": 3, "jitter": 1, "midpoint": 1, "normal": 1},
    "within_drive": {"positive": 3, "jitter": 1, "midpoint": 1, "normal": 1, "early": 4},
    "alert_only": {"alert": 1, "midpoint": 1, "normal": 1, "early": 4},
    "hybrid": {"positive": 3, "jitter": 1, "alert": 4, "midpoint": 1, "normal": 1, "early": 4},
}


def role_weights(roles, policy):
    """Use the three normal midpoint rows per source to keep total fit weight constant."""
    weights = np.zeros(len(roles))
    mass = (roles == "midpoint").sum()
    for group in (("positive", "jitter", "alert"), ("midpoint", "normal", "early")):
        total = sum(policy.get(role, 0) for role in group)
        for role in group:
            if role in policy:
                ix = roles == role
                if not ix.any():
                    raise ValueError(f"Missing training stratum {role}")
                weights[ix] = mass * policy[role] / (total * ix.sum())
    return weights


def load_bank(records, folds, root, folder):
    from .foundation import BACKBONES
    from .tuning import validate

    expected = {r.video_id: r for r in records}
    with np.load(root / "vjepa2.npz", allow_pickle=False) as cache:
        groups = validate(cache, folds)
        meta = {k: cache[k] for k in ("ids", "targets", "horizons", "endpoints")}
        x = [cache["features"]]
        digest = BACKBONES["vjepa2"][3]
        if cache["weights"].item() != digest:
            raise ValueError("Base encoder mismatch")
    durations = {r.video_id: video_duration(r.video_path) for r in records}
    for key, label, h, end in zip(*meta.values(), strict=True):
        r = expected[key]
        cutoff = r.event - h / 1000 if r.target else durations[key] / 2
        if r.target != label or abs(cutoff - end) > 1e-8:
            raise ValueError("Invalid reference window")
    ids = [meta["ids"]]
    roles = [np.where(meta["targets"], "positive", "midpoint")]
    labels = [meta["targets"]]
    for start in range(0, len(records), 24):
        with np.load(folder / f"part-{start:04}.npz", allow_pickle=False) as part:
            rows = [
                (r.video_id, w.role, w.end, w.target)
                for r in records[start : start + 24]
                for w in training_windows(r, durations[r.video_id])
            ]
            fields = ("ids", "roles", "endpoints", "targets")
            if (
                part["weights"].item() != digest
                or part["seed"].item() != 42
                or len(part["features"]) != len(rows)
                or any(
                    not np.array_equal(part[k], v)
                    for k, v in zip(fields, zip(*rows, strict=True), strict=True)
                )
            ):
                raise ValueError(f"Stale or invalid alert clip cache at source {start}")
            ids.append(part["ids"])
            roles.append(part["roles"])
            labels.append(part["targets"])
            x.append(part["features"])
    x = np.concatenate(x)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite features")
    source_folds = np.array([folds[k] for k in np.concatenate(ids)])
    if set(source_folds) != {0, 1, 2, 3}:
        raise ValueError("Unexpected development folds")
    return meta, groups, x, np.concatenate(labels), np.concatenate(roles), source_folds


def fitting_rows(roles, source_folds, fit_folds, policy):
    if not set(fit_folds) <= {0, 1, 2, 3}:
        raise ValueError("Cannot fit on reserved sources")
    train = np.isin(source_folds, fit_folds) & np.isin(roles, list(policy))
    return train, role_weights(roles[train], policy)


def fit_policy(x, labels, roles, source_folds, fit_folds, policy):
    from .probes import classifier

    train, weights = fitting_rows(roles, source_folds, fit_folds, policy)
    model = classifier("dino_fusion")
    model.fit(
        x[train],
        labels[train],
        standardscaler__sample_weight=weights,
        logisticregression__sample_weight=weights,
    )
    return model


def fit_sampled_head(x, labels, roles, source_folds, fit_folds, policy):
    """Draw 6,000 examples per epoch from the finite, pre-encoded training bank."""
    import torch
    from sklearn.preprocessing import StandardScaler
    from torch import nn
    from torch.utils.data import WeightedRandomSampler

    train, weights = fitting_rows(roles, source_folds, fit_folds, policy)
    scaler = StandardScaler().fit(x[train], sample_weight=weights)
    features = torch.from_numpy(scaler.transform(x[train]).astype(np.float32))
    y = torch.tensor(labels[train], dtype=torch.float32)
    torch.manual_seed(42)
    model = nn.Sequential(nn.Linear(x.shape[1], 64), nn.GELU(), nn.Dropout(0.35), nn.Linear(64, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005)
    sampler = WeightedRandomSampler(weights, 6000, generator=torch.Generator().manual_seed(42))
    losses = []
    for _ in range(5):
        total = 0.0
        for batch in torch.tensor(list(sampler)).split(128):
            optimizer.zero_grad(set_to_none=True)
            logits = model(features[batch]).flatten()
            loss = nn.functional.binary_cross_entropy_with_logits(logits, y[batch])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        losses.append(total / len(sampler))
    return scaler, model.eval(), losses


def write_predictions(folder, meta, groups, reports):
    from .evaluation import PREDICTION_FIELDS

    with (folder / "predictions.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(PREDICTION_FIELDS)
        for name in reports:
            with np.load(folder / f"{name}.npz") as cache:
                for group, key, h, end, y, score in zip(
                    groups,
                    meta["ids"],
                    meta["horizons"],
                    meta["endpoints"],
                    meta["targets"],
                    cache["outer"],
                    strict=True,
                ):
                    writer.writerow([group, "sampling_" + name, key, h, end, y, score])


def compare(records, folds, root, folder, events):
    import joblib
    import torch

    from .evaluation import write_json
    from .tuning import cross_fit, measure, paired_change, thresholds

    torch.set_num_threads(2)
    meta, groups, x, labels, roles, source_folds = load_bank(records, folds, root, folder / "clips")
    y, h = meta["targets"], meta["horizons"]
    evaluation = x[: len(y)]
    reports = {}
    recipes = {**POLICIES, **{"mlp_" + k: v for k, v in POLICIES.items()}}
    for i, (name, policy) in enumerate(recipes.items(), 1):
        neural = name.startswith("mlp_")
        fit = fit_sampled_head if neural else fit_policy

        def score(train, test, policy=policy, fit=fit, neural=neural):
            head = fit(x, labels, roles, source_folds, np.unique(groups[train]), policy)
            if neural:
                scaler, model, _ = head
                with torch.no_grad():
                    z = torch.from_numpy(scaler.transform(evaluation[test]).astype(np.float32))
                    return model(z).sigmoid().flatten().numpy()
            return head.predict_proba(evaluation[test])[:, 1]

        outer, inner = cross_fit(groups, score)
        report = reports[name] = measure(y, h, groups, outer, inner)
        cuts = np.array([c["recall80"] for c in report["cuts"]])[groups]
        early = h == 1500
        calls = outer[early] >= cuts[early]
        if name in ("fixed", "mlp_fixed"):
            reference = calls
        report["paired_vs_fixed"] = paired_change(y[early], reference, calls)
        report["refit_cut"] = thresholds(y, h, outer)["recall80"]
        head = fit(x, labels, roles, source_folds, range(4), policy)
        if neural:
            report["refit_loss"] = head[2]
            for epoch, loss in enumerate(head[2], 1):
                events.emit(
                    "epoch", "Development refit", model=name, epoch=epoch, epochs=5, loss=loss
                )
        joblib.dump(
            {
                "head": head,
                "policy": policy,
                "threshold": report["refit_cut"],
                "development_ids": sorted(set(meta["ids"].tolist())),
            },
            folder / f"{name}.joblib",
        )
        np.savez(folder / f"{name}.npz", outer=outer, inner=inner, **meta)
        events.emit("progress", name, current=i, total=len(recipes), unit="policies", device="cpu")
        events.emit("metrics", "Development folds scored", model=name, metrics=report["ap"])
        print(name, report["ap"], report["policies"]["recall80"]["1500"], flush=True)
    write_predictions(folder, meta, groups, reports)
    write_json(
        folder / "metrics.json",
        {
            "source_folds": folds,
            "reserved_fold": 4,
            "seed": 42,
            "weights": POLICIES,
            "counts": {str(k): int((roles == k).sum()) for k in np.unique(roles)},
            "reports": reports,
        },
    )
    events.emit("summary", "Sampling comparison", results={k: r["ap"] for k, r in reports.items()})

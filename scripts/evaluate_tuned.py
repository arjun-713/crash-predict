"""One locked comparison on the previously reported fold, with no tuning or refitting."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import torch

from dashcam_anticipation import context, dino, foundation
from dashcam_anticipation.data import HORIZONS_MS, make_folds, read_recordings
from dashcam_anticipation.evaluation import classification_metrics, horizon_metrics, write_json
from dashcam_anticipation.neural import select_device
from dashcam_anticipation.probes import feature_matrix
from dashcam_anticipation.telemetry import RunEvents
from dashcam_anticipation.tuning import (
    BASE,
    BLENDS,
    LONG,
    NEURAL,
    context_blocks,
    paired_change,
    score_candidate,
)


def lock_candidates(root, development):
    folder = root / "tuning"
    report = json.loads((folder / "full.json").read_text())
    paths = {
        "original": root / "vjepa2-dev/development-vjepa2_scene.joblib",
        "accuracy": folder / "accuracy.joblib",
        "guarded": folder / "guarded.joblib",
    }
    lock, bundles = {}, {}
    for policy, file in paths.items():
        with file.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        b = joblib.load(file)
        if policy == "original":
            if (
                b["mode"] != "vjepa2_scene"
                or b["encoder_sha256"] != dino.WEIGHTS_SHA256
                or b["video_sha256"] != foundation.BACKBONES["vjepa2"][3]
            ):
                raise ValueError("Unexpected reference model")
        elif (
            b["policy"] != policy
            or b["name"] != report[policy]["selection"]
            or b["threshold"] != report[policy]["threshold"]
            or set(b["development_ids"]) != development
            or tuple(b["heads"]) != BLENDS.get(b["name"], (b["name"],))
        ):
            raise ValueError("Mismatched selection or source manifest")
        bundles[policy] = b
        lock[policy] = {
            "name": b.get("name", "original"),
            "threshold": b["threshold"],
            "sha256": digest,
        }
    path = folder / "locked.json"
    if path.exists() and json.loads(path.read_text()) != lock:
        raise ValueError("Holdout choices have changed since locking")
    write_json(path, lock)
    print("Locked candidates", json.dumps(lock), flush=True)
    return bundles


@torch.inference_mode()
def extract(records, root, names, device, events):
    needed = {key for name in names if name not in NEURAL for key in (BASE | LONG)[name][0]}
    extended = bool(names.intersection(set(LONG) | set(NEURAL)))
    variants = {"video": ("vjepa2", 1.875)}
    if extended:
        variants["context"] = ("vjepa2", context.SPAN)
    if "mae" in needed:
        variants["mae"] = ("videomae", 1.875)
    encoders = {
        name: foundation.load_video_encoder(name, root, device)
        for name in sorted({name for name, _ in variants.values()})
    }
    scene = dino.load_encoder(root / "dinov2_vits14_pretrain.pth", device)

    def decode(rec):
        return dino.decode(rec), {
            kind: foundation.decode_clips(rec, *foundation.BACKBONES[name][-2:], span=span)
            for kind, (name, span) in variants.items()
        }

    parts = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for start in range(0, len(records), 12):
            for (source, ends, frames, index), clips in pool.map(
                decode, records[start : start + 12]
            ):
                if source.event is not None and not np.allclose(
                    source.event - np.array(ends), np.array(HORIZONS_MS) / 1000
                ):
                    raise ValueError("Incorrect event cutoff")
                spatial = dino.describe(dino.encode_frames(scene, frames, device), index)
                parts.setdefault("scene", []).append(feature_matrix(spatial))
                for kind, (rec, times, repeat, images) in clips.items():
                    if source.video_id != rec.video_id or ends != times:
                        raise ValueError("Unaligned encoder windows")
                    name = variants[kind][0]
                    if kind == "context":
                        out = context.describe_context(encoders[name], images, device)
                    else:
                        out = {kind: foundation.encode_clips(encoders[name], name, images, device)}
                    for key, values in out.items():
                        parts.setdefault(key, []).append(values[repeat])
                i = len(parts["scene"])
                if i % 20 == 0 or i == len(records):
                    print(f"Encoded {i}/{len(records)} holdout videos", flush=True)
                    events.emit(
                        "progress",
                        "Locked evaluation",
                        current=i,
                        total=len(records),
                        unit="videos",
                        device=str(device),
                    )
    blocks = {k: np.concatenate(v) for k, v in parts.items()}
    if extended:
        blocks.update(context_blocks(blocks["long"], blocks["regions"]))
    return blocks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    root = Path("runs")
    folder = root / "tuning"
    if (folder / "holdout.json").exists():
        raise SystemExit("Holdout already evaluated. See runs/tuning/holdout.json.")
    folds = json.loads((root / "folds.json").read_text())["folds"]
    records = read_recordings(Path("data/nexar"))
    if folds != make_folds(records, 5, 42) or len(records) != 1500:
        raise ValueError("Unexpected source manifest")
    held = [r for r in records if folds[r.video_id] == 4]
    development = {k for k, v in folds.items() if v != 4}
    if len(held) != 300 or sum(r.target for r in held) != 150:
        raise ValueError("Expected balanced holdout")
    bundles = lock_candidates(root, development)
    events = RunEvents(root / "training.jsonl", "locked-evaluation")
    events.emit("start", "Frozen holdout comparison", output=str(folder))
    names = {name for b in bundles.values() for name in b.get("heads", {})}
    blocks = extract(held, root, names, select_device(args.device), events)
    y = np.repeat([r.target for r in held], 3)
    h = np.tile(HORIZONS_MS, len(held))
    results, predictions, calls = {}, {}, {}
    for policy, b in bundles.items():
        if policy == "original":
            x = np.hstack([blocks["video"], blocks["scene"]])
            scores = b["model"].predict_proba(x)[:, 1]
        else:
            scores = np.mean(
                [
                    score_candidate(k, head, blocks, slice(None), args.device)
                    for k, head in b["heads"].items()
                ],
                axis=0,
            )
        if (
            not np.isfinite(scores).all()
            or np.ptp(scores[y == 0].reshape(-1, 3), axis=1).max() > 1e-5
        ):
            raise ValueError("Invalid scores or inconsistent normal midpoint predictions")
        predictions[policy] = scores
        calls[policy] = scores[h == 1500] >= b["threshold"]
        results[policy] = {
            "name": b.get("name", "original"),
            "threshold": b["threshold"],
            "metrics": classification_metrics(y, h, scores, b["threshold"]),
            "ap": horizon_metrics(y, h, scores),
            "change": paired_change(y[h == 1500], calls["original"], calls[policy]),
        }
        print(policy, results[policy]["metrics"]["1500"], flush=True)
    np.savez(
        folder / "holdout-scores.npz",
        ids=np.repeat([r.video_id for r in held], 3),
        horizons=h,
        targets=y,
        **predictions,
    )
    write_json(folder / "holdout.json", results)
    events.emit("complete", "Holdout results saved")


if __name__ == "__main__":
    main()

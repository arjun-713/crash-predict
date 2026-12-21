"""Check predictions, locked artifacts and the reported counts without fitting any models."""

import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix

from dashcam_anticipation.data import HORIZONS_MS, make_folds, read_recordings
from dashcam_anticipation.tuning import validate


def check_counts(y, h, scores, cutoff, report):
    if not np.all((scores >= 0) & (scores <= 1)):
        raise ValueError("Invalid scores")
    calls = scores >= cutoff
    for lead in HORIZONS_MS:
        ix = h == lead
        m = report[str(lead)]
        observed = confusion_matrix(y[ix], calls[ix], labels=[0, 1]).ravel()
        np.testing.assert_array_equal(observed, [m[k] for k in ("tn", "fp", "fn", "tp")])
        np.testing.assert_allclose(m["accuracy"], np.mean(calls[ix] == y[ix]))


def main():
    folder = Path("runs/tuning")
    records = read_recordings(Path("data/nexar"))
    folds = make_folds(records, 5, 42)
    truth = {r.video_id: r.target for r in records}
    full = json.loads((folder / "full.json").read_text())
    count = 0
    for name, result in full["candidates"].items():
        with np.load(folder / f"{name}.npz", allow_pickle=False) as cache:
            groups = validate(cache, folds)
            np.testing.assert_array_equal(
                np.isfinite(cache["inner"]), groups != np.arange(4)[:, None]
            )
            y, h = cache["targets"], cache["horizons"]
            np.testing.assert_array_equal(y, [truth[i] for i in cache["ids"]])
            for rule, report in result["policies"].items():
                cuts = np.array([row[rule] for row in result["cuts"]])
                check_counts(y, h, cache["outer"], cuts[groups], report)
                count += len(HORIZONS_MS)
    print(f"Verified {count} development confusion matrices")
    lock = json.loads((folder / "locked.json").read_text())
    holdout = json.loads((folder / "holdout.json").read_text())
    with np.load(folder / "holdout-scores.npz", allow_pickle=False) as saved:
        ids = [r.video_id for r in records if folds[r.video_id] == 4]
        np.testing.assert_array_equal(saved["ids"], np.repeat(ids, 3))
        np.testing.assert_array_equal(saved["targets"], np.repeat([truth[i] for i in ids], 3))
        np.testing.assert_array_equal(saved["horizons"], np.tile(HORIZONS_MS, len(ids)))
        for key in ("original", "accuracy", "guarded"):
            file = (
                folder.parent / "vjepa2-dev/development-vjepa2_scene.joblib"
                if key == "original"
                else folder / f"{key}.joblib"
            )
            with file.open("rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != lock[key]["sha256"]:
                    raise ValueError("Model changed after locking")
            item = holdout[key]
            if item["threshold"] != lock[key]["threshold"] or item["name"] != lock[key]["name"]:
                raise ValueError("Holdout configuration differs from lock")
            check_counts(
                saved["targets"], saved["horizons"], saved[key], item["threshold"], item["metrics"]
            )
    print(f"Verified all three frozen models on {len(ids)} held-out sources")


if __name__ == "__main__":
    main()

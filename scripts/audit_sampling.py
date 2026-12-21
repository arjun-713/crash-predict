"""Check sampling study outputs and prioritize out-of-fold errors for manual review."""

import csv
import json
from pathlib import Path

import numpy as np

from dashcam_anticipation.alert_sampling import development, load_bank
from dashcam_anticipation.data import HORIZONS_MS
from dashcam_anticipation.tuning import measure


def main():
    root = Path("runs")
    folder = root / "alert-study"
    records, folds = development(Path("data/nexar"), root)
    meta, groups, _, _, _, _ = load_bank(records, folds, root, folder / "clips")
    y, h = meta["targets"], meta["horizons"]
    results = json.loads((folder / "metrics.json").read_text())
    alerts = {r.video_id: r.alert for r in records}
    if results["source_folds"] != folds or results["reserved_fold"] != 4:
        raise ValueError("Sampling study used a different split")
    errors = []
    for name, report in results["reports"].items():
        with np.load(folder / f"{name}.npz") as cache:
            for k, v in meta.items():
                np.testing.assert_array_equal(cache[k], v)
            outer, inner = cache["outer"], cache["inner"]
        np.testing.assert_array_equal(np.isfinite(inner), groups != np.arange(4)[:, None])
        if not np.all((outer >= 0) & (outer <= 1)):
            raise ValueError(f"{name}: invalid predictions")
        if name == "fixed" and (root / "tuning/temporal.npz").exists():
            with np.load(root / "tuning/temporal.npz") as prior:
                np.testing.assert_allclose(outer, prior["outer"], atol=1e-6)
        recomputed = measure(y, h, groups, outer, inner)
        for key in ("cuts", "ap", "policies"):
            if recomputed[key] != report[key]:
                raise ValueError(f"{name}: mismatched {key}")
        cutoff = np.array([cut["recall80"] for cut in report["cuts"]])[groups]
        calls = outer >= cutoff
        for horizon in HORIZONS_MS:
            ix = h == horizon
            counts = np.bincount(2 * y[ix] + calls[ix], minlength=4)
            metrics = report["policies"]["recall80"][str(horizon)]
            np.testing.assert_array_equal(counts, [metrics[k] for k in ("tn", "fp", "fn", "tp")])
        for i in np.flatnonzero((calls != y) & (h == 1500)):
            source = meta["ids"][i]
            errors.append(
                [
                    name,
                    "miss" if y[i] else "false_alarm",
                    source,
                    groups[i],
                    meta["endpoints"][i],
                    alerts[source],
                    outer[i],
                    cutoff[i],
                    abs(outer[i] - cutoff[i]),
                ]
            )
    errors.sort(key=lambda row: (row[0], row[1], -row[-1]))
    with (folder / "review-errors.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["model", "error", "id", "fold", "end_s", "alert_s", "score", "cut", "distance"]
        )
        writer.writerows(errors)
    print(f"Verified {len(results['reports'])} models across {len(records)} development sources")
    print(f"Exported {len(errors)} model errors at 1.5 seconds for review")


if __name__ == "__main__":
    main()

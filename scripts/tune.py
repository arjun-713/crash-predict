"""Compare candidate heads with nested threshold and model selection."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from dashcam_anticipation.evaluation import write_json
from dashcam_anticipation.telemetry import RunEvents
from dashcam_anticipation.tuning import (
    BASE,
    BLENDS,
    LONG,
    NEURAL,
    cross_fit,
    fit_candidate,
    load_inputs,
    measure,
    nested_selection,
    score_candidate,
    thresholds,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--context", action="store_true")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    root = Path("runs")
    folder = root / "tuning"
    if (folder / "locked.json").exists():
        parser.error("This run is locked. Preserve runs/tuning before starting another study.")
    folder.mkdir(exist_ok=True)
    meta, groups, blocks = load_inputs(root, args.context)
    y, h = meta["targets"], meta["horizons"]
    events = RunEvents(root / "training.jsonl", "tuning")
    events.emit("start", "Nested accuracy comparison", output=str(folder))
    candidates = list(BASE) + ([*LONG, *NEURAL, *BLENDS] if args.context else [])
    reports, predictions = {}, {}
    for i, name in enumerate(candidates, 1):
        if name in BLENDS:
            outer, inner = (
                np.mean([predictions[k][j] for k in BLENDS[name]], axis=0) for j in (0, 1)
            )
        else:

            def predict(train, test, name=name):
                head = fit_candidate(name, blocks, y, h, train, args.device)
                return score_candidate(name, head, blocks, test, args.device)

            outer, inner = cross_fit(groups, predict)
        predictions[name] = outer, inner
        r = reports[name] = measure(y, h, groups, outer, inner)
        device = args.device if name in NEURAL else "cpu"
        events.emit(
            "progress", name, current=i, total=len(candidates), unit="recipes", device=device
        )
        np.savez(folder / f"{name}.npz", outer=outer, inner=inner, **meta)
        print(
            name,
            round(r["ap"]["mean_ap"], 4),
            *[
                (round(p["1500"]["accuracy"], 4), round(p["1500"]["recall"], 4))
                for p in r["policies"].values()
            ],
            flush=True,
        )
    summary = {"candidates": reports}
    train = np.ones(len(y), dtype=bool)
    for policy, floor in (("guarded", 0.8), ("accuracy", 0.0)):
        selection = nested_selection(y, h, groups, predictions, floor)
        selected = selection["selection"]
        cut = thresholds(y, h, predictions[selected][0])[policy]
        selection["threshold"] = cut
        summary[policy] = selection
        if args.context:
            heads = {
                k: fit_candidate(k, blocks, y, h, train, args.device)
                for k in BLENDS.get(selected, (selected,))
            }
            joblib.dump(
                {
                    "heads": heads,
                    "name": selected,
                    "threshold": cut,
                    "policy": policy,
                    "development_ids": sorted(set(meta["ids"].tolist())),
                },
                folder / f"{policy}.joblib",
            )
        print(
            json.dumps(
                [
                    policy,
                    selection["nested_choices"],
                    selected,
                    selection["nested"]["policies"][policy]["1500"],
                ]
            )
        )
    write_json(folder / ("full.json" if args.context else "base.json"), summary)
    events.emit("complete", "Nested comparison finished")


if __name__ == "__main__":
    main()

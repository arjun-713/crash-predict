"""Select a training duration on inner sources, then restart and fit all outer training data."""

import joblib
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import nn

from .attention import AGENT_MODES, SCENE_WEIGHT, VehicleHead
from .evaluation import benchmark_cache, horizon_metrics
from .geometry import agent_features, read_tracks
from .neural import TemporalHead, select_device
from .probes import classifier, feature_matrix

GRU_MODES = ("gru_stop", "gru_regularized")


def inner_split(ids, y, train, seed):
    unique, first = np.unique(ids[train], return_index=True)
    fit, tune = train_test_split(unique, stratify=y[train][first], test_size=0.2, random_state=seed)
    return train & np.isin(ids, fit), train & np.isin(ids, tune)


def best_epoch(losses, patience):
    """Ignore improvements smaller than 0.0001 and stop after consecutive stale epochs."""
    best, value = 0, np.inf
    for epoch, loss in enumerate(losses, 1):
        if not np.isfinite(loss):
            raise ValueError("Non-finite inner validation loss")
        if loss < value - 1e-4:
            best, value = epoch, loss
        if epoch - best >= patience:
            return best, True
    return best, False


def make_model(mode, dimension):
    if mode == "gru_stop":
        return TemporalHead("resnet_gru", dimension)
    if mode == "gru_regularized":
        return nn.Sequential(nn.Dropout(0.30), TemporalHead("resnet_gru", dimension))
    if mode in AGENT_MODES:
        return VehicleHead(mode, dimension)
    raise ValueError(f"Unknown sequence model {mode}")


@torch.inference_mode()
def predict(model, x, batch_size):
    model.eval()
    return torch.cat([model(batch) for batch in x.split(batch_size)]).cpu()


def train_sequence(args, data, y, train, validation, fold, mode, device):
    ids, horizons, endpoints, features, tracks = data
    seed = args.seed + fold
    fit, tune = inner_split(ids, y, train, seed)
    loss_fn = nn.BCEWithLogitsLoss()
    args.events.emit(
        "model",
        "Selecting epoch on inner sources",
        fold=fold,
        model=mode,
        train_windows=int(fit.sum()),
        val_windows=int(tune.sum()),
        epochs=args.epochs,
        batch_size=args.batch_size,
        device=str(device),
        seed=seed,
    )
    losses = []
    selected = args.epochs
    for phase, mask in (("select", fit), ("refit", train)):
        torch.manual_seed(seed)
        rng = torch.Generator().manual_seed(seed)
        x = torch.as_tensor(features[mask], device=device, dtype=torch.float32)
        labels = torch.as_tensor(y[mask], device=device, dtype=torch.float32)
        indices = np.flatnonzero(mask)
        model = make_model(mode, x.shape[-1]).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=1e-3, weight_decay=1e-4 if mode == "gru_stop" else 1e-2
        )
        if phase == "select":
            valid_x = torch.as_tensor(features[tune], device=device, dtype=torch.float32)
            valid_y = torch.tensor(y[tune], dtype=torch.float32)
        else:
            args.events.emit(
                "activity",
                f"Refitting all training sources for {selected} epochs",
                model=mode,
                fold=fold,
                selected_epoch=selected,
            )
        for epoch in range(1, selected + 1):
            model.train()
            order = torch.randperm(len(indices), generator=rng).split(args.batch_size)
            running = torch.zeros((), device=device)
            for step, batch in enumerate(order, 1):
                optimizer.zero_grad(set_to_none=True)
                subset = batch.to(device)
                loss = loss_fn(model(x[subset]), labels[subset])
                loss.backward()
                optimizer.step()
                running += loss.detach() * len(batch)
                if (
                    phase == "select"
                    and args.events.enabled
                    and (step == 1 or step % 10 == 0 or step == len(order))
                ):
                    source = indices[batch[0].item()]
                    args.events.emit(
                        "batch",
                        "Inner training split",
                        model=mode,
                        fold=fold,
                        epoch=epoch,
                        epochs=args.epochs,
                        current=step,
                        total=len(order),
                        unit="batches",
                        loss=loss.item(),
                        source=str(ids[source]),
                        endpoint_s=float(endpoints[source]),
                        target=int(y[source]),
                        learning_rate=1e-3,
                    )
            if phase == "select":
                logits = predict(model, valid_x, args.batch_size)
                losses.append(loss_fn(logits, valid_y).item())
                args.events.emit(
                    "epoch",
                    "Inner validation completed",
                    fold=fold,
                    model=mode,
                    epoch=epoch,
                    epochs=args.epochs,
                    loss=running.item() / len(indices),
                    validation_loss=losses[-1],
                    validation_ap=horizon_metrics(
                        y[tune], horizons[tune], logits.sigmoid().numpy()
                    ),
                )
                selected, stop = best_epoch(losses, args.patience)
                if stop:
                    break
    outer = torch.as_tensor(features[validation], device=device, dtype=torch.float32)
    scores = predict(model, outer, args.batch_size).sigmoid().numpy()
    if mode == "agent_attention":
        with torch.inference_mode():
            attention = [model.explain(z)[1:] for z in outer.split(args.batch_size)]
        spatial, temporal = (
            torch.cat(parts).cpu().numpy() for parts in zip(*attention, strict=True)
        )
        np.savez_compressed(
            args.output / f"fold{fold}-attention.npz",
            ids=ids[validation],
            horizons=horizons[validation],
            endpoints=endpoints[validation],
            targets=y[validation],
            scores=scores,
            tracks=tracks[validation],
            spatial=spatial,
            temporal=temporal,
        )
    checkpoint = {
        "mode": mode,
        "dimension": int(features.shape[-1]),
        "selected_epoch": selected,
        "inner_sources": np.unique(ids[tune]).tolist(),
        "inner_loss": losses,
        "state_dict": model.cpu().state_dict(),
    }
    torch.save(checkpoint, args.output / f"fold{fold}-{mode}.pt")
    return scores, selected


def benchmark_sequence(args):
    if args.holdout is None or min(args.epochs, args.patience, args.batch_size) < 1:
        raise ValueError("Reserve a fold and use positive epochs, patience and batch size")
    available = AGENT_MODES if args.tracks else GRU_MODES
    modes = (args.mode,) if args.mode else available
    if not set(modes) <= set(available):
        raise ValueError(f"Choose one of {available}")
    device = select_device(args.device)
    settings = {
        "seed": args.seed,
        "device": str(device),
        "epochs": args.epochs,
        "patience": args.patience,
        "batch_size": args.batch_size,
        "selected_epochs": {},
    }

    def get_scorer(cache, y):
        if args.tracks:
            tracks = read_tracks(args.tracks, cache)
            features = agent_features(tracks)
            scene = feature_matrix(cache)
            settings["scene_weight"] = SCENE_WEIGHT
        else:
            tracks = None
            features = cache["embeddings"]
        data = cache["ids"], cache["horizons"], cache["endpoints"], features, tracks
        settings["weights"] = str(cache["weights"].item())

        def score(fold, train, validation):
            if args.tracks:
                # Fit the scene reference independently, using exactly the outer training videos.
                base = classifier("dino_ensemble").fit(scene[train], y[train])
                base_scores = base.predict_proba(scene[validation])[:, 1]
                joblib.dump(base, args.output / f"fold{fold}-scene.joblib")
            for mode in modes:
                scores, selected = train_sequence(
                    args, data, y, train, validation, fold, mode, device
                )
                settings["selected_epochs"].setdefault(mode, {})[str(fold)] = selected
                print(f"Fold {fold} {mode}: selected epoch {selected}", flush=True)
                yield mode, scores
                if args.tracks:
                    yield f"scene_{mode}", SCENE_WEIGHT * base_scores + (1 - SCENE_WEIGHT) * scores

        return score

    fields = ("patch", "center", "changes", "weights") if args.tracks else ("embeddings", "weights")
    outputs = modes + tuple("scene_" + m for m in modes) if args.tracks else modes
    benchmark_cache(args, fields, outputs, get_scorer, settings)

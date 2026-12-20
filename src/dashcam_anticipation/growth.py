"""Grow a DINOv2 classifier on inner plateaus and replay its schedule on outer fits."""

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

from .evaluation import benchmark_cache, classification_metrics, early_threshold, horizon_metrics
from .neural import select_device
from .probes import feature_matrix
from .sequence import inner_split

WIDTHS = {"mlp16": 16, "mlp128": 128, "mlp_grow": 16}
MAX_WIDTH = 128
LR = 0.0003


class GrowingHead(nn.Module):
    """Parallel blocks form one hidden layer. New units initially add zero to the logit."""

    def __init__(self, dim, width):
        super().__init__()
        self.dim = dim
        self.blocks = nn.ModuleList([self.block(width)])
        self.bias = nn.Parameter(torch.zeros(()))
        self.dropout = nn.Dropout(0.3)

    def block(self, width):
        return nn.Sequential(nn.Linear(self.dim, width), nn.ReLU(), nn.Linear(width, 1, bias=False))

    @property
    def width(self):
        return sum(block[0].out_features for block in self.blocks)

    def grow(self, optimizer):
        if self.width >= MAX_WIDTH:
            raise ValueError("Already at maximum hidden width")
        block = self.block(min(self.width, MAX_WIDTH - self.width)).to(self.bias.device)
        nn.init.zeros_(block[-1].weight)
        self.blocks.append(block)
        optimizer.add_param_group({"params": block.parameters()})

    def forward(self, x):
        x = self.dropout(x)
        return self.bias + sum(block(x).squeeze(-1) for block in self.blocks)

    @torch.no_grad()
    def snapshot(self, x):
        """Break the example's pre-activation down by the three feature groups and bias."""
        w = torch.cat([b[0].weight for b in self.blocks])
        bias = torch.cat([b[0].bias for b in self.blocks])
        out = torch.cat([b[-1].weight[0] for b in self.blocks])
        groups = [slice(0, 384), slice(384, 768), slice(768, None)]
        parts = [w[:, group] @ x[group] for group in groups]
        units = torch.stack([*parts, bias, out], dim=1).cpu().double().numpy()
        return {"units": units.round(6).tolist(), "bias": self.bias.item()}


def plateau(losses, last_growth, patience):
    """Start a fresh observation period after each expansion."""
    best = float("inf")
    stale = 0
    for loss in losses[last_growth:]:
        if not np.isfinite(loss):
            raise ValueError("Non-finite validation loss")
        if loss < best - 1e-4:
            best, stale = loss, 0
        else:
            stale += 1
    return stale >= patience


def fit_head(args, mode, fold, data, train, outer, device):
    ids, horizons, endpoints, features, y = data
    seed = args.seed + fold
    fit, tune = inner_split(ids, y, train, 42 + fold)
    common = {"model": mode, "fold": fold, "epochs": args.epochs}
    args.events.emit(
        "model",
        "Monitoring inner validation",
        **common,
        device=str(device),
        train_windows=int(fit.sum()),
        val_windows=int(tune.sum()),
        seed=seed,
        batch_size=args.batch_size,
    )
    losses, schedule, predictions = [], [], {}
    loss_fn = nn.BCEWithLogitsLoss()
    for selecting, mask, evaluate in ((True, fit, tune), (False, train, outer)):
        torch.manual_seed(seed)
        rng = torch.Generator().manual_seed(seed)
        scaler = StandardScaler().fit(features[mask])

        def inputs(subset, scaler=scaler):
            return torch.tensor(
                scaler.transform(features[subset]), device=device, dtype=torch.float32
            )

        x, valid = inputs(mask), inputs(evaluate)
        labels = torch.tensor(y[mask], dtype=torch.float32, device=device)
        model = GrowingHead(x.shape[1], WIDTHS[mode]).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
        if selecting:
            truth = torch.tensor(y[tune], dtype=torch.float32)
            probe = np.flatnonzero((horizons[tune] == 1500) & (y[tune] == 1))[0]
            source = np.flatnonzero(tune)[probe]
        else:
            selected = int(np.argmin(losses)) + 1
            milestones = {mode: selected, mode + "_10": 10, mode + "_last": args.epochs}
            args.events.emit(
                "activity",
                f"Refitting all training sources · selected epoch {selected}",
                **common,
                selected_epoch=selected,
            )
        for epoch in range(1, args.epochs + 1):
            if epoch in schedule:
                model.grow(optimizer)
            model.train()
            running = torch.zeros((), device=device)
            batches = torch.randperm(len(x), generator=rng).split(args.batch_size)
            for batch in batches:
                index = batch.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(model(x[index]), labels[index])
                loss.backward()
                optimizer.step()
                running += loss.detach() * len(batch)
            model.eval()
            with torch.no_grad():
                if not selecting:
                    if epoch in milestones.values():
                        scores = model(valid).sigmoid().cpu().numpy()
                        for name, at in milestones.items():
                            if at == epoch:
                                predictions[name] = scores
                        torch.save(
                            {
                                "mode": mode,
                                "epoch": epoch,
                                "width": model.width,
                                "growth_epochs": [n for n in schedule if n <= epoch],
                                "mean": torch.tensor(scaler.mean_),
                                "scale": torch.tensor(scaler.scale_),
                                "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                            },
                            args.output / f"fold{fold}-{mode}-epoch{epoch}.pt",
                        )
                    continue
                logits = model(valid).cpu()
                losses.append(loss_fn(logits, truth).item())
                if not np.isfinite(losses[-1]):
                    raise ValueError("Non-finite validation loss")
                if args.events.enabled:
                    scores = logits.sigmoid().numpy()
                    cut = early_threshold(y[tune], horizons[tune], scores)
                    early = classification_metrics(y[tune], horizons[tune], scores, cut)["1500"]
                    args.events.emit(
                        "epoch",
                        "Inner validation · 1.5 s alert check",
                        **common,
                        epoch=epoch,
                        loss=running.item() / len(x),
                        validation_loss=losses[-1],
                        validation_ap=horizon_metrics(y[tune], horizons[tune], scores),
                        classification=early,
                        width=model.width,
                        network=model.snapshot(valid[probe]),
                        source=str(ids[source]),
                        endpoint_s=float(endpoints[source]),
                        target=1,
                        probe_score=float(scores[probe]),
                    )
                if (
                    mode == "mlp_grow"
                    and model.width < MAX_WIDTH
                    and epoch < args.epochs
                    and plateau(losses, schedule[-1] - 1 if schedule else 0, args.patience)
                ):
                    schedule.append(epoch + 1)
                    args.events.emit(
                        "growth",
                        f"Adding {model.width} neurons next epoch",
                        **common,
                        epoch=epoch,
                        width=model.width,
                    )
    details = {
        "growth_epochs": schedule,
        "selected_epoch": selected,
        "inner_loss": losses,
        "inner_sources": np.unique(ids[tune]).tolist(),
    }
    return predictions, details


def benchmark_growth(args):
    if args.holdout is None or args.epochs <= 10 or min(args.batch_size, args.patience) < 1:
        raise ValueError("Reserve a fold, use >10 epochs and positive batch size and patience")
    if args.mode and args.mode not in WIDTHS:
        raise ValueError(f"Choose one of {tuple(WIDTHS)}")
    modes = (args.mode,) if args.mode else tuple(WIDTHS)
    outputs = [name + suffix for name in modes for suffix in ("", "_10", "_last")]
    device = select_device(args.device)
    settings = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "patience": args.patience,
        "seed": args.seed,
        "device": str(device),
        "learning_rate": LR,
        "selection": {},
    }

    def get_scorer(cache, targets):
        data = cache["ids"], cache["horizons"], cache["endpoints"], feature_matrix(cache), targets
        settings["weights"] = str(cache["weights"].item())

        def score(fold, train, outer):
            for mode in modes:
                results, detail = fit_head(args, mode, fold, data, train, outer, device)
                settings["selection"].setdefault(mode, {})[str(fold)] = detail
                print(
                    f"Fold {fold} {mode}: grew at {detail['growth_epochs']}, selected epoch "
                    f"{detail['selected_epoch']}",
                    flush=True,
                )
                yield from results.items()

        return score

    benchmark_cache(args, ("patch", "center", "changes", "weights"), outputs, get_scorer, settings)

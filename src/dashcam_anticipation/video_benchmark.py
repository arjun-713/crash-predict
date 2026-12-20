"""Matched causal history, anticipation loss, video probe and distillation experiments."""

import json

import joblib
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F

from .evaluation import benchmark_cache
from .foundation import BACKBONES
from .neural import select_device
from .probes import classifier, feature_matrix

HISTORIES = {f"history_{n}s": n * 4 for n in (1, 2, 4)}
CONTEXT_MODES = (
    *HISTORIES,
    "anticipation",
    "anticipation_smooth",
    "frame_linear",
    "frame_flow",
    "block_frozen",
    "block_tuned",
    "student_hard",
)


def aligned(cache, other):
    mask = np.isin(other["ids"], cache["ids"])
    for field in ("ids", "targets", "endpoints", "horizons"):
        if not np.array_equal(cache[field], other[field][mask]):
            raise ValueError(f"Source caches disagree on {field}")
    return mask


def sequence_loss(logits, labels, horizons, exponential, smooth=False):
    """TTE is relative to every causal output, including the pre-event endpoint offset."""
    truth = labels[:, None].expand_as(logits)
    raw = F.binary_cross_entropy_with_logits(logits, truth, reduction="none")
    if exponential:
        lag = torch.arange(logits.shape[1] - 1, -1, -1, device=logits.device) / 4
        tte = horizons[:, None] / 1000 + lag
        raw = raw * torch.where(truth > 0, torch.exp(-tte / 2), 1.0)
    loss = raw.mean()
    if smooth:
        loss = loss + 0.1 * logits.sigmoid().diff(dim=1).square().mean()
    return loss


class CausalGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn = nn.GRU(512, 64, batch_first=True)
        self.linear = nn.Linear(64, 1)

    def forward(self, x):
        return self.linear(self.rnn(x)[0]).squeeze(-1)


def neural_fit(args, mode, fold, x, y, h, train, val, device):
    torch.manual_seed(42 + fold)
    rng = torch.Generator().manual_seed(42 + fold)
    tune = mode.startswith("block_")
    if tune:
        from torchvision.models import ResNet18_Weights, resnet18

        block = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).layer4[1]
        block.requires_grad_(mode == "block_tuned")
        model = nn.Sequential(block, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(512, 1)).to(
            device
        )
        groups = [
            {"params": model[-1].parameters(), "lr": 1e-3},
            {"params": block.parameters(), "lr": 1e-5},
        ]
    else:
        x = x[:, -HISTORIES.get(mode, 8) :]
        model = CausalGRU().to(device)
        groups = [{"params": model.parameters(), "lr": 1e-3}]
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
    labels = torch.tensor(y[train], device=device, dtype=torch.float32)
    horizons = torch.tensor(h[train], device=device, dtype=torch.float32)
    fit, outer = x[train], x[val]
    for epoch in range(1, 4):
        model.train()
        if tune:
            block.eval()  # Freeze batch-normalization statistics in both arms.
        losses = []
        for idx in torch.randperm(len(fit), generator=rng).split(64):
            batch = torch.as_tensor(fit[idx.numpy()], device=device, dtype=torch.float32)
            indices = idx.to(device)
            logits = model(batch)
            if tune:
                loss = F.binary_cross_entropy_with_logits(logits[:, 0], labels[indices])
            else:
                loss = sequence_loss(
                    logits,
                    labels[indices],
                    horizons[indices],
                    mode.startswith("anticipation"),
                    mode == "anticipation_smooth",
                )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.detach() * len(idx))
        value = torch.stack(losses).sum().item() / len(fit)
        if not np.isfinite(value):
            raise ValueError("Non-finite training loss")
        args.events.emit(
            "epoch",
            "Fixed training schedule",
            fold=fold,
            model=mode,
            epoch=epoch,
            epochs=3,
            loss=value,
        )
    model.eval()
    torch.save(model.cpu().state_dict(), args.output / f"fold{fold}-{mode}.pt")
    model.to(device)
    with torch.inference_mode():
        scores = [
            model(torch.as_tensor(outer[i : i + 64], device=device, dtype=torch.float32))[:, -1]
            for i in range(0, len(outer), 64)
        ]
        return torch.cat(scores).sigmoid().cpu().numpy()


def student_inputs(sequence):
    return np.hstack([sequence[:, -8:].mean(1), sequence[:, -1]])


def train_student(x, targets):
    """Weighted positive and negative copies implement soft-label cross-entropy."""
    scaler = StandardScaler().fit(x)
    z = scaler.transform(x)
    linear = classifier("dino_fusion")[-1]
    linear.fit(
        np.vstack([z, z]), np.repeat([1, 0], len(z)), sample_weight=np.r_[targets, 1 - targets]
    )
    from sklearn.pipeline import make_pipeline

    return make_pipeline(scaler, linear)


def teacher_scores(x, y, folds, train):
    soft = np.full(len(y), np.nan)
    for inner in np.unique(folds[train]):
        fit = train & (folds != inner)
        tune = train & (folds == inner)
        teacher = classifier("dino_fusion").fit(x[fit], y[fit])
        soft[tune] = teacher.predict_proba(x[tune])[:, 1]
    return soft[train]


def benchmark_video(args):
    manifest = json.loads(args.splits.read_text())
    if args.holdout is None:
        raise ValueError("Reserve a fold")
    with np.load(args.features, allow_pickle=False) as meta:
        name = meta["backbone"].item()
    if name not in (*BACKBONES, "resnet4"):
        raise ValueError("Unknown video backbone")
    context = name == "resnet4"
    available = CONTEXT_MODES if context else (name, name + "_scene", name + "_student")
    if args.mode and args.mode not in available:
        raise ValueError(f"Expected one of {available}")
    modes = (args.mode,) if args.mode else available
    device = select_device(args.device) if context else torch.device("cpu")
    settings = {"backbone": name, "seed": 42, "device": str(device)}
    if context:
        settings.update(epochs=3, fps=4, tau_s=2, smoothness=0.1)

    def get_scorer(cache, y):
        folds = np.array([manifest["folds"][s] for s in cache["ids"]])
        if np.any(folds == args.holdout):
            raise ValueError("Expected a development-only video cache")
        settings["weights"] = cache["weights"].item()
        if not context and settings["weights"] != BACKBONES[name][3]:
            raise ValueError("Video encoder provenance mismatch")
        x, h = cache["features"], cache["horizons"]
        if context:
            maps = cache["maps"]
            if "frame_flow" in modes:
                with np.load(args.flow, allow_pickle=False) as other:
                    flow = other["flow"][aligned(cache, other)]
            student = student_inputs(x)
        else:
            if name + "_scene" in modes:
                with np.load(args.scene, allow_pickle=False) as other:
                    scene = feature_matrix(other)[aligned(cache, other)]
            if name + "_student" in modes:
                with np.load(args.student, allow_pickle=False) as other:
                    if other["backbone"].item() != "resnet4":
                        raise ValueError("Expected ResNet student inputs")
                    student = student_inputs(other["features"][aligned(cache, other)])

        def score(fold, train, val):
            for mode in modes:
                neural = mode.startswith(("history_", "block_", "anticipation"))
                args.events.emit(
                    "model",
                    "Training on development sources",
                    fold=fold,
                    model=mode,
                    train_windows=int(train.sum()),
                    val_windows=int(val.sum()),
                    device=str(device) if neural else "cpu",
                )
                if neural:
                    scores = neural_fit(
                        args,
                        mode,
                        fold,
                        maps if mode.startswith("block_") else x,
                        y,
                        h,
                        train,
                        val,
                        device,
                    )
                else:
                    if mode == "student_hard" or mode.endswith("_student"):
                        matrix = student
                        label = y[train].astype(float)
                        if mode.endswith("_student"):
                            label = 0.5 * label + 0.5 * teacher_scores(x, y, folds, train)
                        model = train_student(matrix[train], label)
                    else:
                        if mode == "frame_linear":
                            matrix = x[:, -1]
                        elif mode == "frame_flow":
                            matrix = np.hstack([x[:, -1], flow])
                        elif mode.endswith("_scene"):
                            matrix = np.hstack([x, scene])
                        else:
                            matrix = x
                        model = classifier("dino_fusion").fit(matrix[train], y[train])
                    joblib.dump(model, args.output / f"fold{fold}-{mode}.joblib")
                    scores = model.predict_proba(matrix[val])[:, 1]
                print(f"Fold {fold} {mode} complete", flush=True)
                yield mode, scores

        return score

    benchmark_cache(args, ("features", "backbone", "weights"), modes, get_scorer, settings)

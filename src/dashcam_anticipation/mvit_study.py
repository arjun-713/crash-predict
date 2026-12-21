"""Fine-tune MViT-V2-S with dynamic pre-event sampling on a development split."""

from collections import Counter
from random import Random

import numpy as np
import torch
from torch import nn
from torchvision.models.video import MViT_V2_S_Weights, mvit_v2_s

from .alert_sampling import Window, decode_windows, training_windows
from .data import HORIZONS_MS, cutoff_times
from .evaluation import classification_metrics, horizon_metrics, write_json
from .neural import select_device
from .video import video_duration

NAME = "mvit_v2_s"
SPAN = 2.0
CHECKPOINT_BATCHES = 100


def epoch_draws(records, durations, count, seed):
    """Each draw chooses a stratum, then a source, then a fresh time in that source."""
    rng = Random(seed)
    pools = {"alert": [], "early": [], "normal": []}
    for rec in records:
        for window in training_windows(rec, durations[rec.video_id], seed, SPAN):
            if window.role in pools:
                pools[window.role].append(rec)
    if not all(pools.values()):
        raise ValueError("Need all three training strata")
    for i, role in enumerate(rng.choices(list(pools), weights=[3, 2, 1], k=count)):
        rec = rng.choice(pools[role])
        options = training_windows(rec, durations[rec.video_id], f"{seed}/{i}", SPAN)
        yield rec, next(w for w in options if w.role == role)


def pixels(clips, device):
    x = torch.from_numpy(clips).to(device).float().div_(255)
    return x.sub_(0.45).div_(0.225).permute(0, 4, 1, 2, 3).contiguous()


@torch.inference_mode()
def validate(model, records, durations, device, batch_size, events):
    model.eval()
    rows = []
    for i, rec in enumerate(records, 1):
        ends = cutoff_times(rec, durations[rec.video_id])
        unique, repeat = np.unique(list(ends.values()), return_inverse=True)
        clips = decode_windows(rec, [Window("validation", end) for end in unique], 16, 224, SPAN)
        logits = torch.cat(
            [model(batch).flatten() for batch in pixels(clips, device).split(batch_size)]
        )
        scores = logits.sigmoid().cpu().numpy()[repeat]
        rows.extend(
            (rec.video_id, h, ends[h], rec.target, float(p))
            for h, p in zip(HORIZONS_MS, scores, strict=True)
        )
        if i % 10 == 0 or i == len(records):
            events.emit(
                "progress",
                "Validating MViT",
                current=i,
                total=len(records),
                unit="videos",
                device=str(device),
                source=rec.video_id,
                endpoint_s=ends[1500],
            )
    _, h, _, y, p = map(np.asarray, zip(*rows, strict=True))
    stats = {"ap": horizon_metrics(y, h, p), "at_0.5": classification_metrics(y, h, p, 0.5)}
    return rows, stats


def run(args, root, folder, events):
    from .alert_sampling import development

    records, folds = development(args.data, root)
    train = [r for r in records if folds[r.video_id] != args.fold]
    val = [r for r in records if folds[r.video_id] == args.fold]
    if args.pilot:
        rng = Random(42)
        val = [r for label in (0, 1) for r in rng.sample([s for s in val if s.target == label], 6)]
    durations = {r.video_id: video_duration(r.video_path) for r in train + val}
    device = select_device(args.device)
    settings = {
        "fold": args.fold,
        "pilot": args.pilot,
        "samples": args.samples,
        "batch": args.batch,
        "weights": MViT_V2_S_Weights.KINETICS400_V1.name,
        "seed": 42,
        "train": [r.video_id for r in train],
        "validation": [r.video_id for r in val],
    }
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / "latest.pt"
    if checkpoint.exists() != args.resume:
        raise ValueError("Use --resume with an existing checkpoint or choose a new output")
    torch.manual_seed(42)
    model = mvit_v2_s(weights=MViT_V2_S_Weights.KINETICS400_V1)
    model.head[1] = nn.Linear(model.head[1].in_features, 1)
    model.to(device)
    optimizer = torch.optim.AdamW(
        [
            {
                "params": [
                    p for name, p in model.named_parameters() if not name.startswith("head.")
                ],
                "lr": 1e-5,
            },
            {"params": model.head.parameters(), "lr": 3e-4},
        ],
        weight_decay=0.01,
    )

    def save(epoch, partial_losses):
        state = {
            "settings": settings,
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "partial_losses": partial_losses,
            "device": device.type,
            "rng": torch.get_rng_state(),
        }
        if device.type != "cpu":
            state["accelerator_rng"] = getattr(torch, device.type).get_rng_state()
        torch.save(state, checkpoint.with_suffix(".tmp"))
        checkpoint.with_suffix(".tmp").replace(checkpoint)

    start, losses = 1, []
    if args.resume:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["settings"] != settings:
            raise ValueError("Incompatible checkpoint or source split")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        losses = state.get("partial_losses", [])
        start = state["epoch"] if losses else state["epoch"] + 1
        if losses:
            if state["device"] != device.type:
                raise ValueError("Resume an interrupted epoch on the same device type")
            torch.set_rng_state(state["rng"])
            if device.type != "cpu":
                getattr(torch, device.type).set_rng_state(state["accelerator_rng"])
        del state
    events.emit(
        "model",
        "Fine-tuning MViT",
        model=NAME,
        fold=args.fold,
        device=str(device),
        epochs=args.epochs,
        batch_size=args.batch,
        train_windows=args.samples,
        val_windows=3 * len(val),
    )
    for epoch in range(start, args.epochs + 1):
        if not losses:
            torch.manual_seed(42 + epoch)
        draws = list(epoch_draws(train, durations, args.samples, 42 + epoch))
        model.train()
        for offset in range(len(losses), len(draws), args.batch):
            batch = draws[offset : offset + args.batch]
            clips = np.concatenate([decode_windows(r, [w], 16, 224, SPAN) for r, w in batch])
            target = torch.tensor([w.target for _, w in batch], device=device, dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.binary_cross_entropy_with_logits(
                model(pixels(clips, device)).flatten(), target
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            losses.extend([loss.item()] * len(batch))
            rec, window = batch[0]
            events.emit(
                "batch",
                "Fine-tuning MViT",
                model=NAME,
                fold=args.fold,
                epoch=epoch,
                epochs=args.epochs,
                current=len(losses),
                total=len(draws),
                unit="clips",
                source=rec.video_id,
                endpoint_s=window.end,
                target=window.target,
                loss=losses[-1],
                learning_rate=optimizer.param_groups[0]["lr"],
            )
            print(f"Epoch {epoch}: {len(losses)}/{len(draws)} loss {losses[-1]:.4f}", flush=True)
            if (offset // args.batch + 1) % CHECKPOINT_BATCHES == 0:
                save(epoch, losses)
        rows, stats = validate(model, val, durations, device, args.batch, events)
        stats.update(
            epoch=epoch, loss=float(np.mean(losses)), counts=dict(Counter(w.role for r, w in draws))
        )
        write_json(
            folder / f"epoch-{epoch}.json",
            {
                "settings": settings,
                "stats": stats,
                "training": [[r.video_id, w.role, w.end] for r, w in draws],
                "predictions": rows,
            },
        )
        losses = []
        save(epoch, losses)
        events.emit(
            "epoch",
            "MViT epoch finished",
            model=NAME,
            fold=args.fold,
            epoch=epoch,
            epochs=args.epochs,
            loss=stats["loss"],
            validation_ap=stats["ap"],
        )
        print(stats, flush=True)

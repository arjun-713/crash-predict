"""Frozen ResNet-18 features and controlled temporal head comparisons."""

import argparse

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import ResNet18_Weights, resnet18

from .data import read_recordings
from .evaluation import benchmark_cache
from .video import recording_windows

HEADS = ("resnet_last", "resnet_mean", "resnet_gru")


def select_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise ValueError("PyTorch cannot access the MPS device")
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("PyTorch cannot access a CUDA device")
    return torch.device(requested)


def encode_recordings(args: argparse.Namespace) -> None:
    recordings = read_recordings(args.data)
    device = select_device(args.device)
    print(f"Encoding with ResNet-18 on {device}", flush=True)
    torch.manual_seed(args.seed)
    weights = ResNet18_Weights.DEFAULT if args.weights == "imagenet" else None
    encoder = resnet18(weights=weights)
    encoder.fc = nn.Identity()
    encoder.eval().to(device)
    transforms = ResNet18_Weights.DEFAULT.transforms()
    mean = torch.tensor(transforms.mean, device=device).view(1, 3, 1, 1)
    std = torch.tensor(transforms.std, device=device).view(1, 3, 1, 1)

    rows = []
    embeddings = []
    with torch.inference_mode():
        for index, recording in enumerate(recordings, start=1):
            by_endpoint = {}
            try:
                for horizon, end, frames in recording_windows(recording):
                    if end not in by_endpoint:
                        batch = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)
                        batch = batch.to(device=device, dtype=torch.float32).div(255)
                        by_endpoint[end] = encoder((batch - mean) / std).cpu().numpy()
                    rows.append((recording.video_id, horizon, end, recording.target))
                    embeddings.append(by_endpoint[end])
            except ValueError as error:
                raise ValueError(f"Could not process {recording.video_path}: {error}") from error
            if index % 50 == 0 or index == len(recordings):
                print(f"Encoded {index}/{len(recordings)} videos", flush=True)

    ids, horizons, endpoints, targets = zip(*rows, strict=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as handle:
        np.savez_compressed(
            handle,
            ids=ids,
            horizons=horizons,
            endpoints=endpoints,
            targets=targets,
            embeddings=np.stack(embeddings),
            weights=np.array(args.weights),
            encoder_seed=np.array(args.seed),
        )


class TemporalHead(nn.Module):
    def __init__(self, mode: str, dimension: int):
        super().__init__()
        self.mode = mode
        self.gru = nn.GRU(dimension, 64, batch_first=True) if mode == "resnet_gru" else None
        self.output = nn.Linear(64 if self.gru is not None else dimension, 1)

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        if self.gru is not None:
            _, hidden = self.gru(sequence)
            features = hidden[-1]
        elif self.mode == "resnet_mean":
            features = sequence.mean(dim=1)
        else:
            features = sequence[:, -1]
        return self.output(features).squeeze(-1)


def train_and_evaluate(args: argparse.Namespace) -> None:
    if args.mode is not None and args.mode not in HEADS:
        raise ValueError(f"Mode must be one of {', '.join(HEADS)}")
    modes = (args.mode,) if args.mode else HEADS
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("Epochs and batch size must be positive")
    device = select_device(args.device)
    settings = {
        "device": str(device),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "seed": args.seed,
    }
    print(f"Training neural heads on {device}", flush=True)

    def get_scorer(cache, targets):
        settings.update(
            weights=str(cache["weights"].item()), encoder_seed=int(cache["encoder_seed"])
        )
        embeddings = torch.from_numpy(cache["embeddings"])
        labels = torch.from_numpy(targets.astype(np.float32))

        def score(fold, train, validation):
            train_set = TensorDataset(embeddings[train], labels[train])
            evaluation_data = embeddings[validation]
            for mode in modes:
                torch.manual_seed(args.seed + fold)
                batches = DataLoader(
                    train_set,
                    batch_size=args.batch_size,
                    shuffle=True,
                    generator=torch.Generator().manual_seed(args.seed + fold),
                )
                model = TemporalHead(mode, embeddings.shape[-1]).to(device)
                optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
                loss_fn = nn.BCEWithLogitsLoss()
                model.train()
                for _ in range(args.epochs):
                    for features, target in batches:
                        optimizer.zero_grad()
                        loss = loss_fn(model(features.to(device)), target.to(device))
                        loss.backward()
                        optimizer.step()

                model.eval()
                with torch.inference_mode():
                    scores = torch.cat(
                        [
                            model(batch.to(device)).sigmoid().cpu()
                            for batch in evaluation_data.split(args.batch_size)
                        ]
                    )
                model.cpu()
                torch.save(
                    {
                        "mode": mode,
                        "embedding_dimension": embeddings.shape[-1],
                        "weights": settings["weights"],
                        "encoder_seed": settings["encoder_seed"],
                        "state_dict": model.state_dict(),
                    },
                    args.output / f"fold{fold}-{mode}.pt",
                )
                yield mode, scores.numpy()

        return score

    benchmark_cache(args, ("embeddings", "weights", "encoder_seed"), get_scorer, settings)

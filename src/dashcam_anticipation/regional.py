"""A small neural head that learns where and when to pool frozen V-JEPA 2 features."""

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

from .neural import select_device


class RegionHead(nn.Module):
    def __init__(self, n_features, channels, attention):
        super().__init__()
        self.weight = nn.Linear(channels, 1, bias=False) if attention else None
        self.classifier = nn.Sequential(
            nn.Dropout(0.35),
            nn.Linear(n_features + channels, 64),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(64, 1),
        )
        if attention:
            nn.init.zeros_(self.weight.weight)

    def pool(self, regions):
        if self.weight is None:
            return regions.mean(1)
        weights = self.weight(regions).softmax(1)
        return (weights * regions).sum(1)

    def forward(self, scene, regions):
        inputs = torch.cat([scene, self.pool(regions)], dim=1)
        return self.classifier(inputs).flatten()


def tensors(features, regions, scale, pooled_scale, device):
    x = torch.tensor(scale.transform(features), device=device, dtype=torch.float32)
    z = torch.as_tensor(regions, device=device, dtype=torch.float32).flatten(1, 3)
    center = torch.tensor(pooled_scale.mean_, device=device, dtype=torch.float32)
    std = torch.tensor(pooled_scale.scale_, device=device, dtype=torch.float32)
    return x, ((z - center) / std).clamp(-10, 10)


def fit_regional(x, regions, targets, attention, device_name):
    device = select_device(device_name)
    scale = StandardScaler().fit(x)
    pooled_scale = StandardScaler().fit(regions.mean((1, 2, 3), dtype=np.float32))
    scene, tokens = tensors(x, regions, scale, pooled_scale, device)
    y = torch.tensor(targets, device=device, dtype=torch.float32)
    states = []
    for seed in (42, 142, 242):
        torch.manual_seed(seed)
        network = RegionHead(x.shape[1], tokens.shape[-1], attention).to(device)
        # Use the same initialization and dropout stream in both pooling arms.
        torch.manual_seed(seed)
        for layer in network.classifier:
            if isinstance(layer, nn.Linear):
                layer.reset_parameters()
        rng = torch.Generator().manual_seed(seed)
        optimizer = torch.optim.AdamW(network.parameters(), lr=5e-4, weight_decay=0.01)
        for _ in range(6):
            for batch in torch.randperm(len(y), generator=rng).split(128):
                idx = batch.to(device)
                logits = network(scene[idx], tokens[idx])
                loss = nn.functional.binary_cross_entropy_with_logits(logits, y[idx])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        states.append(network.cpu().state_dict())
    return {"scale": scale, "pooled_scale": pooled_scale, "states": states, "attention": attention}


@torch.inference_mode()
def predict_regional(head, x, regions, device_name):
    device = select_device(device_name)
    scene, tokens = tensors(x, regions, head["scale"], head["pooled_scale"], device)
    model = RegionHead(scene.shape[1], tokens.shape[-1], head["attention"]).to(device).eval()
    scores = []
    for state in head["states"]:
        model.load_state_dict(state)
        logits = [model(a, b) for a, b in zip(scene.split(128), tokens.split(128), strict=True)]
        scores.append(torch.cat(logits).sigmoid().cpu().numpy())
    return np.mean(scores, axis=0)

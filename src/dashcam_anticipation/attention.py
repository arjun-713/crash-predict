"""Pool visible vehicles within each frame, then pool frames within a causal window."""

import torch
from torch import nn

from .tracking import STEPS

AGENT_MODES = ("agent_mean", "agent_attention")
SCENE_WEIGHT = 0.80


def masked_pool(values, valid, scorer):
    logits = torch.zeros_like(values[..., 0]) if scorer is None else scorer(values).squeeze(-1)
    weights = logits.masked_fill(~valid, -1e4).softmax(-1) * valid.float()
    return (values * weights.unsqueeze(-1)).sum(-2), weights


class VehicleHead(nn.Module):
    def __init__(self, mode, dimension):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Linear(dimension, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU()
        )
        self.frame = nn.Sequential(nn.Linear(34, 32), nn.SiLU())
        self.output = nn.Sequential(nn.Dropout(0.25), nn.Linear(32, 1))
        self.vehicle_score = self.time_score = None
        if mode == "agent_attention":
            self.vehicle_score = nn.Linear(32, 1, bias=False)
            self.time_score = nn.Linear(32, 1, bias=False)
        self.register_buffer("position", torch.linspace(-1, 0, STEPS).reshape(1, STEPS, 1))

    def explain(self, x):
        visible = x[..., 0] > 0
        agents, spatial = masked_pool(self.encode(x), visible, self.vehicle_score)
        count = visible.float().sum(-1, keepdim=True) / 4
        sequence = self.frame(torch.cat([agents, count, self.position.expand(len(x), -1, -1)], -1))
        pooled, temporal = masked_pool(sequence, visible.any(-1), self.time_score)
        return self.output(pooled).squeeze(-1), spatial, temporal

    def forward(self, x):
        return self.explain(x)[0]

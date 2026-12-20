"""Structured pruning of one parallel ReLU layer using fitting examples only."""

import numpy as np
import torch

PRUNE_WIDTHS = {"mlp_grow_prune": 16, "mlp_grow_random": 16, "mlp128_prune": 128}
KEEP_MASS = 0.9
MIN_WIDTH = 16


def retained_units(importance, random_seed=None):
    """Smallest prefix covering 90% of contribution mass, or a size-matched random set."""
    values = np.asarray(importance, dtype=np.float64)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Expected finite nonnegative neuron importance")
    order = np.argsort(-values, kind="stable")
    accumulated = values[order].cumsum()
    count = max(MIN_WIDTH, int(np.searchsorted(accumulated, KEEP_MASS * accumulated[-1])) + 1)
    if random_seed is not None:
        order = np.random.default_rng(random_seed).permutation(len(values))
    return np.sort(order[:count])


@torch.no_grad()
def prune(model, optimizer, fitting_inputs, random_seed=None):
    """Compact rows, columns and AdamW moments in place, preserving per-block step counts."""
    if not len(fitting_inputs):
        raise ValueError("Pruning requires fitting examples")
    importance = (
        torch.cat(
            [
                block[0](fitting_inputs).relu().mean(0) * block[-1].weight[0].abs()
                for block in model.blocks
            ]
        )
        .cpu()
        .numpy()
    )
    keep = retained_units(importance, random_seed)
    offset = 0
    remaining = []
    dropped = set()
    for block in model.blocks:
        width = block[0].out_features
        indices = keep[(keep >= offset) & (keep < offset + width)] - offset
        offset += width
        if not len(indices):
            dropped.update(block.parameters())
            continue
        index = torch.as_tensor(indices, device=model.bias.device)
        for param, axis in ((block[0].weight, 0), (block[0].bias, 0), (block[-1].weight, 1)):
            param.grad = None
            state = optimizer.state.get(param, {})
            for key, moment in state.items():
                if isinstance(moment, torch.Tensor) and moment.shape == param.shape:
                    state[key] = moment.index_select(axis, index)
            param.set_(param.index_select(axis, index))
        block[0].out_features = block[-1].in_features = len(indices)
        remaining.append(block)
    model.blocks = torch.nn.ModuleList(remaining)
    for param in dropped:
        optimizer.state.pop(param, None)
    for group in optimizer.param_groups:
        group["params"] = [p for p in group["params"] if p not in dropped]
    optimizer.param_groups[:] = [g for g in optimizer.param_groups if g["params"]]
    return {"before": len(importance), "after": len(keep), "unit_ids": (keep + 1).tolist()}

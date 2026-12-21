"""Longer causal windows and regional V-JEPA 2 features for accuracy experiments."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
import torch

from .data import HORIZONS_MS
from .foundation import BACKBONES, decode_clips, load_video_encoder
from .neural import select_device

SPAN = 3.75
COUNT, SIZE = BACKBONES["vjepa2"][-2:]


def regions(tokens):
    """Keep four tubelet times and a 3 × 4 grid over the road-facing part of the frame."""
    if tokens.ndim != 3 or tokens.shape[1] != 4 * 16 * 16:
        raise ValueError("Expected four 16 by 16 token maps")
    volume = tokens.reshape(len(tokens), 4, 16, 16, -1)
    # Drop the outermost two rows at top and bottom, mostly letterbox padding.
    return volume[:, :, 2:14].reshape(len(tokens), 4, 3, 4, 4, 4, -1).mean((3, 5))


@torch.inference_mode()
def describe_context(model, clips, device):
    pixels = torch.from_numpy(clips).to(device).float().div_(255)
    pixels = (pixels - pixels.new_tensor([0.485, 0.456, 0.406])) / pixels.new_tensor(
        [0.229, 0.224, 0.225]
    )
    pixels = pixels.permute(0, 1, 4, 2, 3).to(dtype=model.dtype).contiguous()
    tokens = model.get_vision_features(pixels).float()
    result = {
        "long": tokens.mean(1).cpu().numpy(),
        "regions": regions(tokens).half().cpu().numpy(),
    }
    if any(not np.isfinite(v).all() for v in result.values()):
        raise ValueError("Non-finite context features")
    return result


def encode_context(records, root, output, requested_device, events):
    device = select_device(requested_device)
    encoder = load_video_encoder("vjepa2", root, device)
    decode = partial(decode_clips, count=COUNT, size=SIZE, span=SPAN)
    rows, columns = [], {"long": [], "regions": []}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for start in range(0, len(records), 12):
            for rec, ends, repeat, clips in pool.map(decode, records[start : start + 12]):
                features = describe_context(encoder, clips, device)
                for name, arr in features.items():
                    columns[name].append(arr[repeat])
                rows.extend(
                    (rec.video_id, h, end, rec.target)
                    for h, end in zip(HORIZONS_MS, ends, strict=True)
                )
                i = len(columns["long"])
                if i == 1 or i % 20 == 0 or i == len(records):
                    events.emit(
                        "progress",
                        "Encoding longer V-JEPA 2 windows",
                        current=i,
                        total=len(records),
                        device=str(device),
                        source=rec.video_id,
                        endpoint_s=ends[-1],
                        unit="videos",
                    )
                    print(f"Encoded {i}/{len(records)} videos", flush=True)
    ids, horizons, endpoints, targets = zip(*rows, strict=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_suffix(".tmp").open("wb") as handle:
        np.savez(
            handle,
            ids=ids,
            horizons=horizons,
            endpoints=endpoints,
            targets=targets,
            weights=BACKBONES["vjepa2"][3],
            span=SPAN,
            **{name: np.concatenate(parts) for name, parts in columns.items()},
        )
    output.with_suffix(".tmp").replace(output)

import hashlib
import os
from pathlib import Path

import numpy as np
import torch


def derive(family, seed, generation, purpose):
    key = f"{family}/{seed}/{generation}/{purpose}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "little") >> 1


def generator(device, seed):
    return torch.Generator(device=device).manual_seed(seed)


def load(device="cuda"):
    default = Path(__file__).resolve().parents[2] / "data" / "letters.npz"
    with np.load(os.environ.get("LETTERS_NPZ", default)) as z:
        return tuple(torch.as_tensor(z[k], device=device, dtype=torch.uint8).contiguous()
                     for k in ("x_train", "y_train", "x_test", "y_test"))


def labels(count, device):
    return torch.arange(26, device=device).repeat_interleave(count)


def balanced(x, y, count, rng):
    groups = []
    for c in range(26):
        ids = torch.where(y == c)[0]
        if len(ids) < count:
            raise ValueError(f"Too few examples for class {c}")
        order = torch.randperm(len(ids), generator=rng, device=x.device)
        groups.append(ids[order[:count]])
    return x[torch.cat(groups)]


def mix(drawings, archive):
    out = drawings.clone().view(26, -1, 28, 28)
    out[:, :archive.size(1)] = archive
    return out.flatten(0, 1)

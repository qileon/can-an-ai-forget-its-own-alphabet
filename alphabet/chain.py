import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .data import balanced, derive, generator, labels, mix
from .metrics import time_of_loss
from .models import FlowModel, VAEModel

MODELS = {"flow": FlowModel, "vae": VAEModel}


@dataclass(frozen=True)
class Config:
    n: int = 26000
    steps: int = 2000
    batch: int = 512
    sampling_steps: int = 9
    metrics: int = 200
    reader_steps: int = 2000

    def __post_init__(self):
        if self.n % 26 or min(asdict(self).values()) <= 0:
            raise ValueError("Use positive settings and N divisible by 26")


def atomic(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        if path.suffix == ".json":
            f.write(json.dumps(arrays, allow_nan=False).encode())
        else:
            np.savez(f, **arrays)
    os.replace(tmp, path)


def publish(root, name, info, rows, samples):
    atomic(root / "samples" / (name + ".npz"), samples=samples,
           generation=len(rows) - 1)
    atomic(root / (name + ".json"), **info, generations=rows,
           time_of_loss=time_of_loss(rows))


def run_chain(family, share, seed, generations, train, evaluate, cfg=Config(),
              root="results", timing=False):
    if not 0 <= share <= 1 or generations < 0:
        raise ValueError("Invalid share or generation count")
    root = Path(root)
    cache = root / "cache"
    percent = f"{share * 100:.12g}"
    name = f"{family}_r{percent}_s{seed}"
    state = cache / (name + ".npz")
    zero = cache / f"{family}_s{seed}_gen0.npz"
    common = dict(family=family, seed=seed, config=asdict(cfg))
    info = dict(**common, share=share)
    device = train[0].device
    count = cfg.n // 26
    k = round(share * count)
    y = labels(count, device)
    test_y = labels(cfg.metrics, device)
    fixed_y = labels(10, device)
    rows = []
    samples = []
    checkpoint = state if state.exists() else zero
    if checkpoint.exists():
        with np.load(checkpoint) as z:
            if json.loads(str(z["info"])) != (info if checkpoint == state else common):
                raise ValueError(f"Incompatible settings in {checkpoint}")
            rows = json.loads(str(z["rows"]))
            samples = list(z["samples"])
            if int(z["generation"]) != len(rows) - 1 or len(samples) != len(rows):
                raise ValueError(f"Inconsistent checkpoint {checkpoint}")
            drawings = torch.as_tensor(z["drawings"], device=device)
            archive = torch.as_tensor(z["archive"][:, :k].copy(), device=device)
        publish(root, name, info, rows, samples)
    else:
        rng = generator(device, derive("data", seed, 0, "archive"))
        originals = balanced(*train, count, rng)
        archive = originals.view(26, count, 28, 28)

    for g in range(len(rows), generations + 1):
        times = []

        def mark(phase):
            nonlocal start
            if timing:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                now = perf_counter()
                times.append(f"{phase}={now - start:.2f}s")
                start = now

        start = perf_counter()
        x = originals if g == 0 else mix(drawings, archive)
        model = MODELS[family](cfg.batch, cfg.sampling_steps)
        model.fit(x, y, cfg.steps, derive(family, seed, g, "fit"))
        mark("fit")
        drawings = model.sample(y, derive(family, seed, g, "train"))
        mark("draw")
        fresh = model.sample(test_y, derive(family, seed, g, "metrics"))
        rows.append(dict(generation=g, **evaluate(fresh, test_y)))
        mark("metrics")
        fixed = model.sample(fixed_y, derive(family, seed, 0, "fixed"))
        samples.append(fixed.cpu().numpy().reshape(26, 10, 28, 28))
        mark("fixed")
        # The checkpoint owns the whole history. Both exports can be rebuilt.
        atomic(zero if g == 0 else state, generation=g, rows=json.dumps(rows),
               info=json.dumps(common if g == 0 else info), samples=samples,
               drawings=drawings.cpu().numpy(), archive=archive.cpu().numpy())
        if g == 0:
            archive = archive[:, :k].clone()
            del originals
        publish(root, name, info, rows, samples)
        mark("save")
        print(name, f"g={g} read={np.mean(rows[-1]['read']):.3f}", *times, flush=True)
    return rows


"""Measure variety without a reader: how much do the pixels of one letter vary?

Uses the drawings that run_all.py left in results/cache. 1.0 means as much
variety as the real letters that generation 0 was trained on. Needs numpy only.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def variety(x):
    """Total pixel variance inside each letter, for images sorted by letter."""
    x = x.reshape(26, -1, 784).astype(np.float32) / 255
    return x.var(1).sum(1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    root = Path(p.parse_args().results)
    out = {}
    for path in sorted((root / "cache").glob("*_r*_s*.npz")):
        family, _, seed = path.stem.split("_")
        with np.load(root / "cache" / f"{family}_{seed}_gen0.npz") as z:
            real, first = variety(z["archive"]), variety(z["drawings"])
        with np.load(path) as z:
            last, g = variety(z["drawings"]), int(z["generation"])
        out[path.stem] = dict(generation=g, first=float((first / real).mean()),
                              last=float((last / real).mean()))
        print(path.stem, f"generation 0: {out[path.stem]['first']:.2f}",
              f"generation {g}: {out[path.stem]['last']:.2f}")
    (root / "pixel_variety.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

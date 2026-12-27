import argparse
import os
import sys
from pathlib import Path
from time import perf_counter

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch

from alphabet.chain import Config, MODELS, atomic, run_chain
from alphabet.data import load
from alphabet.judge import train_readers
from alphabet.metrics import Evaluator


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--families", nargs="+", choices=MODELS, default=list(MODELS))
    p.add_argument("--shares", nargs="+", type=float, default=[0, .01, .05, .10])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--generations", type=int)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--time", action="store_true")
    p.add_argument("--root")
    for option in ("n", "steps", "batch", "sampling-steps", "metrics", "reader-steps"):
        p.add_argument("--" + option, type=int)
    args = p.parse_args()
    defaults = Config(260, 2, 32, 2, 2, 2) if args.smoke else Config()
    cfg = Config(**{k: getattr(args, k) if getattr(args, k) is not None else v
                    for k, v in vars(defaults).items()})
    generations = args.generations
    if generations is None:
        generations = 1 if args.smoke else 20
    root = args.root or ("results/smoke" if args.smoke else "results")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    start = perf_counter()
    x, y, test_x, test_y = load(device)
    readers = train_readers(x, y, cfg.reader_steps, cfg.batch)
    evaluate = Evaluator(readers, test_x, test_y)
    baseline = Path(root) / "readers.json"
    if not baseline.exists():
        real = evaluate(test_x, test_y)
        atomic(baseline, read=real["read"], read2=real["read2"], conf=real["conf"],
               mean_conf=sum(real["conf"]) / len(real["conf"]))
    if args.time:
        if device == "cuda":
            torch.cuda.synchronize()
        print(f"data and readers={perf_counter() - start:.2f}s", flush=True)
    for seed in sorted(args.seeds, key=lambda s: s != 0):
        for family in args.families:
            for share in args.shares:
                run_chain(family, share, seed, generations, (x, y), evaluate,
                          cfg, root, args.time)

    if args.time and device == "cuda":
        print(f"peak reserved={torch.cuda.max_memory_reserved() / 1e6:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)



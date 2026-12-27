import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

LETTERS = [chr(ord("A") + i) for i in range(26)]
FAMILY_ORDER = ["flow", "vae"]
MAX_VARIANTS = 10
TILE_SIZE = 28
MAX_TOTAL_BYTES = 24 * 1024 * 1024


def share_key(share):
    return f"r{share * 100:.12g}"


def load_conditions(results_dir):
    results_dir = Path(results_dir)
    readers_path = results_dir / "readers.json"
    readers = json.loads(readers_path.read_text(encoding="utf-8")) if readers_path.exists() else None

    conditions = defaultdict(dict)
    for path in sorted(results_dir.glob("*.json")):
        if path.name == "readers.json":
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if "family" not in data or "share" not in data or "seed" not in data:
            continue
        data["_name"] = path.stem
        conditions[(str(data["family"]), float(data["share"]))][int(data["seed"])] = data
    return readers, conditions


def common_generations(seed_map):
    sets = [{int(r["generation"]) for r in d["generations"]} for d in seed_map.values()]
    return sorted(set.intersection(*sets)) if sets else []


def build_sprite_array(samples, gens, num_variants):
    n_gens = len(gens)
    actual_variants = min(num_variants, samples.shape[2])
    sheet = np.zeros((n_gens * TILE_SIZE, 26 * num_variants * TILE_SIZE), dtype=np.uint8)
    for gi, g in enumerate(gens):
        if g >= samples.shape[0]:
            continue
        y0 = gi * TILE_SIZE
        for c in range(26):
            for v in range(actual_variants):
                x0 = (c * num_variants + v) * TILE_SIZE
                sheet[y0:y0 + TILE_SIZE, x0:x0 + TILE_SIZE] = samples[g, c, v]
    return sheet


def save_sprite_png(arr, path, quantize_step=1):
    if quantize_step >= 16:
        levels = max(2, 256 // quantize_step)
        idx = np.clip((arr.astype(np.uint16) * (levels - 1) + 127) // 255, 0, levels - 1).astype(np.uint8)
        img = Image.fromarray(idx, mode="P")
        palette = []
        for i in range(levels):
            val = int(round(i * 255 / (levels - 1)))
            palette.extend([val, val, val])
        img.putpalette(palette)
        bits = 4 if levels <= 16 else 8
        img.save(path, format="PNG", optimize=True, compress_level=9, bits=bits)
        return

    if quantize_step > 1:
        arr = ((arr.astype(np.uint16) + quantize_step // 2) // quantize_step) * quantize_step
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="L")
    img.save(path, format="PNG", optimize=True, compress_level=9)


def export_demo(results_dir, out_dir):
    results_dir = Path(results_dir)
    out_dir = Path(out_dir)
    sprites_dir = out_dir / "sprites"
    sprites_dir.mkdir(parents=True, exist_ok=True)

    readers, conditions = load_conditions(results_dir)
    if not conditions:
        raise SystemExit(f"No result files found in {results_dir}")

    families = [f for f in FAMILY_ORDER if any(fam == f for fam, _ in conditions)]
    for fam, _ in sorted(conditions):
        if fam not in families:
            families.append(fam)
    shares = sorted({sh for _, sh in conditions})

    # Inspect available sample counts so every sprite sheet uses a consistent variant count
    min_variants = MAX_VARIANTS
    sample_cache = {}
    for family in families:
        for share in shares:
            smap = conditions.get((family, share))
            if not smap:
                continue
            for seed, d in smap.items():
                npz_path = results_dir / "samples" / f"{d['_name']}.npz"
                if npz_path.exists():
                    with np.load(npz_path) as z:
                        arr = z["samples"]
                    sample_cache[npz_path] = arr
                    min_variants = min(min_variants, int(arr.shape[2]))

    num_variants = max(1, min_variants)
    initial_q = 16 if len(sample_cache) * num_variants > 32 else 1

    sprite_arrays = {}
    cond_payload = {}

    for family in families:
        for share in shares:
            smap = conditions.get((family, share))
            if not smap:
                continue
            gens = common_generations(smap)
            if not gens:
                continue

            read_mat = np.zeros((len(gens), 26), dtype=float)
            spread_mat = np.zeros((len(gens), 26), dtype=float)
            has_spread = True
            for d in smap.values():
                rmap = {int(r["generation"]): r for r in d["generations"]}
                for gi, g in enumerate(gens):
                    read_mat[gi] += np.asarray(rmap[g]["read"], dtype=float)
                    if "spread" in rmap[g]:
                        spread_mat[gi] += np.asarray(rmap[g]["spread"], dtype=float)
                    else:
                        has_spread = False
            read_mat /= len(smap)
            mean_read = read_mat.mean(axis=1)
            if has_spread:
                spread_mat /= len(smap)
                mean_spread = spread_mat.mean(axis=1)

            ordered_seeds = ([0] if 0 in smap else []) + [s for s in sorted(smap) if s != 0]
            key = f"{family}_{share_key(share)}"
            sprite_list = []
            seed_ids = []

            for idx, seed in enumerate(ordered_seeds):
                npz_path = results_dir / "samples" / f"{smap[seed]['_name']}.npz"
                if npz_path not in sample_cache:
                    continue
                samples = sample_cache[npz_path]
                sprite_name = f"{key}.png" if idx == 0 else f"{key}_s{seed}.png"
                sheet = build_sprite_array(samples, gens, num_variants)
                sprite_path = sprites_dir / sprite_name
                save_sprite_png(sheet, sprite_path, quantize_step=initial_q)
                sprite_arrays[sprite_path] = sheet
                sprite_list.append(f"sprites/{sprite_name}")
                seed_ids.append(seed)

            if not sprite_list:
                sample_seed = ordered_seeds[0]
                npz_path = results_dir / "samples" / f"{smap[sample_seed]['_name']}.npz"
                raise SystemExit(f"Missing samples file: {npz_path}")

            entry = {
                "family": family,
                "share": share,
                "seeds": len(smap),
                "generations": gens,
                "sprite": sprite_list[0],
                "sprites": sprite_list,
                "seedIds": seed_ids,
                "read": [[round(float(v), 3) for v in row] for row in read_mat],
                "meanRead": [round(float(v), 3) for v in mean_read],
            }
            if has_spread:
                entry["spread"] = [[round(float(v), 3) for v in row] for row in spread_mat]
                entry["meanSpread"] = [round(float(v), 3) for v in mean_spread]

            cond_payload[key] = entry

    payload = {
        "letters": LETTERS,
        "families": families,
        "shares": shares,
        "tileSize": TILE_SIZE,
        "variants": num_variants,
        "readerBaseline": round(float(np.mean(readers["read"])), 3) if readers is not None else None,
        "conditions": cond_payload,
    }

    data_js_path = out_dir / "data.js"
    data_js_text = "window.ALPHABET_DATA = " + json.dumps(payload, separators=(",", ":"), allow_nan=False) + ";\n"
    data_js_path.write_text(data_js_text, encoding="utf-8")

    def total_size():
        return data_js_path.stat().st_size + sum(p.stat().st_size for p in sprite_arrays)

    for step in (4, 8, 16, 32):
        if total_size() < MAX_TOTAL_BYTES:
            break
        if step <= initial_q:
            continue
        for sp_path, sheet in sprite_arrays.items():
            save_sprite_png(sheet, sp_path, quantize_step=step)

    final_bytes = total_size()
    if final_bytes >= MAX_TOTAL_BYTES:
        raise SystemExit(f"Exported demo exceeds {MAX_TOTAL_BYTES // (1024 * 1024)} MB ({final_bytes / (1024 * 1024):.2f} MB)")

    print(
        f"Exported {len(sprite_arrays)} sprite sheets ({num_variants} variants each) and data.js to {out_dir} "
        f"({final_bytes / (1024 * 1024):.2f} MB total)"
    )


def main():
    p = argparse.ArgumentParser(description="Export sprite sheets and data.js for the web demo.")
    p.add_argument("--results", default="results", help="Directory with result JSON and samples NPZ files.")
    p.add_argument("--out", default="docs", help="Output directory for sprites/ and data.js.")
    args = p.parse_args()
    export_demo(args.results, args.out)


if __name__ == "__main__":
    main()

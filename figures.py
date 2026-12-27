import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec
import numpy as np

LETTERS = [chr(ord("A") + i) for i in range(26)]
FAMILY_ORDER = ["flow", "vae"]
FAMILY_LABELS = {"flow": "Flow", "vae": "VAE"}
SHARE_COLORS = {
    0.0: "#ec4647",
    0.01: "#f2a600",
    0.05: "#00b894",
    0.10: "#257de0",
}

TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID_COLOR = "#e7e7e7"
SPINE_COLOR = "#cccccc"
DPI = 160


def apply_style():
    plt.rcParams.update({
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "savefig.facecolor": "#ffffff",
        "text.color": TEXT_PRIMARY,
        "axes.labelcolor": TEXT_PRIMARY,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "axes.edgecolor": SPINE_COLOR,
        "axes.linewidth": 0.7,
        "grid.color": GRID_COLOR,
        "grid.linewidth": 0.6,
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
    })


def clean_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE_COLOR)
    ax.spines["bottom"].set_color(SPINE_COLOR)
    ax.tick_params(length=3, width=0.6, color=SPINE_COLOR)


def share_color(share):
    for k, v in SHARE_COLORS.items():
        if abs(share - k) < 1e-6:
            return v
    return TEXT_SECONDARY


def format_share(share):
    pct = share * 100.0
    if abs(pct - round(pct)) < 1e-6:
        return f"{int(round(pct))}%"
    return f"{pct:.2g}%"


def load_results(results_dir):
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
        family = str(data["family"])
        share = float(data["share"])
        seed = int(data["seed"])
        data["_name"] = path.stem
        conditions[(family, share)][seed] = data

    return readers, conditions


def common_generations(seed_map):
    if not seed_map:
        return []
    sets = [{int(r["generation"]) for r in d["generations"]} for d in seed_map.values()]
    return sorted(set.intersection(*sets))


def rows_by_gen(data):
    return {int(r["generation"]): r for r in data["generations"]}


def seed_caption(conditions, families=None, shares=None):
    counts = []
    for (fam, sh), smap in sorted(conditions.items()):
        if families is not None and fam not in families:
            continue
        if shares is not None and not any(abs(sh - s) < 1e-6 for s in shares):
            continue
        counts.append(len(smap))
    if not counts:
        return ""
    lo, hi = min(counts), max(counts)
    if lo == hi:
        noun = "seed" if lo == 1 else "seeds"
        return f"Based on {lo} {noun} per condition."
    return f"Based on {lo} to {hi} seeds per condition."


def place_non_overlapping_y(targets, y_min, y_max, min_gap):
    if not targets:
        return []
    order = sorted(range(len(targets)), key=lambda i: targets[i])
    placed = [targets[i] for i in order]
    for idx in range(1, len(placed)):
        if placed[idx] - placed[idx - 1] < min_gap:
            placed[idx] = placed[idx - 1] + min_gap
    if placed[-1] > y_max:
        shift = placed[-1] - y_max
        placed = [y - shift for y in placed]
        for idx in range(len(placed) - 2, -1, -1):
            if placed[idx + 1] - placed[idx] < min_gap:
                placed[idx] = placed[idx + 1] - min_gap
    if placed[0] < y_min:
        placed[0] = y_min
        for idx in range(1, len(placed)):
            if placed[idx] - placed[idx - 1] < min_gap:
                placed[idx] = placed[idx - 1] + min_gap
    out = [0.0] * len(targets)
    for pos, orig_idx in enumerate(order):
        out[orig_idx] = placed[pos]
    return out


def average_ranks(values):
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and arr[order[j + 1]] == arr[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def spearman_corr(x, y):
    rx = average_ranks(x)
    ry = average_ranks(y)
    dx = rx - rx.mean()
    dy = ry - ry.mean()
    denom = np.sqrt(np.sum(dx * dx) * np.sum(dy * dy))
    if denom == 0.0:
        return 0.0, rx, ry
    return float(np.sum(dx * dy) / denom), rx, ry


def spearman_permutation_p(x, y, n_perm=10000, seed=0):
    obs, rx, ry = spearman_corr(x, y)
    dx = rx - rx.mean()
    dy = ry - ry.mean()
    denom = np.sqrt(np.sum(dx * dx) * np.sum(dy * dy))
    if denom == 0.0:
        return obs, 1.0, rx, ry
    rng = np.random.default_rng(seed)
    count = 0
    threshold = abs(obs) - 1e-12
    for _ in range(n_perm):
        perm_dy = rng.permutation(dy)
        r = float(np.sum(dx * perm_dy) / denom)
        if abs(r) >= threshold:
            count += 1
    p_val = (count + 1) / (n_perm + 1)
    return obs, float(p_val), rx, ry


def loss_times_for_condition(seed_map, real):
    """First generation where a letter is read less than half as often as real ones."""
    gens = common_generations(seed_map)
    if not gens:
        return [], []
    n_gens = len(gens)
    mean_read = np.zeros((n_gens, 26), dtype=float)
    for d in seed_map.values():
        rmap = rows_by_gen(d)
        for gi, g in enumerate(gens):
            mean_read[gi] += np.asarray(rmap[g]["read"], dtype=float)
    mean_read /= len(seed_map)
    never_val = gens[-1] + 1
    times = []
    for c in range(26):
        lost = next((gens[gi] for gi in range(n_gens) if mean_read[gi, c] < 0.5 * real[c]), never_val)
        times.append(lost)
    return times, gens


def plot_headline(results_dir, conditions, out_dir, family="flow", filename="headline.png"):
    key = (family, 0.0)
    if key not in conditions or 0 not in conditions[key]:
        return
    data = conditions[key][0]
    npz_path = Path(results_dir) / "samples" / f"{data['_name']}.npz"
    if not npz_path.exists():
        return
    with np.load(npz_path) as z:
        samples = z["samples"]
    n_avail = samples.shape[0]
    target_gens = [0, 1, 2, 5, 10, 20]
    gens = [g for g in target_gens if g < n_avail]
    if not gens:
        gens = [0]
    elif (n_avail - 1) not in gens and (n_avail - 1) < 20:
        gens.append(n_avail - 1)

    n_rows = len(gens)
    fig = plt.figure(figsize=(9.0, 1.35 + n_rows * 0.36), dpi=DPI)
    gs = GridSpec(n_rows, 26, figure=fig, left=0.075, right=0.985, top=0.80, bottom=0.12,
                  wspace=0.06, hspace=0.10)

    for r_idx, g in enumerate(gens):
        for c in range(26):
            ax = fig.add_subplot(gs[r_idx, c])
            ax.imshow(255 - samples[g, c, 0], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor(GRID_COLOR)
                spine.set_linewidth(0.5)
            if r_idx == 0:
                ax.set_title(LETTERS[c], fontsize=8.5, pad=3, color=TEXT_PRIMARY, fontweight="normal")
            if c == 0:
                ax.set_ylabel(f"Gen {g}", fontsize=8.0, rotation=0, ha="right", va="center",
                              labelpad=6, color=TEXT_SECONDARY)

    n_seeds = len(conditions[key])
    fig.suptitle(f"The same drawing in each generation ({FAMILY_LABELS[family]}, 0% real letters)",
                 x=0.075, y=0.95, ha="left", fontsize=11.0, fontweight="semibold", color=TEXT_PRIMARY)
    fig.text(0.075, 0.025,
             f"One fixed drawing per letter from seed 0 ({n_seeds} {'seed' if n_seeds == 1 else 'seeds'} available for this condition).",
             fontsize=8.0, color=TEXT_SECONDARY)
    fig.savefig(out_dir / filename, dpi=DPI)
    plt.close(fig)


def plot_metric_curves(readers, conditions, out_dir, metric_key, filename, title, ylabel,
                       is_percent=True, ref_value=None, ref_label=None):
    families = [f for f in FAMILY_ORDER if any(fam == f for fam, _ in conditions)]
    if not families:
        return
    shares = sorted({sh for _, sh in conditions})

    fig, axes = plt.subplots(1, len(families), figsize=(9.0, 4.0), dpi=DPI, sharey=True)
    if len(families) == 1:
        axes = [axes]

    y_max_seen = 1.0
    for ax, family in zip(axes, families):
        clean_axes(ax)
        ax.set_title(FAMILY_LABELS.get(family, family.title()), loc="left", pad=8,
                     fontweight="semibold", color=TEXT_PRIMARY)
        ax.grid(axis="y", color=GRID_COLOR, linewidth=0.6)
        ax.set_axisbelow(True)

        max_g_panel = 0
        endpoints = []
        for share in shares:
            smap = conditions.get((family, share))
            if not smap:
                continue
            gens = common_generations(smap)
            if not gens:
                continue
            max_g_panel = max(max_g_panel, gens[-1])
            color = share_color(share)
            seed_curves = []
            for seed in sorted(smap):
                rmap = rows_by_gen(smap[seed])
                vals = [float(np.mean(rmap[g][metric_key])) for g in gens]
                seed_curves.append(vals)
                ax.plot(gens, vals, color=color, linewidth=0.85, alpha=0.28, zorder=2)
            mean_curve = np.mean(seed_curves, axis=0)
            y_max_seen = max(y_max_seen, float(np.max(mean_curve)))
            ax.plot(gens, mean_curve, color=color, linewidth=2.1, zorder=3)
            ax.scatter([gens[-1]], [mean_curve[-1]], color=color, s=16, zorder=4)
            endpoints.append((gens[-1], float(mean_curve[-1]), format_share(share), color))

        if ref_value is not None:
            ax.axhline(ref_value, color=TEXT_SECONDARY, linestyle="--", linewidth=1.0, zorder=1)
            if ref_label:
                ax.text(0.2, ref_value + (0.02 if is_percent else 0.025), ref_label,
                        fontsize=7.8, color=TEXT_SECONDARY, ha="left", va="bottom")

        ax.set_xlabel("Generation")
        x_pad = max(2.8, max_g_panel * 0.22)
        ax.set_xlim(-0.3, max_g_panel + x_pad)
        if max_g_panel >= 5:
            step = 5 if max_g_panel >= 15 else max(1, max_g_panel // 4)
            ticks = list(range(0, max_g_panel + 1, step))
            if max_g_panel not in ticks:
                ticks.append(max_g_panel)
            ax.set_xticks(ticks)

        y_top = 1.05 if is_percent else max(1.12, y_max_seen + 0.1)
        ax.set_ylim(0.0, y_top)
        if is_percent:
            ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
            ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])

        if endpoints:
            min_gap = 0.068 * y_top
            target_ys = [ep[1] for ep in endpoints]
            placed_ys = place_non_overlapping_y(target_ys, 0.04 * y_top, y_top - 0.04 * y_top, min_gap)
            label_x = max_g_panel + max(0.7, max_g_panel * 0.045)
            for (end_x, end_y, text, _color), ly in zip(endpoints, placed_ys):
                if abs(ly - end_y) > 0.015 * y_top:
                    ax.plot([end_x + 0.15, label_x - 0.15], [end_y, ly],
                            color=SPINE_COLOR, linewidth=0.6, zorder=2)
                ax.text(label_x, ly, text, fontsize=8.2, color=TEXT_PRIMARY,
                        va="center", ha="left")
            ax.text(label_x, y_top - 0.005 * y_top, "Real share", fontsize=7.6,
                    color=TEXT_SECONDARY, va="top", ha="left")

    axes[0].set_ylabel(ylabel)
    fig.suptitle(title, x=0.075, y=0.96, ha="left", fontsize=11.0, fontweight="semibold", color=TEXT_PRIMARY)
    fig.text(0.075, 0.02,
             f"{seed_caption(conditions, families=families)} Thin lines show individual seeds; thick lines show the mean.",
             fontsize=8.0, color=TEXT_SECONDARY)
    fig.subplots_adjust(left=0.075, right=0.98, top=0.82, bottom=0.18, wspace=0.14)
    fig.savefig(out_dir / filename, dpi=DPI)
    plt.close(fig)


def plot_letters_heatmap(conditions, out_dir):
    families = [f for f in FAMILY_ORDER if (f, 0.0) in conditions]
    if not families:
        return
    blue_cmap = LinearSegmentedColormap.from_list(
        "single_hue_blue", ["#f5f9fe", "#c6def8", "#74b0ec", "#257de0", "#103e73"]
    )

    fig, axes = plt.subplots(1, len(families), figsize=(9.0, 6.2), dpi=DPI)
    if len(families) == 1:
        axes = [axes]

    im = None
    for ax, family in zip(axes, families):
        smap = conditions[(family, 0.0)]
        gens = common_generations(smap)
        mat = np.zeros((26, len(gens)), dtype=float)
        for d in smap.values():
            rmap = rows_by_gen(d)
            for gi, g in enumerate(gens):
                mat[:, gi] += np.asarray(rmap[g]["read"], dtype=float)
        mat /= len(smap)

        order = np.argsort(-mat.mean(axis=1), kind="mergesort")
        mat_sorted = mat[order]
        letter_labels = [LETTERS[i] for i in order]

        im = ax.imshow(mat_sorted, aspect="auto", cmap=blue_cmap, vmin=0.0, vmax=1.0,
                       interpolation="nearest")
        ax.set_title(FAMILY_LABELS.get(family, family.title()), loc="left", pad=8,
                     fontweight="semibold", color=TEXT_PRIMARY)
        ax.set_yticks(range(26))
        ax.set_yticklabels(letter_labels, fontsize=8.0, color=TEXT_PRIMARY)
        if len(gens) > 1:
            step = 5 if gens[-1] >= 15 else max(1, gens[-1] // 4)
            tick_positions = [i for i, g in enumerate(gens) if g % step == 0 or g == gens[-1]]
            ax.set_xticks(tick_positions)
            ax.set_xticklabels([str(gens[i]) for i in tick_positions])
        else:
            ax.set_xticks([0])
            ax.set_xticklabels([str(gens[0])])
        ax.set_xlabel("Generation")
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=2.5, width=0.6, color=SPINE_COLOR)

    fig.subplots_adjust(left=0.06, right=0.89, top=0.88, bottom=0.11, wspace=0.18)
    cax = fig.add_axes([0.915, 0.16, 0.016, 0.67])
    cbar = fig.colorbar(im, cax=cax)
    cbar.outline.set_edgecolor(SPINE_COLOR)
    cbar.outline.set_linewidth(0.6)
    cbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
    cbar.set_ticklabels(["0%", "25%", "50%", "75%", "100%"])
    cbar.set_label("Mean read share", fontsize=8.5, color=TEXT_PRIMARY)

    fig.suptitle("Per-letter read share over generations (0% real letters)",
                 x=0.06, y=0.96, ha="left", fontsize=11.0, fontweight="semibold", color=TEXT_PRIMARY)
    fig.text(0.06, 0.02,
             f"Letters sorted by mean read share across all shown generations. {seed_caption(conditions, families=families, shares=[0.0])}",
             fontsize=8.0, color=TEXT_SECONDARY)
    fig.savefig(out_dir / "letters.png", dpi=DPI)
    plt.close(fig)


def mean_read_level(seed_map):
    """Per letter: read share, averaged over seeds and all generations after the first."""
    gens = common_generations(seed_map)[1:]
    return np.mean([[rows_by_gen(d)[g]["read"] for g in gens]
                    for d in seed_map.values()], axis=(0, 1))


def plot_order(readers, conditions, out_dir):
    if ("flow", 0.0) not in conditions or ("vae", 0.0) not in conditions:
        return None
    real = np.asarray(readers["read"])
    flow_times = mean_read_level(conditions[("flow", 0.0)]) / real
    vae_times = mean_read_level(conditions[("vae", 0.0)]) / real
    rho, p_val, rx, ry = spearman_permutation_p(flow_times, vae_times, n_perm=10000, seed=0)

    fig, ax = plt.subplots(figsize=(9.0, 5.8), dpi=DPI)
    clean_axes(ax)
    ax.grid(True, color=GRID_COLOR, linewidth=0.6)
    ax.set_axisbelow(True)

    ax.plot([1, 26], [1, 26], color=SPINE_COLOR, linestyle="--", linewidth=0.9, zorder=1)
    ax.scatter(rx, ry, color="#257de0", s=26, zorder=3, edgecolors="#ffffff", linewidths=0.5)

    # Greedy non-overlapping label placement in data coordinates
    placed_boxes = []
    candidate_offsets = [
        (0.45, 0.35), (0.45, -0.45), (-0.55, 0.35), (-0.55, -0.45),
        (0.0, 0.65), (0.0, -0.70), (0.85, 0.0), (-0.90, 0.0),
        (0.75, 0.70), (-0.80, 0.70), (0.75, -0.75), (-0.80, -0.75),
        (1.20, 0.40), (-1.25, 0.40), (1.20, -0.45), (-1.25, -0.45),
        (0.40, 1.10), (-0.45, 1.10), (0.40, -1.15), (-0.45, -1.15),
        (1.55, 0.85), (-1.60, 0.85), (1.55, -0.85), (-1.60, -0.85),
    ]
    bw, bh = 0.95, 0.95

    def overlaps(cx, cy):
        if cx < 0.4 or cx > 26.8 or cy < 0.4 or cy > 26.8:
            return True
        for px, py in placed_boxes:
            if abs(cx - px) < bw and abs(cy - py) < bh:
                return True
        for i in range(26):
            if abs(cx - rx[i]) < 0.55 and abs(cy - ry[i]) < 0.55:
                return True
        return False

    order = sorted(range(26), key=lambda i: (rx[i], ry[i]))
    for idx in order:
        x0, y0 = float(rx[idx]), float(ry[idx])
        chosen = None
        for dx, dy in candidate_offsets:
            if not overlaps(x0 + dx, y0 + dy):
                chosen = (x0 + dx, y0 + dy)
                break
        if chosen is None:
            for radius in np.linspace(1.2, 3.2, 10):
                for angle in np.linspace(0, 2 * np.pi, 16, endpoint=False):
                    cx, cy = x0 + radius * np.cos(angle), y0 + radius * np.sin(angle)
                    if not overlaps(cx, cy):
                        chosen = (cx, cy)
                        break
                if chosen is not None:
                    break
        if chosen is None:
            chosen = (x0 + 0.5, y0 + 0.5)
        lx, ly = chosen
        placed_boxes.append((lx, ly))
        dist = np.hypot(lx - x0, ly - y0)
        if dist > 0.72:
            ax.plot([x0, lx], [y0, ly], color=SPINE_COLOR, linewidth=0.55, zorder=2)
        ax.text(lx, ly, LETTERS[idx], fontsize=8.5, fontweight="normal",
                color=TEXT_PRIMARY, ha="center", va="center", zorder=4)

    ax.set_xlim(0, 27.3)
    ax.set_ylim(0, 27.3)
    ax.set_xticks([1, 5, 10, 15, 20, 26])
    ax.set_yticks([1, 5, 10, 15, 20, 26])
    ax.set_xlabel("Flow rank (1 = least readable letter)")
    ax.set_ylabel("VAE rank (1 = least readable letter)")
    ax.set_aspect("equal", adjustable="box")

    p_str = f"p = {p_val:.4f}" if p_val >= 0.0001 else "p < 0.0001"
    fig.suptitle("Do both models struggle with the same letters? (0% real letters)",
                 x=0.16, y=0.96, ha="left", fontsize=11.0, fontweight="semibold", color=TEXT_PRIMARY)
    fig.text(0.16, 0.02,
             f"Rank correlation {rho:.2f} ({p_str}). {seed_caption(conditions, families=['flow', 'vae'], shares=[0.0])}",
             fontsize=8.0, color=TEXT_SECONDARY)
    fig.subplots_adjust(left=0.16, right=0.88, top=0.88, bottom=0.13)
    fig.savefig(out_dir / "order.png", dpi=DPI)
    plt.close(fig)
    return {"rho": rho, "p": p_val}


def last_gen_confusion_summary(seed_map):
    gens = common_generations(seed_map)
    if not gens:
        return None, []
    last_g = gens[-1]
    total_conf = np.zeros((26, 26), dtype=float)
    for d in seed_map.values():
        rmap = rows_by_gen(d)
        total_conf += np.asarray(rmap[last_g]["confusion"], dtype=float)
    entries = []
    for c in range(26):
        row = total_conf[c]
        row_sum = float(row.sum())
        if row_sum <= 0:
            entries.append((LETTERS[c], 0.0, False))
            continue
        top_idx = int(np.argmax(row))
        top_share = float(row[top_idx] / row_sum)
        entries.append((LETTERS[top_idx], top_share, top_idx != c))
    return last_g, entries


def plot_becomes(results_dir, conditions, out_dir):
    families = [f for f in FAMILY_ORDER if (f, 0.0) in conditions]
    if not families:
        return

    fig = plt.figure(figsize=(9.0, 5.2), dpi=DPI)
    n_fams = len(families)
    outer = GridSpec(1, n_fams, figure=fig, left=0.04, right=0.97, top=0.88, bottom=0.09, wspace=0.10)

    gen_notes = []
    for f_idx, family in enumerate(families):
        smap = conditions[(family, 0.0)]
        last_g, entries = last_gen_confusion_summary(smap)
        gen_notes.append(f"{FAMILY_LABELS.get(family, family.title())} gen {last_g}")

        sample_seed = 0 if 0 in smap else sorted(smap)[0]
        npz_path = Path(results_dir) / "samples" / f"{smap[sample_seed]['_name']}.npz"
        last_imgs = None
        if npz_path.exists():
            with np.load(npz_path) as z:
                arr = z["samples"]
                if last_g < arr.shape[0]:
                    last_imgs = arr[last_g, :, 0]

        sub = outer[0, f_idx].subgridspec(14, 2, wspace=0.10, hspace=0.06)

        # Family header
        ax_hdr = fig.add_subplot(sub[0, :])
        ax_hdr.set_xlim(0, 1)
        ax_hdr.set_ylim(0, 1)
        ax_hdr.axis("off")
        ax_hdr.text(0.0, 0.55, f"{FAMILY_LABELS.get(family, family.title())} (generation {last_g})",
                    fontsize=10.0, fontweight="semibold", color=TEXT_PRIMARY, va="center",
                    transform=ax_hdr.transAxes)
        ax_hdr.plot([0, 1], [0.08, 0.08], color=SPINE_COLOR, linewidth=0.7, transform=ax_hdr.transAxes)

        for col_half in range(2):
            for row_i in range(13):
                c = col_half * 13 + row_i
                ax = fig.add_subplot(sub[row_i + 1, col_half])
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1)
                ax.axis("off")

                # Subtle bottom hairline
                ax.plot([0, 0.98], [0.02, 0.02], color=GRID_COLOR, linewidth=0.5)

                # Letter label
                ax.text(0.02, 0.52, LETTERS[c], fontsize=8.5, fontweight="semibold",
                        color=TEXT_PRIMARY, ha="left", va="center")

                # Inset image of last fixed drawing
                if last_imgs is not None:
                    iax = ax.inset_axes([0.14, 0.08, 0.22, 0.84])
                    iax.imshow(255 - last_imgs[c], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
                    iax.set_xticks([])
                    iax.set_yticks([])
                    for sp in iax.spines.values():
                        sp.set_edgecolor(GRID_COLOR)
                        sp.set_linewidth(0.5)

                top_letter, top_share, changed = entries[c]
                pct_text = f"{top_share * 100:.0f}%"
                if changed:
                    label_text = f"-> {top_letter}  {pct_text}"
                    color = TEXT_PRIMARY
                    weight = "normal"
                else:
                    label_text = f"{top_letter}  {pct_text}"
                    color = TEXT_SECONDARY
                    weight = "normal"
                ax.text(0.41, 0.52, label_text, fontsize=8.3, color=color,
                        fontweight=weight, ha="left", va="center")

    fig.suptitle("Top reader answer at the final generation (0% real letters)",
                 x=0.04, y=0.95, ha="left", fontsize=11.0, fontweight="semibold", color=TEXT_PRIMARY)
    fig.text(0.04, 0.02,
             f"Arrows mark letters whose top reader answer changed. Drawings from seed 0; shares summed across all seeds. {seed_caption(conditions, families=families, shares=[0.0])}",
             fontsize=8.0, color=TEXT_SECONDARY)
    fig.savefig(out_dir / "becomes.png", dpi=DPI)
    plt.close(fig)


def write_results_md(readers, conditions, order_stats, md_path):
    md_path = Path(md_path)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Results summary", ""]

    if readers is not None:
        lines.append("## Reader baseline on real letters")
        lines.append("")
        lines.append("| Metric | Mean across 26 letters |")
        lines.append("| --- | --- |")
        lines.append(f"| Primary reader (CNN) read share | {np.mean(readers['read']) * 100:.1f}% |")
        lines.append(f"| Secondary reader (MLP) read share | {np.mean(readers['read2']) * 100:.1f}% |")
        lines.append(f"| Primary reader mean confidence | {np.mean(readers['conf']) * 100:.1f}% |")
        lines.append("")

    lines.append("## Summary by model family and real share")
    lines.append("")
    lines.append("| Family | Real share | Seeds | Common gens | Gen 0 read | Final read | Final spread | Lost letters |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")

    families = [f for f in FAMILY_ORDER if any(fam == f for fam, _ in conditions)]
    shares = sorted({sh for _, sh in conditions})
    for family in families:
        for share in shares:
            smap = conditions.get((family, share))
            if not smap:
                continue
            gens = common_generations(smap)
            if not gens:
                continue
            g0, gl = gens[0], gens[-1]
            r0 = np.mean([np.mean(rows_by_gen(d)[g0]["read"]) for d in smap.values()])
            rl = np.mean([np.mean(rows_by_gen(d)[gl]["read"]) for d in smap.values()])
            sl = np.mean([np.mean(rows_by_gen(d)[gl]["spread"]) for d in smap.values()])
            times, _ = loss_times_for_condition(smap, readers["read"])
            n_lost = sum(1 for t in times if t <= gl)
            lines.append(
                f"| {FAMILY_LABELS.get(family, family)} | {format_share(share)} | {len(smap)} | "
                f"0..{gl} | {r0 * 100:.1f}% | {rl * 100:.1f}% | {sl:.2f} | {n_lost} / 26 |"
            )
    lines.append("")

    if order_stats is not None:
        p_str = f"{order_stats['p']:.4f}" if order_stats["p"] >= 0.0001 else "< 0.0001"
        lines.append("## Do both models lose the same letters? (0% real letters)")
        lines.append("")
        lines.append("| Comparison | Spearman rho | Permutation p |")
        lines.append("| --- | --- | --- |")
        lines.append(f"| Flow vs VAE | {order_stats['rho']:.3f} | {p_str} |")
        lines.append("")

    for family in families:
        smap = conditions.get((family, 0.0))
        if not smap:
            continue
        gens = common_generations(smap)
        if not gens:
            continue
        g0, gl = gens[0], gens[-1]
        times, _ = loss_times_for_condition(smap, readers["read"])
        _, becomes = last_gen_confusion_summary(smap)
        r0_vec = np.mean([rows_by_gen(d)[g0]["read"] for d in smap.values()], axis=0)
        rl_vec = np.mean([rows_by_gen(d)[gl]["read"] for d in smap.values()], axis=0)

        lines.append(f"## Per-letter breakdown: {FAMILY_LABELS.get(family, family)} (0% real letters, {len(smap)} seeds)")
        lines.append("")
        lines.append("| Letter | Gen 0 read | Final read | Time of loss | Final top answer |")
        lines.append("| --- | --- | --- | --- | --- |")
        for c in range(26):
            tol = str(times[c]) if times[c] <= gl else "never"
            top_l, top_s, _ = becomes[c]
            lines.append(
                f"| {LETTERS[c]} | {r0_vec[c] * 100:.1f}% | {rl_vec[c] * 100:.1f}% | "
                f"{tol} | {top_l} ({top_s * 100:.0f}%) |"
            )
        lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description="Generate figures and results tables.")
    p.add_argument("--results", default="results", help="Directory with result JSON and samples NPZ files.")
    p.add_argument("--out", default="figures", help="Output directory for PNG figures.")
    p.add_argument("--report", default=None, help="Output path for Markdown summary tables.")
    args = p.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.report is not None:
        report_path = Path(args.report)
    elif Path(args.out) == Path("figures"):
        report_path = Path("docs/results.md")
    else:
        report_path = out_dir / "results.md"

    apply_style()
    readers, conditions = load_results(args.results)
    if not conditions:
        raise SystemExit(f"No result files found in {args.results}")

    real_read_mean = float(np.mean(readers["read"])) if readers is not None else None

    plot_headline(args.results, conditions, out_dir)
    plot_headline(args.results, conditions, out_dir, "vae", "headline_vae.png")
    plot_metric_curves(
        readers, conditions, out_dir,
        metric_key="read",
        filename="decay.png",
        title="Mean read share over generations",
        ylabel="Mean read share",
        is_percent=True,
        ref_value=real_read_mean,
        ref_label="Real letters" if real_read_mean is not None else None,
    )
    plot_letters_heatmap(conditions, out_dir)
    order_stats = plot_order(readers, conditions, out_dir)
    plot_becomes(args.results, conditions, out_dir)
    plot_metric_curves(
        readers, conditions, out_dir,
        metric_key="spread",
        filename="spread.png",
        title="Within-letter spread over generations",
        ylabel="Relative spread (real = 1.0)",
        is_percent=False,
        ref_value=1.0,
        ref_label="Real letters",
    )
    write_results_md(readers, conditions, order_stats, report_path)
    print(f"Wrote figures to {out_dir} and tables to {report_path}")


if __name__ == "__main__":
    main()

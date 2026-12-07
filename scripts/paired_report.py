"""Rebuild paired-window reports and figures from model predictions or archived participant confusion counts."""

import argparse
import csv
import json
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


MODELS = ("REVE", "EEGNet")
SEEDS = (0, 1, 2)
WINDOWS = ("0s4s", "1s5s")
SPLITS = ("val", "test")
CLASSES = ("Left fist", "Right fist", "Both fists", "Both feet")
COUNT_FIELDS = [f"pred_{c}" for c in range(len(CLASSES))]
REPEAT = ("REVE", "1s5s", "repeat2")


def collect(root):
    """Validate trial alignment and archived metrics before reducing to per-person confusion matrices."""
    with (root / "trials.csv").open() as f:
        trials = [r for r in csv.DictReader(f) if r["status"] == "paired"]
    rows = []
    for model, window in product(MODELS, WINDOWS):
        folder = root / window / ("reve" if model == "REVE" else "eegnet/eegnet-17k_pos-mlp_hard")
        runs = [(str(s), folder / f"seed{s}") for s in SEEDS]
        if (model, window) == REPEAT[:2] and (folder / "repeats/seed2/predictions.npz").is_file():
            runs.append((REPEAT[2], folder / "repeats/seed2"))
        for seed, path in runs:
            metrics = (
                json.loads((path / "plots/summary.json").read_text())["metrics_T1"]
                if model == "REVE"
                else json.loads((path / "metrics.json").read_text())
            )
            with np.load(path / "predictions.npz") as z:
                for split in SPLITS:
                    cohort = [r for r in trials if r["split"] == split]
                    keys = [r["key"] for r in cohort]
                    labels = np.array([int(r["label"]) for r in cohort])
                    if len(set(keys)) != len(keys) or not np.array_equal(keys, z[f"{split}_keys"]):
                        raise ValueError(f"{path}: {split} keys disagree with the manifest")
                    logits = z[f"{split}_logits"]
                    if (
                        not np.array_equal(labels, z[f"{split}_labels"])
                        or logits.shape != (len(keys), 4)
                        or not np.isfinite(logits).all()
                    ):
                        raise ValueError(f"{path}: invalid {split} predictions or labels")
                    subjects, index = np.unique([key[:4] for key in keys], return_inverse=True)
                    counts = np.zeros((len(subjects), 4, 4), dtype=int)
                    np.add.at(counts, (index, labels, logits.argmax(axis=1)), 1)
                    if metrics[split]["n"] != len(keys) or not np.isclose(
                        accuracy(counts.sum(0)), metrics[split]["balanced_acc"]
                    ):
                        raise ValueError(f"{path}: {split} balanced accuracy differs from recorded metrics")
                    for subject, matrix in zip(subjects, counts, strict=True):
                        for label, totals in enumerate(matrix):
                            rows.append(
                                dict(
                                    model=model,
                                    window=window,
                                    seed=seed,
                                    split=split,
                                    subject=subject,
                                    label=label,
                                    **dict(zip(COUNT_FIELDS, totals, strict=True)),
                                )
                            )
    return rows


def accuracy(matrix):
    return (matrix.diagonal(axis1=-2, axis2=-1) / matrix.sum(-1)).mean(-1)


def matrices(rows, split):
    by_run = {}
    for r in rows:
        if r["split"] != split:
            continue
        key = (r["model"], r["window"], str(r["seed"]))
        cells = by_run.setdefault(key, {})
        pair = (r["subject"], int(r["label"]))
        if pair in cells:
            raise ValueError(f"duplicate count for {key} {pair}")
        cells[pair] = [int(r[c]) for c in COUNT_FIELDS]
    expected = set(product(MODELS, WINDOWS, map(str, SEEDS)))
    if set(by_run) - {REPEAT} != expected:
        raise ValueError(f"{split}: expected three seeds for both models and windows")
    subjects = sorted({subject for subject, _ in next(iter(by_run.values()))})
    result = {}
    keys = list(product(subjects, range(4)))
    reference = None
    for run, cells in by_run.items():
        if set(cells) != set(keys):
            raise ValueError(f"{run}: participant or class mismatch")
        m = np.array([cells[key] for key in keys]).reshape(-1, 4, 4)
        counts = m.sum(-1)
        if (m < 0).any() or (counts <= 0).any() or (reference is not None and not np.array_equal(reference, counts)):
            raise ValueError(f"{run}: inconsistent participant/class denominators")
        result[run], reference = m, counts
    return result


def compare(out, datasets):
    lines = ["# Full REVE and supervised EEGNet on matched trials", ""]
    sensitivity = [
        "# Post-hoc sensitivity using seeds 0 and 1",
        "",
        "| Split | Model | 0–4 s | 1–5 s | Shift (pp) |",
        "|---|---|---:|---:|---:|",
    ]
    gaps = []
    for split, data in datasets.items():
        subjects = len(next(iter(data.values())))
        weights = np.random.default_rng(0).multinomial(subjects, np.full(subjects, 1 / subjects), 10000)
        values, bootstrap = {}, {}
        lines += [
            f"## {split} · balanced accuracy (%)",
            "",
            "| Model and window | Seed 0 | Seed 1 | Seed 2 | Mean ± SD |",
            "|---|---:|---:|---:|---:|",
        ]
        for model, window in product(MODELS, WINDOWS):
            matrices_ = [data[model, window, str(s)] for s in SEEDS]
            scores = 100 * np.array([accuracy(m.sum(0)) for m in matrices_])
            values[model, window] = scores
            bootstrap[model, window] = np.mean(
                [100 * ((weights @ m.diagonal(axis1=1, axis2=2)) / (weights @ m.sum(2))).mean(1) for m in matrices_],
                axis=0,
            )
            cells = " | ".join(f"{v:.2f}" for v in scores)
            lines.append(f"| {model} {window} | {cells} | {scores.mean():.2f} ± {scores.std(ddof=1):.2f} |")
        lines += [
            "",
            "| Paired difference (pp) | Seed 0 | Seed 1 | Seed 2 | Mean | 95% subject bootstrap CI |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        contrasts = [((m, "1s5s"), (m, "0s4s")) for m in MODELS]
        contrasts += [(("REVE", w), ("EEGNet", w)) for w in WINDOWS]
        for a, b in contrasts:
            delta = values[a] - values[b]
            lo, hi = np.percentile(bootstrap[a] - bootstrap[b], [2.5, 97.5])
            cells = " | ".join(f"{d:+.2f}" for d in delta)
            lines.append(f"| {' '.join(a)} − {' '.join(b)} | {cells} | {delta.mean():+.2f} | [{lo:+.2f}, {hi:+.2f}] |")
        lines.append("")
        for model in MODELS:
            first, second = [values[model, w][:2].mean() for w in WINDOWS]
            sensitivity.append(f"| {split} | {model} | {first:.2f} | {second:.2f} | {second - first:+.2f} |")
        for window in WINDOWS:
            gap = (values["REVE", window][:2] - values["EEGNet", window][:2]).mean()
            gaps.append(f"| {split} | {window} | {gap:+.2f} |")
        if REPEAT in data:
            original = values["REVE", "1s5s"]
            repeat = 100 * accuracy(data[REPEAT].sum(0))
            replaced = np.r_[original[:2], repeat]
            lines += [
                (
                    f"Separate seed 2 repeat: {repeat:.2f}%. Substituting it gives "
                    f"{replaced.mean():.2f} ± {replaced.std(ddof=1):.2f}% across three seeds."
                ),
                "",
            ]
    (out / "comparison.md").write_text("\n".join(lines) + "\n")
    sensitivity.extend(["", "| Split | Window | REVE minus EEGNet (pp) |", "|---|---|---:|", *gaps])
    (out / "sensitivity_seeds_0_1.md").write_text("\n".join(sensitivity) + "\n")


def figures(out, datasets):
    colors = ("#2971b2", "#007e68", "#bc571f")
    markers = ("o", "s", "^")
    fig, grid = plt.subplots(1, 4, figsize=(12, 4.3), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.23, top=0.76, wspace=0.18)
    for ax, (split, model) in zip(grid, product(SPLITS, MODELS), strict=True):
        data = datasets[split]
        values = []
        for seed in SEEDS:
            pair = [100 * accuracy(data[model, w, str(seed)].sum(0)) for w in WINDOWS]
            values.append(pair)
            ax.plot(
                np.array([0, 1]) + (seed - 1) * 0.028,
                pair,
                color=colors[seed],
                lw=1.6,
                alpha=0.9,
                marker=markers[seed],
                ms=5,
                label=f"Seed {seed}",
            )
        ax.plot([0, 1], np.mean(values, axis=0), "D--", color="#172b40", ms=5, lw=1.4, label="Mean of original runs")
        ax.axhline(25, color="#73808d", ls=":", lw=1, label="Chance (25%)")
        if model == "REVE" and REPEAT in data:
            ax.scatter(
                1.12,
                100 * accuracy(data[REPEAT].sum(0)),
                marker="*",
                s=105,
                color=colors[2],
                edgecolor="#44230c",
                linewidth=0.7,
                zorder=5,
                label="Seed 2 repeat",
            )
        ax.set(xlim=(-0.25, 1.25), ylim=(20, 70), xticks=[0, 1], xticklabels=["0–4 s", "1–5 s"])
        ax.set_title(f"{'Validation' if split == 'val' else 'Test'} · {model}", fontsize=11)
        ax.grid(axis="y", alpha=0.15)
        ax.set_axisbelow(True)
    grid[0].set_ylabel("Balanced accuracy (%)")
    fig.suptitle(
        "Balanced accuracy by four-second window after cue onset",
        x=0.08,
        y=0.97,
        ha="left",
        fontsize=17,
        fontweight="bold",
    )
    handles, labels = grid[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=3, frameon=False)
    save_figure(fig, out, "window_shift")

    fig, axes = plt.subplots(2, 4, figsize=(13.2, 7.7), layout="constrained")
    for model, panels in zip(MODELS, axes, strict=True):
        for col, (ax, seed) in enumerate(zip(panels, ["0", "1", "2", REPEAT[2]], strict=True)):
            matrix = datasets["test"].get((model, "1s5s", seed))
            if matrix is None:
                ax.axis("off")
                continue
            totals = matrix.sum(0)
            pct = 100 * totals / totals.sum(1, keepdims=True)
            ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
            for i, j in np.ndindex(4, 4):
                ax.text(
                    j,
                    i,
                    f"{pct[i, j]:.1f}",
                    ha="center",
                    va="center",
                    fontsize=10,
                    color="white" if pct[i, j] >= 55 else "#13293a",
                )
            display = "seed 2 repeat" if seed == REPEAT[2] else f"seed {seed}"
            ax.set(title=f"{model} · {display} · {100 * accuracy(totals):.1f}%", xticks=range(4), yticks=range(4))
            ax.set_xticklabels(CLASSES, rotation=25, ha="right", fontsize=9)
            ax.set_yticklabels(CLASSES if col == 0 else [""] * 4, fontsize=9)
            ax.tick_params(length=0)
    fig.suptitle("Test confusion matrices for the 1–5 s window after cue onset", fontsize=16, fontweight="bold")
    fig.supxlabel(
        "Predicted class · Cells show percentages within each true class. Panel titles show test balanced accuracy.",
        fontsize=10,
    )
    fig.supylabel("True class", fontsize=11)
    save_figure(fig, out, "test_confusions_1s5s")


def save_figure(fig, out, stem):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{stem}.{ext}", dpi=190, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.input / "trials.csv").exists():
        rows = collect(args.input)
    else:
        with (args.input / "participant_confusions.csv").open() as f:
            rows = list(csv.DictReader(f))
    datasets = {s: matrices(rows, s) for s in SPLITS}
    with (args.out / "participant_confusions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    compare(args.out, datasets)
    figures(args.out, datasets)


if __name__ == "__main__":
    main()

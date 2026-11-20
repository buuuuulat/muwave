"""Training diagnostics and sweep overview plots: learning curves, calibration and accuracy vs model size."""

import csv
from itertools import pairwise

import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from muwave.metrics import classification_metrics


# Palette (categorical slots 1-3 of the validated reference palette, light mode) and neutral inks.
SPLIT_COLORS = {"train": "#2a78d6", "val": "#eb6834", "test": "#1baf7a"}
INK, INK_2, INK_MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, BASELINE, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"

# Sweep overview: hue = architecture family (slots 1 and 2), marker and line style = positional-encoding mode.
FAMILY_COLORS = {"eegnet": "#2a78d6", "reve": "#eb6834"}
POS_MARKERS = {"none": "o", "mlp": "s", "reve": "^"}
POS_LINESTYLES = {"none": "-", "mlp": "--", "reve": ":"}

STYLE = {
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": BASELINE,
    "axes.labelcolor": INK_2,
    "axes.titlecolor": INK,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": INK_MUTED,
    "ytick.color": INK_MUTED,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "legend.frameon": False,
    "legend.labelcolor": INK_2,
    "font.size": 9,
    "lines.linewidth": 2,
}


# HISTORY


def save_history_csv(history: list[dict], path: str):
    keys: list[str] = []
    for rec in history:
        keys += [k for k in rec if k not in keys]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(history)


# LEARNING CURVES


def _series(history, key):
    xs = [i for i, r in enumerate(history) if r.get(key) is not None and np.isfinite(r[key])]
    return xs, [history[i][key] for i in xs]


def plot_learning_curves(history: list[dict], path: str, title: str = "", best_idx: int | None = None):
    """Small multiples over epochs. Keys used when present: train_loss, {train,val}_nll,
    {train,val,test}_balanced_acc, {train,val}_mean_max_prob, {train,val}_acc (for overconfidence), lr.
    `best_idx` is the index in `history` of the saved checkpoint, marked by a vertical line.
    """
    if not history:
        return
    hist = [dict(r) for r in history]
    for r in hist:  # overconfidence = mean max prob - accuracy (0 = calibrated)
        for split in ("train", "val"):
            if r.get(f"{split}_mean_max_prob") is not None and r.get(f"{split}_acc") is not None:
                r[f"{split}_overconfidence"] = r[f"{split}_mean_max_prob"] - r[f"{split}_acc"]

    panels = [
        (
            "Loss (cross-entropy)",
            [
                ("train loss (batches)", "train_loss", SPLIT_COLORS["train"], "-"),
                ("train NLL (eval)", "train_nll", SPLIT_COLORS["train"], "--"),
                ("val NLL", "val_nll", SPLIT_COLORS["val"], "-"),
            ],
        ),
        (
            "Balanced accuracy",
            [
                ("train", "train_balanced_acc", SPLIT_COLORS["train"], "-"),
                ("val", "val_balanced_acc", SPLIT_COLORS["val"], "-"),
                ("test", "test_balanced_acc", SPLIT_COLORS["test"], "-"),
            ],
        ),
        (
            "Confidence (mean max prob)",
            [
                ("train", "train_mean_max_prob", SPLIT_COLORS["train"], "-"),
                ("val", "val_mean_max_prob", SPLIT_COLORS["val"], "-"),
            ],
        ),
        (
            "Overconfidence (mean max prob - accuracy)",
            [
                ("train", "train_overconfidence", SPLIT_COLORS["train"], "-"),
                ("val", "val_overconfidence", SPLIT_COLORS["val"], "-"),
            ],
        ),
        ("Learning rate", [("lr", "lr", INK_2, "-")]),
    ]
    panels = [(t, [s for s in ss if _series(hist, s[1])[0]]) for t, ss in panels]
    panels = [(t, ss) for t, ss in panels if ss]
    epochs = [r.get("epoch", i) for i, r in enumerate(hist)]

    with plt.rc_context(STYLE):
        ncols = 2
        nrows = int(np.ceil(len(panels) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(11, 3.1 * nrows), squeeze=False)
        for ax, (ptitle, series) in zip(axes.flat, panels):
            for label, key, color, style in series:
                xs, ys = _series(hist, key)
                xs = [epochs[i] for i in xs]
                ax.plot(xs, ys, color=color, linestyle=style, label=label)
                if len(xs) <= 40:
                    ax.plot(xs, ys, "o", color=color, markersize=3.5, markeredgecolor=SURFACE, markeredgewidth=1)
            if ptitle.startswith("Overconfidence"):
                ax.axhline(0, color=BASELINE, linewidth=1)
            if ptitle == "Learning rate":
                ax.set_yscale("log")
            if best_idx is not None:
                ax.axvline(epochs[best_idx], color=INK_MUTED, linestyle=":", linewidth=1.2)
            ax.set_title(ptitle, loc="left")
            ax.set_xlabel("epoch")
            if len(series) > 1:
                ax.legend(loc="best")
        for ax in list(axes.flat)[len(panels) :]:
            ax.axis("off")

        # the checkpoint marker is labelled on the first panel only (selective labels)
        if best_idx is not None:
            ax0 = axes.flat[0]
            ax0.text(epochs[best_idx], ax0.get_ylim()[0], " checkpoint", color=INK_MUTED, fontsize=8, va="bottom")

        if title:
            fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=11, fontweight="bold")
        fig.tight_layout()
        fig.savefig(path, dpi=130)
        plt.close(fig)


# CALIBRATION


def _reliability(probs, labels, n_bins=10):
    conf, correct = probs.max(1), probs.argmax(1) == labels
    edges = np.linspace(0, 1, n_bins + 1)
    xs, ys = [], []
    for lo, hi in pairwise(edges):
        m = (conf > lo) & (conf <= hi)
        if m.sum() >= 5:
            xs.append(conf[m].mean())
            ys.append(correct[m].mean())
    return xs, ys


def plot_calibration(splits: dict[str, dict], path: str, title: str = "", temperature: float | None = None):
    """One column per split: reliability diagram (top) and confidence histogram, correct vs wrong (bottom).

    splits: name -> {"probs": [N, C] at T=1, "labels": [N], optional "probs_t": [N, C] at `temperature`}.
    The color of a column comes from the split family in its name (train/val/test).
    """

    def color_of(name):
        return next((c for k, c in SPLIT_COLORS.items() if k in name), SPLIT_COLORS["train"])

    with plt.rc_context(STYLE):
        n = len(splits)
        fig, axes = plt.subplots(2, n, figsize=(3.7 * n, 7.0), squeeze=False)
        for j, (name, d) in enumerate(splits.items()):
            probs, labels, color = d["probs"], d["labels"], color_of(name)
            m1 = classification_metrics(probs, labels)
            lines = [
                f"T=1    acc {m1['acc']:.3f}  conf {m1['mean_max_prob']:.3f}  NLL {m1['nll']:.2f}  ECE {m1['ece']:.3f}",
            ]
            ax = axes[0, j]
            ax.plot([0, 1], [0, 1], color=BASELINE, linestyle="--", linewidth=1)
            xs, ys = _reliability(probs, labels)
            ax.plot(xs, ys, "-o", color=color, markersize=4.5, markeredgecolor=SURFACE)
            if d.get("probs_t") is not None and temperature is not None:
                mt = classification_metrics(d["probs_t"], labels)
                xs, ys = _reliability(d["probs_t"], labels)
                ax.plot(xs, ys, "--s", color=color, markersize=4.5, markeredgecolor=SURFACE)
                lines.append(
                    f"T={temperature:<5.1f}            conf {mt['mean_max_prob']:.3f}  "
                    f"NLL {mt['nll']:.2f}  ECE {mt['ece']:.3f}",
                )
            ax.set_xlim(0, 1.02)
            ax.set_ylim(0, 1.02)
            ax.set_title(f"{name} (n={len(labels)})", loc="left", pad=12 + 10 * len(lines))
            ax.text(
                0,
                1.03,
                "\n".join(lines),
                transform=ax.transAxes,
                va="bottom",
                fontsize=7,
                color=INK_2,
                family="monospace",
            )
            ax.set_xlabel("confidence (max prob)")
            ax.set_ylabel("accuracy")

            ax = axes[1, j]
            conf, correct = probs.max(1), probs.argmax(1) == labels
            bins = np.linspace(1.0 / probs.shape[1], 1.0, 21)
            w = np.full(len(conf), 1.0 / len(conf))
            ax.hist(
                conf[correct],
                bins=bins,
                weights=w[correct],
                color=color,
                edgecolor=SURFACE,
                linewidth=1,
                label="correct",
            )
            ax.hist(
                conf[~correct],
                bins=bins,
                weights=w[~correct],
                histtype="step",
                hatch="////",
                color=INK_2,
                linewidth=1.2,
                label="wrong",
            )
            ax.set_title("confidence distribution, T=1", loc="left")
            ax.set_xlabel("confidence (max prob)")
            ax.set_ylabel("fraction of samples")
            ax.legend(loc="upper left")

        # one shared legend for the line styles of the reliability diagrams (colors = splits, named in titles)
        handles = [
            plt.Line2D([], [], color=BASELINE, linestyle="--", linewidth=1, label="perfect calibration"),
            plt.Line2D([], [], color=INK_2, linestyle="-", marker="o", markersize=4.5, label="T=1"),
        ]
        if temperature is not None:
            handles.append(
                plt.Line2D(
                    [], [], color=INK_2, linestyle="--", marker="s", markersize=4.5, label=f"T={temperature:.1f}"
                )
            )
        fig.legend(handles=handles, loc="upper right", ncol=len(handles), bbox_to_anchor=(0.995, 0.995))
        if title:
            fig.suptitle(title, x=0.01, y=0.99, ha="left", color=INK, fontsize=11, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.savefig(path, dpi=130)
        plt.close(fig)


# SWEEP SUMMARY


def _format_params(n, _pos=None):
    return f"{n / 1000:g}k" if n >= 1000 else f"{n:g}"


def plot_summary(rows: list[dict], path: str, title: str = "", refs: dict[str, float] | None = None):
    """Test balanced accuracy (mean +- std over seeds) vs parameter count, one panel per training target.

    rows: one dict per (model, pos, target) with keys family, pos, target, n_params, n_seeds,
    test_balanced_acc_mean, test_balanced_acc_std (other keys are ignored).
    Panels share both axes. One line per (family, pos): hue = family, marker and line style = pos mode. Points of
    different lines are dodged slightly along x so that their error bars do not overlap.
    refs: label -> balanced accuracy, drawn as horizontal reference lines labelled at the right edge.
    """
    refs = refs or {}
    targets = list(dict.fromkeys(r["target"] for r in rows))
    lines = list(dict.fromkeys((r["family"], r["pos"]) for r in rows))
    dodge = {key: 10 ** (0.012 * (k - (len(lines) - 1) / 2)) for k, key in enumerate(lines)}
    n_seeds = sorted({r["n_seeds"] for r in rows})
    seeds = f"{n_seeds[0]}" if len(n_seeds) == 1 else f"{n_seeds[0]}-{n_seeds[-1]}"

    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(
            1,
            len(targets),
            figsize=(1.6 + 3.4 * len(targets), 4.4),
            sharex=True,
            sharey=True,
            squeeze=False,
            layout="constrained",
        )
        for ax, target in zip(axes[0], targets):
            for family, pos in lines:
                pts = sorted(
                    (r for r in rows if (r["target"], r["family"], r["pos"]) == (target, family, pos)),
                    key=lambda r: r["n_params"],
                )
                if pts:
                    ax.errorbar(
                        [r["n_params"] * dodge[family, pos] for r in pts],
                        [r["test_balanced_acc_mean"] for r in pts],
                        yerr=[r["test_balanced_acc_std"] for r in pts],
                        color=FAMILY_COLORS[family],
                        linestyle=POS_LINESTYLES[pos],
                        marker=POS_MARKERS[pos],
                        markersize=6,
                        markeredgecolor=SURFACE,
                        markeredgewidth=1,
                        elinewidth=1,
                        capsize=2.5,
                        label=f"{family}, pos {pos}",
                    )
            for value in refs.values():
                ax.axhline(value, color=INK_MUTED, linestyle="--", linewidth=1, zorder=1)
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
            ax.xaxis.set_major_formatter(FuncFormatter(_format_params))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_title(f"target: {target}", loc="left")
            ax.set_xlabel("parameters (log scale)")
        axes[0, 0].set_ylabel(f"test balanced accuracy\n(mean ± std over {seeds} seeds; chance 0.25)")

        # reference lines are labelled once, outside the right edge of the last panel: the highest one above its
        # line and the others below theirs, so that close values do not overlap
        for label, value in refs.items():
            axes[0, -1].annotate(
                f"{label} {value:.3f}",
                (1, value),
                xycoords=("axes fraction", "data"),
                xytext=(4, 2 if value == max(refs.values()) else -2),
                textcoords="offset points",
                va="bottom" if value == max(refs.values()) else "top",
                fontsize=7.5,
                color=INK_2,
            )

        # one legend for all panels (a panel may lack some lines)
        handles = {lab: h for ax in axes[0] for h, lab in zip(*ax.get_legend_handles_labels())}
        fig.legend(
            handles.values(),
            handles.keys(),
            loc="outside lower center",
            ncol=min(len(handles), 3 * len(targets)),
            handlelength=2.6,
            columnspacing=1.6,
        )
        if title:
            fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=11, fontweight="bold")
        fig.savefig(path, dpi=130)
        plt.close(fig)

"""Research figures for the three-seed 0–4 s experiments."""

import csv

import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .export import save_figure
from .hardware import esp_precision, esp_stream, esp_stream_windows, hardware_latency


WIDTH = 16 / 2.54
HARD, KD, MINI, REVE = "#426487", "#A64D1E", "#257064", "#70528B"
HARD_LABEL = "EEGNet, hard labels"
KD_LABEL = "EEGNet, distilled"
CONFIGS = ("EEGNet-8,2", "EEGNet-4k hard", "EEGNet-4k KD", "EEGNet-17k hard", "EEGNet-17k KD")
CONFIG_LABELS = (
    "EEGNet-8,2",
    "EEGNet-4k\nhard labels",
    "EEGNet-4k\ndistilled",
    "EEGNet-17k\nhard labels",
    "EEGNet-17k\ndistilled",
)
CONFIG_COLORS = (HARD, HARD, KD, HARD, KD)
ADAPT = {
    "head_only": ("Head only (4 trials)", "o"),
    "adabn": ("AdaBN (4 trials)", "s"),
    "adabn+head": ("AdaBN + head (4 trials)", "^"),
    "adabn-unlabeled-all": ("AdaBN (all unlabeled trials)", "D"),
}


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def score(row):
    return (int(row["n_params"]), 100 * float(row["test_balanced_acc_mean"]), 100 * float(row["test_balanced_acc_std"]))


def axes(height):
    fig, ax = plt.subplots(figsize=(WIDTH, height), layout="constrained")
    ax.grid(axis="y", color=".87", linewidth=0.55)
    ax.set_axisbelow(True)
    return fig, ax


def pareto(summary, output, teacher_seeds, ensemble_ba):
    fig, ax = axes(4.1)
    ax.set(
        xscale="log",
        xlim=(1e3, 1e8),
        ylim=(56, 69.1),
        xlabel="Number of parameters",
        ylabel="Test balanced accuracy (%)",
    )
    ax.set_xticks([1e3, 1e4, 1e5, 1e6, 1e7, 1e8], ["1k", "10k", "100k", "1M", "10M", "100M"])
    ax.axhline(ensemble_ba, color=REVE, linestyle="--", linewidth=1)
    ax.text(1.35e3, ensemble_ba + 0.25, f"15-teacher ensemble ({ensemble_ba:.1f}%)", color=REVE)
    # Label offsets in points keep the closely spaced small models distinguishable.
    points = [
        (("eegnet-4k", "none", "hard"), "EEGNet-8,2", (6, -5), HARD, "o"),
        (("eegnet-4k", "mlp", "hard"), "4k", (-6, -13), HARD, "o"),
        (("eegnet-4k", "mlp", "kd0.5"), "4k", (-6, 8), KD, "s"),
        (("eegnet-17k", "mlp", "hard"), "17k", (9, -8), HARD, "o"),
        (("eegnet-17k", "mlp", "kd0.5"), "17k", (8, 6), KD, "s"),
        (("reve-4k", "reve", "kd1"), "4k", (4, -36), MINI, "^"),
        (("reve-17k", "reve", "kd1"), "17k", (5, -12), MINI, "^"),
        (("reve-68k", "reve", "kd1"), "68k", (7, -2), MINI, "^"),
    ]

    def plot_point(x, y, sd, label, offset, color, marker):
        ax.errorbar(
            x,
            y,
            yerr=sd,
            fmt=marker,
            color=color,
            capsize=3.2,
            markeredgecolor="white",
            markeredgewidth=0.65,
            markersize=6,
            zorder=3,
        )
        ax.annotate(
            label,
            (x, y),
            xytext=offset,
            textcoords="offset points",
            ha="right" if offset[0] < 0 else "left",
            color=color,
        )

    for key, label, offset, color, marker in points:
        plot_point(*score(summary[key]), label, offset, color, marker)
    plot_point(69e6, 100 * teacher_seeds.mean(), 100 * teacher_seeds.std(ddof=1), "REVE-Base", (-8, 2), REVE, "D")
    x0, y0, _ = score(summary[points[0][0]])
    x1, y1, _ = score(summary[points[4][0]])
    ax.annotate(
        "", xy=(x1, y1), xytext=(x0, y0), arrowprops={"arrowstyle": "->", "shrinkA": 5, "shrinkB": 5, "color": ".35"}
    )
    ax.annotate(
        f"+{y1 - y0:.1f} pp",
        (np.sqrt(x0 * x1), (y0 + y1) / 2),
        xytext=(24, -10),
        textcoords="offset points",
        arrowprops={"arrowstyle": "-", "color": ".5", "lw": 0.65},
    )
    families = [
        (HARD_LABEL, HARD, "o"),
        (KD_LABEL, KD, "s"),
        ("MiniREVE, distilled", MINI, "^"),
        ("REVE teacher", REVE, "D"),
    ]
    handles = [Line2D([], [], color=color, marker=marker, ls="", label=label) for label, color, marker in families]
    ax.legend(
        handles=handles, loc="lower right", ncols=1, frameon=False, borderpad=0.1, handlelength=1.1, labelspacing=0.18
    )
    save_figure(fig, output, "pareto")
    plt.close(fig)


def ablation(summary, output, teacher_seeds):
    fig, ax = axes(4.05)
    groups = ["eegnet-4k", "eegnet-17k"]
    for i, (pos, target, color, hatch, label) in enumerate(
        [
            ("none", "hard", HARD, "//", "Standard filter, hard labels"),
            ("none", "kd0.5", KD, "//", "Standard filter, distilled"),
            ("mlp", "hard", HARD, "", "Coordinate filter, hard labels"),
            ("mlp", "kd0.5", KD, "", "Coordinate filter, distilled"),
        ]
    ):
        x = np.arange(2) + (i - 1.5) * 0.20
        _, means, sd = np.array([score(summary[g, pos, target]) for g in groups]).T
        ax.bar(
            x,
            means - 55,
            bottom=55,
            width=0.175,
            color=color,
            hatch=hatch,
            edgecolor="white",
            linewidth=0.45,
            yerr=sd,
            capsize=3,
            error_kw={"elinewidth": 0.8},
            label=label,
        )
        for xi, mean, err in zip(x, means, sd, strict=True):
            ax.text(xi, mean + err + 0.16, f"{mean:.1f}", ha="center")
    ref = 100 * teacher_seeds.mean()
    ax.axhline(ref, color=REVE, ls="--", linewidth=1)
    ax.text(-0.37, ref + 0.13, f"REVE-Base ({ref:.1f}%)", va="bottom", color=REVE)
    ax.set(
        ylim=(55, 66.2),
        xticks=[0, 1],
        xticklabels=["≈4k parameters", "≈17k parameters"],
        ylabel="Test balanced accuracy (%)",
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), frameon=False, labelspacing=0.24, ncols=1)
    save_figure(fig, output, "ablation")
    plt.close(fig)


def curves(data, output):
    fig, axs = plt.subplots(2, 1, figsize=(WIDTH, 4.8), sharex=True, layout="constrained")
    for target, label, color in [("hard", "Hard labels", HARD), ("kd0.5", "Distillation", KD)]:
        records = csv_rows(data / "learning_curves.csv")
        config = f"eegnet-17k_pos-mlp_{target}"
        histories = [
            [r for r in records if r["configuration"] == config and int(r["seed"]) == seed] for seed in range(3)
        ]
        if not all(histories):
            raise ValueError(f"Expected three seeds for {config}")
        epochs = np.array([[int(row["epoch"]) for row in hist] for hist in histories])
        if not np.all(epochs == epochs[0]):
            raise ValueError(f"Inconsistent epoch grids for {target}")
        for ax, metric in zip(axs, ["val_balanced_acc", "train_acc"], strict=True):
            values = 100 * np.array([[float(row[metric]) for row in hist] for hist in histories])
            ax.fill_between(epochs[0], values.min(axis=0), values.max(axis=0), color=color, alpha=0.16, linewidth=0)
            ax.plot(epochs[0], values.mean(axis=0), color=color, lw=1.25 if ax == axs[0] else 0.85, label=label)
            if ax == axs[0]:
                for history, e, curve in zip(histories, epochs, values, strict=True):
                    best = int(history[0]["best_epoch"])
                    ax.scatter(
                        best, curve[e == best], s=19, facecolor=color, edgecolor="white", linewidth=0.5, zorder=4
                    )
    for ax in axs:
        ax.grid(axis="y", color=".87", lw=0.55)
        ax.set_axisbelow(True)
        ax.set_xlim(epochs[0, 0], epochs[0, -1])
    axs[0].set_ylabel("Validation balanced\naccuracy (%)")
    axs[1].set(ylabel="Training accuracy (%)", xlabel="Epoch")
    handles, labels = axs[0].get_legend_handles_labels()
    handles.append(Line2D([], [], color=".3", marker="o", markersize=4, ls=""))
    axs[0].legend(handles, [*labels, "Selected epoch"], loc="lower right", frameon=False)
    save_figure(fig, output, "learning_curves")
    plt.close(fig)


def subjects(results, output):
    scores = {}
    for row in csv_rows(results / "per_subject_kd" / "per_participant.csv"):
        scores.setdefault(row["configuration"], {})[row["participant"]] = float(row["ba_pct"])
    before, after = scores["EEGNet-8,2"], scores["EEGNet-17k KD"]
    if before.keys() != after.keys():
        raise ValueError("Unmatched participants in the two EEGNet configurations")
    order = sorted(after, key=after.get, reverse=True)
    y = np.arange(len(order))
    base, kd = (np.array([group[s] for s in order]) for group in (before, after))
    improved = kd > base + 1e-10
    fig, ax = axes(5.6)
    ax.grid(False)
    ax.grid(axis="x", color=".9", lw=0.55)
    ax.axvline(50, ls=":", lw=1.2, color=".2")
    for mask, color, style, label in [
        (improved, ".3", "-", f"Gain in {sum(improved)} of {len(order)} participants"),
        (kd < base - 1e-10, ".58", "--", "Lower accuracy"),
    ]:
        ax.hlines(y[mask], base[mask], kd[mask], color=color, linestyle=style, lw=1.6, label=label)
    for values, color, marker, name in [(base, HARD, "o", "EEGNet-8,2"), (kd, KD, "s", "EEGNet-17k KD")]:
        ax.scatter(
            values,
            y,
            s=24,
            marker=marker,
            color=color,
            edgecolor="white",
            lw=0.45,
            zorder=3,
            label=f"{name} (mean {values.mean():.1f}%)",
        )
    teacher = scores.get("REVE-Base", {})
    if teacher:
        ax.scatter(
            [teacher.get(s, np.nan) for s in order],
            y + 0.22,
            s=16,
            marker="D",
            facecolors="none",
            edgecolors=REVE,
            lw=0.9,
            zorder=4,
            label="REVE-Base",
        )
    ax.set(
        yticks=y,
        yticklabels=order,
        ylim=(len(order) - 0.45, -0.6),
        ylabel="Participant",
        xlabel="Test balanced accuracy (%)",
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncols=2, frameon=False, labelspacing=0.35)
    save_figure(fig, output, "subjects")
    plt.close(fig)


def adapt_gain(results, output):
    rows = {(r["configuration"], r["variant"]): r for r in csv_rows(results / "adabn" / "gains.csv")}
    fig, ax = axes(3.95)
    ax.axhline(0, color=".25", lw=1)
    for i, (variant, (label, marker)) in enumerate(ADAPT.items()):
        for j, (config, color) in enumerate(zip(CONFIGS, CONFIG_COLORS, strict=True)):
            row = rows[config, variant]
            mean, low, high = (float(row[k]) for k in ("mean_pp", "low_pp", "high_pp"))
            ax.errorbar(
                j + (i - 1.5) * 0.19,
                mean,
                yerr=[[mean - low], [high - mean]],
                fmt=marker,
                color=color,
                ms=4.8,
                lw=0.9,
                capsize=2.4,
            )
    handles = [Line2D([], [], ls="", marker=marker, ms=5, color=".22", label=label) for label, marker in ADAPT.values()]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.21),
        ncols=2,
        frameon=False,
        handletextpad=0.35,
        columnspacing=1,
    )
    ax.set(
        ylabel="Change in test balanced accuracy\n(percentage points, 95% CI)",
        xticks=np.arange(len(CONFIGS)),
        xticklabels=CONFIG_LABELS,
        xlim=(-0.48, len(CONFIGS) - 0.52),
    )
    ax.tick_params(axis="x", labelsize=9.5)
    ax.yaxis.set_major_formatter("{x:.1f}")
    save_figure(fig, output, "adapt_gain")
    plt.close(fig)


def adapt_ba(results, output, teacher_seeds):
    rows = {r["configuration"]: r for r in csv_rows(results / "adabn" / "per_config.csv")}
    best = [max(ADAPT, key=lambda key: float(rows[c][key + "_pct_mean"])) for c in CONFIGS]
    fig, ax = axes(3.75)
    positions = np.arange(len(CONFIGS))
    for variants, offset, hatch in [(["before"] * len(CONFIGS), -0.18, "//"), (best, 0.18, "")]:
        means = [float(rows[c][v + "_pct_mean"]) for c, v in zip(CONFIGS, variants, strict=True)]
        sd = [float(rows[c][v + "_pct_std"]) for c, v in zip(CONFIGS, variants, strict=True)]
        ax.bar(
            positions + offset,
            np.array(means) - 56,
            bottom=56,
            width=0.32,
            color=CONFIG_COLORS,
            edgecolor="white",
            lw=0.5,
            hatch=hatch,
            yerr=sd,
            capsize=3,
            error_kw={"elinewidth": 0.9},
        )
    ref = round(100 * teacher_seeds.mean(), 1)
    ax.axhline(ref, color=REVE, ls="--", lw=1)
    ax.text(0.015, ref + 0.13, f"REVE-Base ({ref:.1f}%)", color=REVE, transform=ax.get_yaxis_transform())
    labels = list(CONFIG_LABELS)
    if len(set(best)) == 1:
        best_label = ADAPT[best[0]][0]
    else:
        best_label = "After adaptation"
        labels = [f"{label}\n{ADAPT[variant][0]}" for label, variant in zip(labels, best, strict=True)]
    handles = [
        Patch(facecolor=".45", edgecolor="white", hatch="//", label="Before adaptation"),
        Patch(facecolor=".45", edgecolor="white", label=best_label),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.21), ncols=2, frameon=False)
    ax.set(
        xticks=positions, xticklabels=labels, ylabel="Test balanced accuracy (%)\n(mean ± SD)", ylim=(56, ref + 0.65)
    )
    ax.tick_params(axis="x", labelsize=9.5)
    save_figure(fig, output, "adapt_ba")
    plt.close(fig)


def cpu_latency(results, output):
    models = ("REVE-Base", "MiniREVE-68k KD", "EEGNet-17k KD", "EEGNet-4k KD", "EEGNet-8,2")
    rows = {(r["model"], int(r["threads"])): r for r in csv_rows(results / "cpu_benchmark" / "benchmark.csv")}

    def repeats(row, metric):
        values = [float(v) for k, v in row.items() if k.startswith(metric + "_r") and v]
        if len(values) < 2 or not np.all(np.isfinite(values)):
            raise ValueError(f"Incomplete {metric} repeats for {row['model']}, {row['threads']} threads")
        return values

    latency = [[np.median(repeats(rows[m, n], "median_ms")) for m in models] for n in (1, 4)]
    peaks = [max(v for n in (1, 4) for v in repeats(rows[m, n], "delta_mb")) for m in models]
    weights = [int(rows[m, 1]["fp32_bytes"]) / 1e6 for m in models]
    fig, (left, right) = plt.subplots(1, 2, figsize=(WIDTH, 4.1), layout="constrained")
    colors = (REVE, MINI, KD, KD, HARD)
    positions = np.arange(len(models))
    for ax, values, legend, ylabel in [
        (left, latency, ("1 thread", "4 threads"), "Median latency (ms)"),
        (right, [peaks, weights], ("Peak RAM above baseline", "FP32 weights"), "Memory (MB)"),
    ]:
        smallest = np.min(values)
        if smallest <= 0:
            raise ValueError(f"Logarithmic axis requires positive data for {ylabel}")
        bottom = 10 ** np.floor(np.log10(smallest / 1.2))
        ax.set(yscale="log", ylabel=ylabel, xticks=positions)
        ax.set_ylim(bottom=bottom)
        ax.set_xticklabels(models, rotation=57, ha="right", rotation_mode="anchor", fontsize=9.5)
        ax.yaxis.set_major_formatter("{x:g}")
        ax.grid(axis="y", color=".87", lw=0.55)
        ax.set_axisbelow(True)
        for series, offset, hatch in zip(values, (-0.19, 0.19), ("", "//"), strict=True):
            ax.bar(
                positions + offset,
                np.array(series) - bottom,
                bottom=bottom,
                width=0.36,
                color=colors,
                edgecolor="white",
                lw=0.45,
                hatch=hatch,
            )
        handles = [
            Patch(facecolor=".45", edgecolor="white", hatch=h, label=label)
            for h, label in zip(("", "//"), legend, strict=True)
        ]
        ax.legend(
            handles=handles,
            bbox_to_anchor=(0, 1.01),
            loc="lower left",
            frameon=False,
            borderaxespad=0,
            labelspacing=0.22,
        )
    for limit, label in [(500, "500 ms interval"), (50, "50 ms target")]:
        left.axhline(limit, color=".3", lw=0.8, ls="--")
        left.annotate(
            label,
            (0.98, limit),
            xycoords=left.get_yaxis_transform(),
            xytext=(0, 2),
            textcoords="offset points",
            ha="right",
            va="bottom",
            fontsize=9,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.15},
        )
    left.set_ylim(top=max(500, np.max(latency)) * 1.8)
    right.set_ylim(top=max(peaks + weights) * 1.65)
    save_figure(fig, output, "cpu_latency")
    plt.close(fig)


def render(archive, research, derived, output):
    output.mkdir(parents=True, exist_ok=True)
    inputs = archive / "research_inputs"
    summary = {(r["model"], r["pos"], r["target"]): r for r in csv_rows(archive / "students_v2/summary.csv")}
    teacher = np.array([float(r["test_balanced_acc"]) for r in csv_rows(inputs / "teacher_metrics.csv")])
    ensemble = 100 * float(csv_rows(inputs / "ensemble.csv")[0]["test_balanced_acc"])
    with plt.rc_context(
        {
            "font.family": "DejaVu Serif",
            "font.size": 10.5,
            "legend.fontsize": 9.5,
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "savefig.facecolor": "white",
        }
    ):
        pareto(summary, output, teacher, ensemble)
        ablation(summary, output, teacher)
        curves(inputs, output)
        subjects(research, output)
        adapt_gain(research, output)
        adapt_ba(research, output, teacher)
        cpu_latency(research, output)
        hardware_latency(derived, output, research)
        esp_precision(derived, output)
        esp_stream(derived, output)
        esp_stream_windows(derived, output, archive)

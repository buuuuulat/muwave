"""The paper's main figures: test balanced accuracy of EEGNet and MiniREVE students against the REVE teachers.

    uv run python scripts/plot_main_figure.py runs/students_v2

Reads <exp>/summary.csv (written by `muwave.summarize`) and writes, as .png and .pdf:
    main_figure    accuracy vs parameter count, one line per variant
    main_dotplot   one row per configuration, sorted by accuracy
Color = architecture, line style and marker = position mode (as in summary.png), hollow = true labels only,
filled = distilled from the teachers. Distilled labels show the teacher's weight alpha in the target
alpha * teacher + (1 - alpha) * one_hot through a mark (*, **) explained in a footnote.
"""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from muwave.plots import FAMILY_COLORS, INK, INK_2, INK_MUTED, POS_LINESTYLES, POS_MARKERS, STYLE, SURFACE
from muwave.summarize import REFERENCES, teacher_references


# (family, pos, target) -> label, in legend order; configurations missing from the summary are skipped
SERIES = {
    ("eegnet", "none", "hard"): "EEGNet (baseline)",
    ("eegnet", "none", "kd0.5"): "EEGNet + distillation",
    ("eegnet", "mlp", "hard"): "EEGNet + electrode MLP",
    ("eegnet", "mlp", "kd0.5"): "EEGNet + electrode MLP + distillation",
    ("reve", "reve", "kd1"): "MiniREVE + REVE positions + distillation",
    ("reve", "mlp", "kd1"): "MiniREVE + electrode MLP + distillation",
}
SUBTITLE = "Distilling REVE into small students on PhysioNet-MI (20 unseen test subjects)"
# distillation targets -> the mark after "distillation" in the labels, explained in the figure's footnote
MARKS = {"kd0.5": "*", "kd1": "**"}


def label(key: tuple[str, str, str]) -> str:
    return SERIES[key] + MARKS.get(key[2], "")


def note() -> str:
    """Footnote for the marks: what each distillation target is made of."""
    parts = []
    for target, mark in MARKS.items():
        teacher = float(target[2:])
        mix = f"{teacher:.0%} teacher probabilities" + (f" + {1 - teacher:.0%} true labels" if teacher < 1 else "")
        parts.append(f"{mark} trained on {mix}")
    return "distillation:   " + "   ".join(parts)


def series_rows(rows: list[dict]) -> list[tuple[tuple[str, str, str], str, dict]]:
    """(series key, label, summary row) for every configuration that belongs to a series."""
    out = []
    for key in SERIES:
        for r in rows:
            if (r["family"], r["pos"], r["target"]) == key:
                out.append((key, label(key), r))
    return out


def marker_style(family: str, pos: str, target: str) -> dict:
    color = FAMILY_COLORS[family]
    return {
        "color": color,
        "marker": POS_MARKERS[pos],
        "markersize": 7,
        "markerfacecolor": SURFACE if target == "hard" else color,
        "markeredgecolor": color,
        "markeredgewidth": 1.5,
        "elinewidth": 1.2,
        "capsize": 2.5,
    }


def plot_lines(rows: list[dict], seeds: str, path: Path, refs: dict[str, float]):
    fig, ax = plt.subplots(figsize=(7.6, 5.0), layout="constrained")
    for family, pos, target in SERIES:
        pts = sorted(
            (r for r in rows if (r["family"], r["pos"], r["target"]) == (family, pos, target)),
            key=lambda r: int(r["n_params"]),
        )
        if pts:
            ax.errorbar(
                [int(r["n_params"]) for r in pts],
                [float(r["test_balanced_acc_mean"]) for r in pts],
                yerr=[float(r["test_balanced_acc_std"]) for r in pts],
                linestyle=POS_LINESTYLES[pos],
                label=label((family, pos, target)),
                **marker_style(family, pos, target),
            )
    for name, value in refs.items():
        ax.axhline(value, color=INK_MUTED, linestyle="--", linewidth=1, zorder=1)
        ax.annotate(
            f"{name} {value:.3f}",
            (0.01, value),
            xycoords=("axes fraction", "data"),
            xytext=(0, 3),
            textcoords="offset points",
            fontsize=7.5,
            color=INK_2,
        )
    ax.set_xscale("log")
    ax.set_xlim(3000, 90000)
    ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda n, _: f"{n / 1000:g}k"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("student parameters (log scale); the REVE-Base teacher has 69M")
    # the footnote goes above the legend: a figure-level label would overlap the outside legend
    ax.annotate(
        note(),
        (0, 0),
        xycoords="axes fraction",
        xytext=(0, -42),
        textcoords="offset points",
        fontsize=7.5,
        color=INK_2,
        va="top",
    )
    ax.set_ylabel(f"test balanced accuracy\n(mean ± std over {seeds} seeds; chance 0.25)")
    ax.set_title(SUBTITLE, loc="left", color=INK)
    fig.legend(loc="outside lower center", ncol=2, handlelength=2.6, columnspacing=1.4)
    save(fig, path)


def plot_dots(rows: list[dict], seeds: str, path: Path, refs: dict[str, float]):
    entries = sorted(series_rows(rows), key=lambda e: float(e[2]["test_balanced_acc_mean"]))
    fig, ax = plt.subplots(figsize=(7.6, 0.8 + 0.3 * len(entries)), layout="constrained")
    for y, ((family, pos, target), _, r) in enumerate(entries):
        mean, std = float(r["test_balanced_acc_mean"]), float(r["test_balanced_acc_std"])
        ax.errorbar(mean, y, xerr=std, **marker_style(family, pos, target))
        ax.annotate(
            f"{mean:.3f}",
            (mean + std, y),
            xytext=(5, 0),
            textcoords="offset points",
            va="center",
            fontsize=7.5,
            color=INK_2,
        )
    ax.set_yticks(range(len(entries)), [f"{name}  ·  {int(r['n_params']) / 1000:.1f}k" for _, name, r in entries])
    for tick, (key, _, _) in zip(ax.get_yticklabels(), entries):
        tick.set_color(INK)
        if key == ("eegnet", "none", "hard"):
            tick.set_fontweight("bold")  # EEGNet as published (EEGNet-8,2 at 4.2k)
    ax.tick_params(axis="y", length=0, labelsize=8)
    ax.grid(axis="y", visible=False)
    ax.set_ylim(-0.7, len(entries) - 0.3)

    for name, value in refs.items():
        ax.axvline(value, color=INK_MUTED, linestyle="--", linewidth=1, zorder=1)
        # the lower reference is labelled to the left of its line, the higher to the right, so they never overlap
        right = value == max(refs.values())
        ax.annotate(
            f"{name} {value:.3f}",
            (value, 1),
            xycoords=("data", "axes fraction"),
            xytext=(3 if right else -3, 3),
            textcoords="offset points",
            ha="left" if right else "right",
            va="bottom",
            fontsize=7.5,
            color=INK_2,
        )
    if refs == REFERENCES:
        ax.set_xlim(0.565, 0.69)
    else:
        ax.margins(x=0.18)
    ax.set_xlabel(f"test balanced accuracy, mean ± std over {seeds} seeds (chance 0.25)")
    fig.supxlabel(note(), x=0.01, ha="left", fontsize=7.5, color=INK_2)
    fig.suptitle(SUBTITLE, x=0.01, ha="left", color=INK, fontsize=10, fontweight="bold")
    save(fig, path)


def save(fig, path: Path):
    for suffix in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{suffix}"), dpi=200)
    plt.close(fig)
    print(f"saved {path}.png and .pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("exp_dir", type=Path)
    parser.add_argument("--out", type=Path, help="Output directory (default: experiment directory)")
    args = parser.parse_args()
    exp_dir = args.exp_dir
    out = args.out or exp_dir
    out.mkdir(parents=True, exist_ok=True)
    with open(exp_dir / "summary.csv") as f:
        rows = list(csv.DictReader(f))
    seeds = "/".join(sorted({r["n_seeds"] for r in rows}))
    refs = teacher_references(exp_dir)
    with plt.rc_context(STYLE):
        plot_lines(rows, seeds, out / "main_figure", refs)
        plot_dots(rows, seeds, out / "main_dotplot", refs)


if __name__ == "__main__":
    main()

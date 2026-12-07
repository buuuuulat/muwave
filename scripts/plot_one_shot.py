"""Plot a completed eval_one_shot.py run and export its aggregate results."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def save(fig, out, stem):
    for suffix in ("png", "pdf"):
        fig.savefig(out / f"{stem}.{suffix}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, help="Destination for the summary, intervals and figures")
    parser.add_argument("--labels", nargs="+", help="Display names in the order used by the evaluator")
    args = parser.parse_args()
    out = args.out or args.run / "figures"
    out.mkdir(parents=True, exist_ok=True)
    summary = read_csv(args.run / "summary.csv")
    models = [r["model"] for r in summary if r["split"] == "test"]
    labels = args.labels or models
    if len(labels) != len(models):
        parser.error("Supply one label per checkpoint")
    if (out / "summary.csv").resolve() != (args.run / "summary.csv").resolve():
        write_csv(out / "summary.csv", summary)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4), sharey=True, layout="constrained")
    x = np.arange(len(models))
    comparisons = []
    for ax, split, title in zip(axes, ("val", "test"), ("Validation", "Test")):
        rows = {r["model"]: r for r in summary if r["split"] == split}
        for dx, key, label, color in [(-0.18, "before", "Before", "#81919f"), (0.18, "after", "After", "#216888")]:
            bars = ax.bar(x + dx, [100 * float(rows[m][key]) for m in models], width=0.34, label=label, color=color)
            ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
        ax.set_title(f"{title} · {rows[models[0]]['subjects']} participants")
        ax.set_xticks(x, labels)
        ax.set_ylim(0, 100)
        ax.spines[["top", "right"]].set_visible(False)
        ax.axhline(25, ls=":", color="#777", lw=1)
    axes[0].set_ylabel("Mean participant balanced accuracy (%)")
    axes[1].legend(frameon=False, loc="upper right")
    fig.suptitle("Four-trial adaptation on PhysioNet-MI")
    save(fig, out, "balanced_accuracy")

    fig, ax = plt.subplots(figsize=(10, 4.4), layout="constrained")
    subjects = None
    archive = args.run / "subjects.csv"
    participants = read_csv(archive) if archive.is_file() else None
    for j, (model, label) in enumerate(zip(models, labels)):
        rows = ([r for r in participants if r["model"] == model] if participants is not None
                else read_csv(args.run / model / "test/subjects.csv"))
        rows.sort(key=lambda r: r["subject"])
        expected = int(next(r["subjects"] for r in summary if r["split"] == "test" and r["model"] == model))
        if len(rows) != expected or len({r["subject"] for r in rows}) != expected:
            raise ValueError(f"{model}: expected results for {expected} different test participants")
        ids = [r["subject"] for r in rows]
        if subjects is None:
            subjects = ids
        if ids != subjects:
            raise ValueError("Models have different held-out participants")
        delta = np.array([float(r["gain_pp"]) for r in rows])
        indices = np.random.default_rng(0).integers(len(delta), size=(10000, len(delta)))
        lo, hi = np.percentile(delta[indices].mean(axis=1), [2.5, 97.5])
        comparisons.append({"model": model, "mean_gain_pp": delta.mean(), "ci95_low": lo, "ci95_high": hi,
                                "improved": int((delta > 1e-9).sum()), "unchanged": int((abs(delta) <= 1e-9).sum()),
                                "declined": int((delta < -1e-9).sum())})
        offset = (j - (len(models) - 1) / 2) * (0.65 / len(models))
        ax.scatter(np.arange(len(ids)) + offset, delta, label=label, marker=("o", "s", "^")[j % 3], s=29)
    ax.set_xticks(np.arange(len(subjects)), subjects, rotation=45, ha="right")
    ax.axhline(0, color="#444", lw=1, zorder=0)
    ax.set_ylabel("Change in balanced accuracy (pp)")
    ax.set_title("One-shot adaptation gain by test participant")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.08), ncols=min(len(models), 4))
    save(fig, out, "participant_gains")
    write_csv(out / "test_gains.csv", comparisons)


if __name__ == "__main__":
    main()

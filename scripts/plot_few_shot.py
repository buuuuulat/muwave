"""Export aggregate results and English PNG/PDF figures for physionet_few_shot.sh."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from plot_one_shot import read_csv, save, write_csv


def plot_curves(out, rows, shots, models, labels):
    fig, axes = plt.subplots(len(shots), len(models), figsize=(4 * len(models), 2.9 * len(shots) + 0.6),
                             squeeze=False, sharex=True, sharey=True, layout="constrained")
    for i, k in enumerate(shots):
        for j, (model, label) in enumerate(zip(models, labels)):
            ax = axes[i, j]
            ax.axhline(0, color="0.5", lw=0.8, ls=":")
            for scope, display, marker in (("head", "Last layer", "o"), ("full", "All weights", "s")):
                values = [r for r in rows if r["split"] == "val" and r["shots"] == k and
                          r["model"] == model and r["scope"] == scope]
                lr = [float(r["lr"]) for r in values]
                delta = [float(r["gain_pp"]) for r in values]
                ax.plot(lr, delta, marker=marker, ms=4, label=display)
            ax.set_xscale("log")
            if i == 0:
                ax.set_title(label)
            if i == len(shots) - 1:
                ax.set_xlabel("Learning rate")
            if j == 0:
                ax.set_ylabel(f"{k}-shot\nBA gain (pp)")
            ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Validation sensitivity to the adaptation rate")
    save(fig, out, "validation_rates")


def plot_test(out, selected, shots, models, labels):
    fig, axs = plt.subplots(1, len(models), figsize=(4 * len(models), 3.9), sharey=True, squeeze=False,
                            layout="constrained")
    for ax, model, label in zip(axs[0], models, labels):
        ax.axhline(0, ls=":", lw=1, color="0.4")
        for scope, display, offset in (("head", "Last layer", -0.07), ("full", "All weights", 0.07)):
            rs = [r for r in selected if r["model"] == model and r["scope"] == scope]
            y = np.array([float(r["gain_pp"]) for r in rs])
            intervals = np.array([[float(r["ci_low"]), float(r["ci_high"])] for r in rs])
            ax.errorbar(np.array(shots) + offset, y, yerr=np.stack([y - intervals[:, 0], intervals[:, 1] - y]),
                        fmt="o", capsize=4, label=display)
        ax.set(xticks=shots, xlim=(min(shots)-0.4, max(shots)+0.4), xlabel="Labelled trials per class", title=label)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0, 0].set_ylabel("Change in balanced accuracy (pp)")
    axs[0, -1].legend(frameon=False)
    fig.suptitle("Test gains at validation-selected rates · 95% subject bootstrap intervals")
    save(fig, out, "test_gains")


def plot_head_check(out, rows, models, labels):
    fig, axes = plt.subplots(1, len(models), figsize=(4 * len(models), 3.6), sharey=True,
                             squeeze=False, layout="constrained")
    for ax, model, label in zip(axes[0], models, labels):
        for split, display in (("val", "Validation"), ("test", "Test")):
            values = [r for r in rows if r["model"] == model and r["split"] == split
                      and r["scope"] == "head" and r["shots"] == 1]
            ax.semilogx([float(r["lr"]) for r in values], [float(r["gain_pp"]) for r in values],
                        marker="o", ms=4, label=display)
        ax.axhline(0, ls=":", lw=1, color="0.4")
        ax.set(xlabel="Learning rate", title=label)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("Change in balanced accuracy (pp)")
    axes[0, -1].legend(frameon=False)
    fig.suptitle("One-shot last-layer updates on validation and test participants")
    save(fig, out, "head_rate_check")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--wide-head", type=Path, help="Reference 20-draw extended head run (for raw evaluations)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--labels", nargs="+", help="Checkpoint display names in evaluation order")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted(args.root.glob("*shot/summary.csv"), key=lambda p: int(p.parent.name[:-4])):
        k = int(path.parent.name[:-4])
        rows.extend(dict(shots=k, **r) for r in read_csv(path))
    if not rows and (args.root / "sweep.csv").is_file():
        rows = [r | {"shots": int(r["shots"])} for r in read_csv(args.root / "sweep.csv")]
    if not rows:
        raise ValueError("No finished few-shot runs")
    shots = list(dict.fromkeys(r["shots"] for r in rows))
    models = list(dict.fromkeys(r["model"] for r in rows))
    labels = args.labels or models
    if len(labels) != len(models):
        p.error("Supply one label per model")
    selected = [r for r in rows if r["split"] == "test" and r["selected"] == "True"]
    if len(selected) != 2 * len(shots) * len(models):
        raise ValueError("Missing selected results")
    write_csv(args.out / "sweep.csv", rows)
    wide = []
    if args.wide_head:
        for model in models:
            for r in read_csv(args.wide_head / model / "val/validation_grid.csv"):
                wide.append({"model": model, "lr": r["lr"], "after": r["after"]})
    elif (args.root / "head_validation_20_draws.csv").is_file():
        wide = read_csv(args.root / "head_validation_20_draws.csv")
    else:
        p.error("Supply --wide-head when plotting fresh evaluations")
    write_csv(args.out / "head_validation_20_draws.csv", wide)
    plot_curves(args.out, rows, shots, models, labels)
    plot_test(args.out, selected, shots, models, labels)
    plot_head_check(args.out, rows, models, labels)


if __name__ == "__main__":
    main()

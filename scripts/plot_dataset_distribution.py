"""Plot class counts from the labels in the three prepared PhysioNet-MI splits."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

from muwave.plots import INK, SPLIT_COLORS, STYLE


def plot(data: Path, out: Path) -> None:
    classes = ("Left fist", "Right fist", "Both fists", "Both feet")
    splits = {"train": "Training", "val": "Validation", "test": "Test"}
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        x = np.arange(len(classes))
        for index, (split, name) in enumerate(splits.items()):
            with np.load(data / f"{split}.npz") as archive:
                labels = archive["y"]
            if labels.ndim != 1 or labels.size == 0 or np.any((labels < 0) | (labels >= len(classes))):
                raise ValueError(f"Expected a nonempty vector of class IDs 0–3 in {split}.npz")
            counts = np.bincount(labels, minlength=len(classes))
            bars = ax.bar(x + (index - 1) * 0.26, counts, 0.24, color=SPLIT_COLORS[split],
                          label=f"{name} ({labels.size:,} trials)")
            ax.bar_label(bars, labels=[f"{n:,}" for n in counts], padding=3, fontsize=8, color=INK)
        ax.set_title("Motor imagery trials by class and split", loc="left", fontsize=15, pad=12)
        ax.set_ylabel("Trials")
        ax.set_xticks(x, classes)
        ax.set_axisbelow(True)
        ax.xaxis.grid(False)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.margins(y=0.15)
        fig.legend(loc="outside lower center", ncols=3, fontsize=9)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/physionet_mi"))
    parser.add_argument("--out", type=Path, default=Path("build/figures/class-distribution.png"))
    args = parser.parse_args()
    plot(args.data, args.out)

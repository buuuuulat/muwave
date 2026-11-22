"""Where the trained MiniREVE students look: their attention-pooling weights on the test split.

    uv run python scripts/plot_pooling_attention.py runs/students_v2

Writes <exp>/pooling_attention.png with one panel per MiniREVE run (rows = configurations, columns = seeds):
    scalp map   pooling weight of every electrode, summed over the time patches, in multiples of uniform
    bars        share of the pooling weight in each 1 s time patch
The weights are averaged over the test trials. They are read after the transformer has mixed the tokens, so they
hint at what the model uses but do not prove it: `scripts/check_input_reliance.py` is the direct test.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap, Normalize

from muwave.data import electrode_names, load_montage, load_split, trial_window
from muwave.models.students import MiniREVE, load_student
from muwave.plots import BASELINE, INK, INK_2, INK_MUTED, STYLE


RAMP = ["#eef4fc", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]  # blue, light to dark
BAR_COLOR = "#256abf"
MAX_WEIGHT = 8  # top of the color scale, in multiples of the uniform weight
EVAL_BATCH = 128


@torch.no_grad()
def pooling_weights(model: MiniREVE, x: torch.Tensor, montage: torch.Tensor) -> np.ndarray:
    """Pooling weights [N, C, P] of the trials `x`."""
    weights = torch.cat([model.encode(batch, montage)[1] for batch in x.split(EVAL_BATCH)])
    return weights.view(len(x), x.shape[1], -1).numpy()


def scalp_xy(montage: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Azimuthal projection of the electrodes seen from above: the vertex at 0, the equator at radius 1."""
    x, y, z = (montage / montage.norm(dim=1, keepdim=True)).T.numpy()
    radius, angle = np.arccos(z) / (np.pi / 2), np.arctan2(y, x)
    return radius * np.cos(angle), radius * np.sin(angle)


def plot_run(scalp, bars, weights: np.ndarray, xy, names: list[str], title: str, subtitle: str, cmap, norm):
    mean = weights.mean(0)  # [C, P]
    electrode, patch = mean.sum(1) * len(mean), mean.sum(0)
    order = np.argsort(electrode)  # the heaviest electrodes are drawn last, on top
    scalp.add_patch(plt.Circle((0, 0), 1, fill=False, color=BASELINE, linewidth=1))
    scalp.plot([-0.1, 0, 0.1], [0.995, 1.1, 0.995], color=BASELINE, linewidth=1)  # nose
    scalp.scatter(
        xy[0][order], xy[1][order], c=electrode[order], cmap=cmap, norm=norm, s=62, edgecolors=BASELINE, linewidths=0.5
    )
    for i in order[-3:]:
        scalp.annotate(
            names[i], (xy[0][i], xy[1][i]), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=6.5
        )
    scalp.set(xlim=(-1.42, 1.42), ylim=(-1.3, 1.3), aspect="equal", xticks=[], yticks=[])
    scalp.spines[:].set_visible(False)
    scalp.set_title(title, fontsize=8.5, loc="left", pad=14)
    scalp.text(0, 1.01, subtitle, transform=scalp.transAxes, fontsize=7.5, color=INK_2, va="bottom")

    bars.bar(range(len(patch)), patch, width=0.5, color=BAR_COLOR)
    bars.axhline(1 / len(patch), color=INK_MUTED, linestyle="--", linewidth=0.8)
    for i, share in enumerate(patch):
        bars.text(i, share + 0.04, f"{share:.0%}", ha="center", fontsize=7, color=INK_2)
    bars.set(ylim=(0, 1.25), yticks=[])
    bars.tick_params(axis="x", length=0, labelsize=7)
    bars.spines["left"].set_visible(False)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("exp_dir", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data/physionet_mi"))
    args = parser.parse_args()

    test, montage, names = load_split(args.data / "test.npz"), load_montage(), electrode_names()
    window = trial_window(args.data)
    start = window["start_sample"] / window["sfreq"]
    runs = {}  # configuration -> [(seed dir, model)]
    for path in sorted(args.exp_dir.glob("*/seed*/model_best.pt")):
        model = load_student(path.parent)
        if isinstance(model, MiniREVE):
            runs.setdefault(path.parent.parent.name, []).append((path.parent, model))

    cmap, norm = LinearSegmentedColormap.from_list("blue", RAMP), Normalize(0, MAX_WEIGHT)
    n_cols = max(len(seeds) for seeds in runs.values())
    with plt.rc_context(STYLE | {"axes.grid": False}):
        fig = plt.figure(figsize=(3.13 * n_cols, 2.43 * len(runs)), layout="constrained")
        grid = fig.add_gridspec(2 * len(runs), n_cols, height_ratios=[1, 0.26] * len(runs))
        for row, (config, seeds) in enumerate(runs.items()):
            for col, (run_dir, model) in enumerate(seeds):
                weights = pooling_weights(model, test.x, montage)
                flat = weights.reshape(len(weights), -1)
                used = np.exp(-(flat * np.log(flat.clip(1e-12))).sum(1)).mean()  # exp(entropy) per trial
                acc = json.loads((run_dir / "metrics.json").read_text())["test"]["balanced_acc"]
                scalp, bars = fig.add_subplot(grid[2 * row, col]), fig.add_subplot(grid[2 * row + 1, col])
                plot_run(
                    scalp,
                    bars,
                    weights,
                    scalp_xy(montage),
                    names,
                    f"{config} · {run_dir.name}",
                    f"test acc {acc:.3f} · {used:.0f} of {flat.shape[1]} tokens effectively used",
                    cmap,
                    norm,
                )
                step = model.patch_step / model.patch_size  # start of every patch in seconds, for 1 s patches
                offsets = [start + i * step for i in range(weights.shape[-1])]
                bars.set_xticks(range(len(offsets)), [f"{t:g}–{t + 1:g} s" for t in offsets])
                print(f"{config}/{run_dir.name}: {used:.0f} tokens used, first patch {weights.mean(0).sum(0)[0]:.0%}")
        colorbar = fig.colorbar(
            plt.cm.ScalarMappable(norm, cmap),
            ax=fig.axes,
            location="bottom",
            shrink=0.5,
            aspect=40,
            pad=0.012,
            extend="max",
        )
        colorbar.outline.set_visible(False)
        colorbar.set_label(
            "scalp maps: pooling weight per electrode, summed over time (1 = uniform); the top 3 are named\n"
            "bars: share of the pooling weight in each 1 s time patch (dashed = uniform)",
            fontsize=8,
        )
        fig.suptitle(
            f"Where MiniREVE's attention pooling looks (mean over {len(test)} test trials of unseen subjects)",
            x=0.01,
            ha="left",
            color=INK,
            fontsize=10.5,
            fontweight="bold",
        )
        fig.savefig(args.exp_dir / "pooling_attention.png", dpi=150)
    print(f"saved {args.exp_dir / 'pooling_attention.png'}")


if __name__ == "__main__":
    main()

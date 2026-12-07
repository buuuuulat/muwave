"""Where the trained MiniREVE students look: their attention-pooling weights on the test split.

    uv run python scripts/plot_pooling_attention.py runs/students_v2
    uv run python scripts/plot_pooling_attention.py --archive docs/results/diagnostics/pooling_attention.json \
        --out runs/diagnostics/pooling_attention.png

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


def scalp_xy(montage: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Azimuthal projection of the electrodes seen from above: the vertex at 0, the equator at radius 1."""
    x, y, z = (montage / np.linalg.norm(montage, axis=1, keepdims=True)).T
    radius, angle = np.arccos(z) / (np.pi / 2), np.arctan2(y, x)
    return radius * np.cos(angle), radius * np.sin(angle)


def plot_run(scalp, bars, mean: np.ndarray, xy, names: list[str], title: str, subtitle: str, cmap, norm):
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


def extract(exp_dir: Path, data: Path) -> dict:
    test, montage = load_split(data / "test.npz"), load_montage()
    window = trial_window(data)
    if window["stop_sample"] - window["start_sample"] != test.x.shape[2]:
        raise ValueError(f"{data}: trial length differs from the declared window")
    runs = []
    for path in sorted(exp_dir.glob("*/seed*/model_best.pt")):
        run = path.parent
        model = load_student(run)
        if isinstance(model, MiniREVE):
            weights = pooling_weights(model, test.x, montage)
            flat = weights.reshape(len(weights), -1)
            used = np.exp(-(flat * np.log(flat.clip(1e-12))).sum(1)).mean()
            mean = weights.mean(0)
            runs.append(
                {
                    "configuration": run.parent.name,
                    "seed": run.name,
                    "test_ba": json.loads((run / "metrics.json").read_text())["test"]["balanced_acc"],
                    "effective_tokens": float(used),
                    "patch_size": model.patch_size,
                    "patch_step": model.patch_step,
                    "mean_weights": mean.tolist(),
                }
            )
            print(f"{run.parent.name}/{run.name}: {used:.0f} tokens used, first patch {mean.sum(0)[0]:.0%}", flush=True)
    if not runs:
        raise ValueError(f"{exp_dir}: no MiniREVE checkpoints")
    return {
        "n_trials": len(test),
        "electrodes": electrode_names(),
        "positions_xyz": montage.tolist(),
        "window": window,
        "runs": runs,
    }


def render(archive: dict, out: Path) -> None:
    runs = {}
    for run in archive["runs"]:
        runs.setdefault(run["configuration"], []).append(run)
    names = archive["electrodes"]
    xy = scalp_xy(np.array(archive["positions_xyz"]))
    window = archive["window"]
    cmap, norm = LinearSegmentedColormap.from_list("blue", RAMP), Normalize(0, MAX_WEIGHT)
    n_cols = max(len(seeds) for seeds in runs.values())
    with plt.rc_context(STYLE | {"axes.grid": False}):
        fig = plt.figure(figsize=(3.13 * n_cols, 2.43 * len(runs)), layout="constrained")
        grid = fig.add_gridspec(2 * len(runs), n_cols, height_ratios=[1, 0.26] * len(runs))
        for row, (config, seeds) in enumerate(runs.items()):
            for col, run in enumerate(seeds):
                mean = np.array(run["mean_weights"])
                if mean.shape[0] != len(names) or (mean < 0).any() or not np.isclose(mean.sum(), 1, atol=1e-5):
                    raise ValueError(f"{config}/{run['seed']}: invalid mean electrode/patch weights")
                scalp, bars = fig.add_subplot(grid[2 * row, col]), fig.add_subplot(grid[2 * row + 1, col])
                plot_run(
                    scalp,
                    bars,
                    mean,
                    xy,
                    names,
                    f"{config} · {run['seed']}",
                    f"test acc {run['test_ba']:.3f} · {run['effective_tokens']:.0f} of {mean.size} tokens "
                    "effectively used",
                    cmap,
                    norm,
                )
                offsets = (window["start_sample"] + np.arange(mean.shape[1]) * run["patch_step"]) / window["sfreq"]
                duration = run["patch_size"] / window["sfreq"]
                bars.set_xticks(range(len(offsets)), [f"{t:g}–{t + duration:g} s" for t in offsets])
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
            f"Where MiniREVE's attention pooling looks (mean over {archive['n_trials']} test trials "
            "of unseen subjects)",
            x=0.01,
            ha="left",
            color=INK,
            fontsize=10.5,
            fontweight="bold",
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150)
        plt.close(fig)
    print(f"saved {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("exp_dir", type=Path, nargs="?", help="Student experiment with checkpoints")
    source.add_argument("--archive", type=Path, help="Render from precomputed means and metadata")
    parser.add_argument("--data", type=Path, default=Path("data/physionet_mi"))
    parser.add_argument("--save-archive", type=Path, help="Save per-run summaries computed from checkpoints")
    parser.add_argument("--out", type=Path, help="PNG path (default: pooling_attention.png beside the input)")
    args = parser.parse_args()
    if args.archive:
        if args.save_archive:
            parser.error("--save-archive requires an experiment with checkpoints")
        archive = json.loads(args.archive.read_text())
        out = args.out or args.archive.with_suffix(".png")
    else:
        archive = extract(args.exp_dir, args.data)
        if args.save_archive:
            args.save_archive.parent.mkdir(parents=True, exist_ok=True)
            args.save_archive.write_text(json.dumps(archive, allow_nan=False, separators=(",", ":")) + "\n")
        out = args.out or args.exp_dir / "pooling_attention.png"
    render(archive, out)


if __name__ == "__main__":
    main()

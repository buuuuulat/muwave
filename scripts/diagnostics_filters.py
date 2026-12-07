"""Measure coordinate dependence and group energy of the trained EEGNet spatial filters."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from muwave.data import electrode_names, load_montage
from muwave.models.students import HEAD_RADIUS, EEGNet, load_student


def geometry(weights, xyz, selected):
    """OLS with intercept per spatial filter and the share of total squared weight on selected electrodes."""
    design = np.column_stack((np.ones(len(xyz)), xyz))
    coefficients = np.linalg.lstsq(design, weights.T, rcond=None)[0]
    residual = ((weights.T - design @ coefficients) ** 2).sum(0)
    variance = ((weights - weights.mean(1, keepdims=True)) ** 2).sum(1)
    varying = variance > 0
    energy = np.square(weights)
    if not varying.any():
        raise ValueError("No spatial filter varies across electrodes")
    r2 = 1 - residual[varying] / variance[varying]
    return {
        "n_filters": len(weights),
        "varying_filters": int(varying.sum()),
        "mean_xyz_r2": r2.mean(),
        "group_energy_fraction": energy[:, selected].sum() / energy.sum(),
    }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exp", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--electrodes", nargs="+", help="Defaults to the 11 motor electrodes in the occlusion test")
    args = parser.parse_args()
    from check_input_reliance import MOTOR  # noqa: PLC0415

    names = electrode_names()
    group = args.electrodes or MOTOR
    if len(set(group)) != len(group) or set(group) - set(names):
        parser.error("Expected distinct electrode names in the MuWave montage")
    selected = [names.index(name) for name in group]
    montage = load_montage()
    rows = []
    for path in sorted(args.exp.glob("eegnet-*/seed*/model_best.pt")):
        run = path.parent
        model = load_student(run)
        if not isinstance(model, EEGNet):
            raise TypeError(f"{run}: expected EEGNet")
        spatial = model.spatial
        w = spatial.weight if spatial.mlp is None else spatial.mlp(montage / HEAD_RADIUS).T
        weights = torch.renorm(w, p=2, dim=0, maxnorm=1).double().numpy()
        rows.append(
            dict(
                model=run.parent.name,
                seed=run.name,
                electrodes="|".join(group),
                **geometry(weights, montage.double().numpy(), selected),
            )
        )
    if not rows:
        raise ValueError(f"No EEGNet checkpoints under {args.exp}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

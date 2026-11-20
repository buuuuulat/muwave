"""Which part of a trial the trained students rely on: a permutation occlusion test on the test split.

    uv run python scripts/check_input_reliance.py runs/students_v2

A part of every test trial (a time window or a group of electrodes) is swapped with the same part of a random
other test trial. The signal statistics stay, but the part now carries the class of the other trial, so the
accuracy falls by as much as the model follows that part. This shows what a model relies on, not whether the
rest of the trial holds usable information: that needs a model trained without the part.

Prints the class averages of F8 - F7 in the raw trials (a horizontal eye-movement proxy), then the test balanced
accuracy of every configuration (mean over seeds) as a markdown table.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from muwave.data import SCALE, electrode_names, load_montage, load_split
from muwave.metrics import classification_metrics, softmax
from muwave.models.students import load_student
from muwave.train import predict


SFREQ = 200
CLASSES = ("left fist", "right fist", "both fists", "both feet")
RIM = ("FP1", "Fpz", "FP2", "AF7", "AF8", "F7", "F8", "FT7", "FT8", "T9", "T10")  # around the eyes and temples
MOTOR = ("FC3", "FC4", "C5", "C3", "C1", "CZ", "C2", "C4", "C6", "CP3", "CP4")  # over the sensorimotor cortex
EVERYTHING = slice(None)


def eye_signal(x: torch.Tensor, y: torch.Tensor, names: list[str]):
    """Class averages of F8 - F7 in uV: a horizontal eye movement shifts these two electrodes in opposite directions."""
    heog = (x[:, names.index("F8")] - x[:, names.index("F7")]) * SCALE  # [N, T]
    first, rest = heog[:, :SFREQ].mean(1), heog[:, SFREQ:].mean(1)
    print("F8 - F7, mean over the test trials of a class (uV):\n\n| class | 0-1 s | 1-4 s |\n|---|---|---|")
    for c, name in enumerate(CLASSES):
        print(f"| {name} | {first[y == c].mean():+.1f} | {rest[y == c].mean():+.1f} |")
    fists = y < 2
    by_sign = ((first[fists] > 0) == (y[fists] == 1)).float().mean()
    print(f"\nleft vs right fist from the sign of F8 - F7 in the first second: accuracy {by_sign:.3f}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("exp_dir", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data/physionet_mi"))
    args = parser.parse_args()

    test, montage, names = load_split(args.data / "test.npz"), load_montage(), electrode_names()
    x, y = test.x, test.y
    eye_signal(x, y, names)

    donor = x[torch.randperm(len(x), generator=torch.Generator().manual_seed(0))]
    rim, motor = ([names.index(name) for name in group] for group in (RIM, MOTOR))
    parts = {  # column -> (channels, samples) taken from the other trial
        "intact": None,
        "0-1 s swapped": (EVERYTHING, slice(0, SFREQ)),
        "1-4 s swapped": (EVERYTHING, slice(SFREQ, None)),
        f"{len(rim)} rim electrodes swapped": (rim, EVERYTHING),
        f"{len(motor)} motor electrodes swapped": (motor, EVERYTHING),
    }
    print("| run | " + " | ".join(parts) + " |\n" + "|---" * (len(parts) + 1) + "|")
    for config_dir in sorted(path for path in args.exp_dir.iterdir() if path.is_dir()):
        models = [load_student(path.parent) for path in sorted(config_dir.glob("seed*/model_best.pt"))]
        accuracy = []
        for part in parts.values():
            mixed = x
            if part is not None:
                mixed = x.clone()
                mixed[:, part[0], part[1]] = donor[:, part[0], part[1]]
            logits = [predict(model, mixed, montage) for model in models]
            accuracy.append(np.mean([classification_metrics(softmax(z), y.numpy())["balanced_acc"] for z in logits]))
        print(f"| `{config_dir.name}` | " + " | ".join(f"{a:.3f}" for a in accuracy) + " |", flush=True)


if __name__ == "__main__":
    main()

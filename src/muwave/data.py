"""PhysioNet-MI for the students: trials with REVE teacher labels (data/physionet_mi/) and the electrode montage.

The whole dataset is loaded into memory as tensors (2 GB), so training needs no DataLoader.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from muwave.metrics import classification_metrics


SCALE = 100.0  # trials are stored in microvolts; the REVE teachers were fed uV / 100 and so are the students
SPLITS = ("train", "val", "test")
MONTAGE = Path(__file__).with_name("montage.json")


def trial_window(root: Path) -> dict[str, int]:
    """Cue-relative sample indices. The original release predates window.json."""
    path = root / "window.json"
    return json.loads(path.read_text()) if path.exists() else {"start_sample": 0, "stop_sample": 800, "sfreq": 200}


@dataclass
class Split:
    x: torch.Tensor  # [N, C, T] float32, uV / SCALE
    y: torch.Tensor  # [N] int64
    keys: list[str]  # "S001R04-12" = subject, run, epoch index within the run
    teacher: torch.Tensor  # [N, n_classes] teacher probabilities

    def __len__(self) -> int:
        return len(self.keys)

    def to(self, device: str) -> "Split":
        return Split(self.x.to(device), self.y.to(device), self.keys, self.teacher.to(device))

    @property
    def subjects(self) -> set[str]:
        return {key[:4] for key in self.keys}


def load_montage() -> torch.Tensor:
    """Electrode xyz in meters [C, 3], in the channel order of the trials (from the REVE position bank)."""
    return torch.tensor(list(json.loads(MONTAGE.read_text()).values()), dtype=torch.float32)


def electrode_names() -> list[str]:
    """Electrode names in the channel order of the trials."""
    return list(json.loads(MONTAGE.read_text()))


def load_split(path: Path, limit: int | None = None) -> Split:
    """Reads one split written by scripts/build_dataset.py; `limit` keeps an evenly spaced subset of trials."""
    z = np.load(path)
    rows = slice(None) if limit is None else np.linspace(0, len(z["y"]) - 1, limit).astype(int)
    x = torch.from_numpy(z["x"][rows])
    return Split(
        x.div_(SCALE), torch.from_numpy(z["y"][rows]), z["keys"][rows].tolist(), torch.from_numpy(z["teacher"][rows])
    )


def load_data(root: Path, limit: int | None = None) -> tuple[dict[str, Split], list[str]]:
    """Loads train/val/test from `root`. Returns the splits and one summary line per split for the log."""
    if not (root / "train.npz").exists():
        raise FileNotFoundError(f"{root}/train.npz not found: copy the dataset folder here (see EXPERIMENTS.md)")
    splits = {name: load_split(root / f"{name}.npz", limit) for name in SPLITS}
    window = trial_window(root)
    if splits["train"].x.shape[-1] != window["stop_sample"] - window["start_sample"]:
        raise ValueError(f"{root}: trial length disagrees with the cue-relative window {window}")
    check_data(splits)

    summary = []
    for name, split in splits.items():
        m = classification_metrics(split.teacher.numpy(), split.y.numpy())
        summary.append(
            f"{name:5} {len(split):5d} trials, {len(split.subjects):3d} subjects, x {tuple(split.x.shape)}, "
            f"classes {torch.bincount(split.y).tolist()} | teacher acc {m['acc']:.3f}, NLL {m['nll']:.3f}",
        )
    return splits, summary


def check_data(splits: dict[str, Split]):
    """Fails loudly on anything that would silently invalidate the results."""
    train = splits["train"]
    n_classes = train.teacher.shape[1]
    for name, split in splits.items():
        if split.x.shape[1:] != train.x.shape[1:]:
            raise ValueError(f"{name}: trial shape {tuple(split.x.shape[1:])} differs from train")
        if not torch.isfinite(split.x).all():
            raise ValueError(f"{name}: non-finite values in the signal")
        if len(set(split.keys)) != len(split):
            raise ValueError(f"{name}: duplicated trial keys")
        if split.y.unique().tolist() != list(range(n_classes)):
            raise ValueError(f"{name}: labels {split.y.unique().tolist()} are not the classes 0..{n_classes - 1}")
        if split.teacher.min() < 0 or not torch.allclose(split.teacher.sum(1), torch.ones(len(split)), atol=1e-3):
            raise ValueError(f"{name}: teacher rows are not probability distributions")
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        shared = splits[a].subjects & splits[b].subjects
        if shared:
            raise ValueError(f"subject leakage between {a} and {b}: {sorted(shared)[:5]}")

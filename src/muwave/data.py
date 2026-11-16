"""PhysioNet-MI for the students: preprocessed trials (LMDB), teacher soft labels (npz), electrode montage.

The whole dataset is loaded into memory as tensors (about 2 GB as float32), so training needs no DataLoader.
"""

import json
import pickle
import re
from dataclasses import dataclass
from pathlib import Path

import lmdb
import numpy as np
import torch

from muwave.metrics import classification_metrics


SCALE = 100.0  # the LMDB stores microvolts; the REVE teachers were fed uV / 100 and so are the students
SUBJECT = re.compile(r"S\d{3}")  # trial key "S001R04-12" -> subject "S001"
TEACHER_FILES = {"train": "train_oof.npz", "val": "val_ensemble.npz", "test": "test_ensemble.npz"}


@dataclass
class Split:
    x: torch.Tensor  # [N, C, T] float32, uV / SCALE
    y: torch.Tensor  # [N] int64
    keys: list[str]  # LMDB keys, e.g. "S001R04-12"
    teacher: torch.Tensor | None = None  # [N, n_classes] teacher probabilities

    def __len__(self) -> int:
        return len(self.keys)

    def to(self, device: str) -> "Split":
        teacher = None if self.teacher is None else self.teacher.to(device)
        return Split(self.x.to(device), self.y.to(device), self.keys, teacher)

    @property
    def subjects(self) -> set[str]:
        return {SUBJECT.match(key).group() for key in self.keys}


def load_montage() -> torch.Tensor:
    """Electrode xyz in meters [C, 3], in the channel order of the LMDB (from the REVE position bank)."""
    with open(Path(__file__).with_name("montage.json")) as f:
        return torch.tensor(list(json.load(f).values()), dtype=torch.float32)


def load_split(lmdb_path: Path, split: str, limit: int | None = None) -> Split:
    """Reads one split of the LMDB written by scripts/preprocess_physionet_mi.py; `limit` keeps an even subset."""
    env = lmdb.open(str(lmdb_path), readonly=True, lock=False, readahead=True, meminit=False)
    with env.begin() as txn:
        keys = pickle.loads(txn.get(b"__keys__"))[split]
        if limit and limit < len(keys):
            keys = [keys[i] for i in np.linspace(0, len(keys) - 1, limit).astype(int)]
        records = [pickle.loads(txn.get(key.encode())) for key in keys]
    env.close()
    x = np.stack([record["sample"] for record in records]).astype(np.float32) / SCALE
    y = np.array([record["label"] for record in records], dtype=np.int64)
    return Split(torch.from_numpy(x), torch.from_numpy(y), keys)


def load_teacher(path: Path, split: Split) -> torch.Tensor:
    """Teacher probabilities for the trials of `split`, joined by trial key."""
    z = np.load(path)
    row = {key: i for i, key in enumerate(z["ids"].tolist())}
    missing = [key for key in split.keys if key not in row]
    if missing:
        raise ValueError(f"{path}: no soft label for {len(missing)} of {len(split)} trials, e.g. {missing[:3]}")
    rows = [row[key] for key in split.keys]
    if not np.array_equal(z["labels"][rows], split.y.numpy()):
        raise ValueError(f"{path}: labels differ from the dataset labels, the file belongs to another dataset")
    probs = z["probs"][rows].astype(np.float32)
    if not np.allclose(probs.sum(1), 1, atol=1e-3) or probs.min() < 0:
        raise ValueError(f"{path}: `probs` rows are not probability distributions")
    return torch.from_numpy(probs)


def load_data(data_root: Path, soft_labels: Path, limit: int | None = None) -> tuple[dict[str, Split], list[str]]:
    """Loads train/val/test with the teacher labels that exist in `soft_labels`.

    Returns the splits and a human-readable summary (one line per split) for the log.
    """
    splits, summary = {}, []
    for name, teacher_file in TEACHER_FILES.items():
        split = load_split(data_root / "processed", name, limit)
        if (soft_labels / teacher_file).exists():
            split.teacher = load_teacher(soft_labels / teacher_file, split)
        splits[name] = split

        line = (
            f"{name:5} {len(split):5d} trials, {len(split.subjects):3d} subjects, x {tuple(split.x.shape)}, "
            f"classes {torch.bincount(split.y).tolist()}"
        )
        if split.teacher is not None:
            m = classification_metrics(split.teacher.numpy(), split.y.numpy())
            line += (
                f" | teacher ({teacher_file}): acc {m['acc']:.3f}, NLL {m['nll']:.3f}, conf {m['mean_max_prob']:.3f}"
            )
        summary.append(line)

    check_data(splits)
    return splits, summary


def check_data(splits: dict[str, Split]):
    """Fails loudly on anything that would silently invalidate the results."""
    train = splits["train"]
    n_classes = int(train.y.max()) + 1
    for name, split in splits.items():
        if split.x.shape[1:] != train.x.shape[1:]:
            raise ValueError(f"{name}: trial shape {tuple(split.x.shape[1:])} differs from train")
        if not torch.isfinite(split.x).all():
            raise ValueError(f"{name}: non-finite values in the signal")
        if len(set(split.keys)) != len(split):
            raise ValueError(f"{name}: duplicated trial keys")
        if split.y.min() < 0 or split.y.max() >= n_classes or len(torch.unique(split.y)) != n_classes:
            raise ValueError(f"{name}: labels {torch.unique(split.y).tolist()} do not cover {n_classes} classes")
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        shared = splits[a].subjects & splits[b].subjects
        if shared:
            raise ValueError(f"subject leakage between {a} and {b}: {sorted(shared)[:5]}")

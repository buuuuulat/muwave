"""PhysioNet-MI trials from a teacher-labelled NPZ dataset or a supervised LMDB, and the electrode montage.

The whole dataset is loaded into memory as tensors (2 GB), so training needs no DataLoader.
"""

import hashlib
import json
import pickle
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


def dataset_fingerprint(root: Path) -> str:
    """Identify a prepared dataset by window and contents, independently of its location."""
    digest = hashlib.sha256(json.dumps(trial_window(root), sort_keys=True).encode())
    names = [f"{s}.npz" for s in SPLITS] if (root / "train.npz").exists() else ["data.mdb"]
    for name in names:
        with (root / name).open("rb") as f:
            digest.update(name.encode())
            digest.update(hashlib.file_digest(f, "sha256").digest())
    return digest.hexdigest()


@dataclass
class Split:
    x: torch.Tensor  # [N, C, T] float32, uV / SCALE
    y: torch.Tensor  # [N] int64
    keys: list[str]  # "S001R04-12" = subject, run, epoch index within the run
    teacher: torch.Tensor | None  # [N, n_classes] teacher probabilities

    def __len__(self) -> int:
        return len(self.keys)

    def to(self, device: str) -> "Split":
        teacher = self.teacher.to(device) if self.teacher is not None else None
        return Split(self.x.to(device), self.y.to(device), self.keys, teacher)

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
    with np.load(path) as z:
        labels = z["y"]
        rows = (slice(None) if limit is None or limit >= len(labels)
                else np.linspace(0, len(labels) - 1, limit, dtype=int))
        x = torch.from_numpy(z["x"][rows])
        return Split(
            x.div_(SCALE),
            torch.from_numpy(labels[rows]),
            z["keys"][rows].tolist(),
            torch.from_numpy(z["teacher"][rows]),
        )


def read_lmdb_split(lmdb_path: Path, split: str, limit: int | None = None) -> tuple[np.ndarray, np.ndarray, list[str]]:
    import lmdb  # noqa: PLC0415  (prep extra)

    with lmdb.open(str(lmdb_path), readonly=True, lock=False) as env, env.begin() as txn:
        keys = pickle.loads(txn.get(b"__keys__"))[split]
        if limit is not None and len(keys) > limit:
            keys = [keys[i] for i in np.linspace(0, len(keys) - 1, limit, dtype=int)]
        first = pickle.loads(txn.get(keys[0].encode()))["sample"]
        x = np.empty((len(keys), *first.shape), dtype=np.float32)
        y = np.empty(len(keys), dtype=np.int64)
        for i, key in enumerate(keys):
            record = pickle.loads(txn.get(key.encode()))
            x[i], y[i] = record["sample"], record["label"]
    return x, y, keys


def load_data(root: Path, limit: int | None = None) -> tuple[dict[str, Split], list[str]]:
    """Loads train/val/test from `root`. Returns the splits and one summary line per split for the log."""
    if (root / "train.npz").exists():
        splits = {name: load_split(root / f"{name}.npz", limit) for name in SPLITS}
    elif (root / "data.mdb").exists():
        splits = {}
        for name in SPLITS:
            x, y, keys = read_lmdb_split(root, name, limit)
            splits[name] = Split(torch.from_numpy(x).div_(SCALE), torch.from_numpy(y), keys, None)
    else:
        raise FileNotFoundError(f"{root}: expected train.npz or data.mdb (see EXPERIMENTS.md)")
    window = trial_window(root)
    if splits["train"].x.shape[-1] != window["stop_sample"] - window["start_sample"]:
        raise ValueError(f"{root}: trial length disagrees with the cue-relative window {window}")
    check_data(splits)

    summary = []
    for name, split in splits.items():
        teacher_stats = ""
        if split.teacher is not None:
            m = classification_metrics(split.teacher.numpy(), split.y.numpy())
            teacher_stats = f" | teacher acc {m['acc']:.3f}, NLL {m['nll']:.3f}"
        summary.append(
            f"{name:5} {len(split):5d} trials, {len(split.subjects):3d} subjects, x {tuple(split.x.shape)}, "
            f"classes {torch.bincount(split.y).tolist()}{teacher_stats}",
        )
    return splits, summary


def check_data(splits: dict[str, Split]):
    """Fails loudly on anything that would silently invalidate the results."""
    train = splits["train"]
    n_classes = train.teacher.shape[1] if train.teacher is not None else 4
    for name, split in splits.items():
        if split.y.shape != (len(split),) or split.x.ndim != 3 or split.x.shape[0] != len(split):
            raise ValueError(f"{name}: signal, label and trial key counts must agree")
        if split.teacher is not None and split.teacher.shape != (len(split), n_classes):
            raise ValueError(f"{name}: expected one {n_classes}-class teacher distribution per trial")
        if split.x.shape[1:] != train.x.shape[1:]:
            raise ValueError(f"{name}: trial shape {tuple(split.x.shape[1:])} differs from train")
        if not torch.isfinite(split.x).all():
            raise ValueError(f"{name}: non-finite values in the signal")
        if len(set(split.keys)) != len(split):
            raise ValueError(f"{name}: duplicated trial keys")
        if split.y.unique().tolist() != list(range(n_classes)):
            raise ValueError(f"{name}: labels {split.y.unique().tolist()} are not the classes 0..{n_classes - 1}")
        if split.teacher is not None and (
            split.teacher.min() < 0 or not torch.allclose(split.teacher.sum(1), torch.ones(len(split)), atol=1e-3)
        ):
            raise ValueError(f"{name}: teacher rows are not probability distributions")
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        shared = splits[a].subjects & splits[b].subjects
        if shared:
            raise ValueError(f"subject leakage between {a} and {b}: {sorted(shared)[:5]}")

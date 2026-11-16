"""Build data/physionet_mi/, the one folder the training code reads and the only one to copy to the server.

    uv run --extra prep python scripts/build_dataset.py

Joins the preprocessed trials (the LMDB written by preprocess_physionet_mi.py) with the teachers' soft labels
(one directory per cross-fitting seed, averaged over the seeds) and writes:

    data/physionet_mi/
        train.npz, val.npz, test.npz    x [N, 64, 800] float32 (uV at 200 Hz), y [N], keys [N], teacher [N, 4]
        README.md                       what is inside and how good the teacher labels are

`teacher` is the mean over the seeds of the out-of-fold probabilities (train) or of the 5-teacher ensemble
probabilities (val, test). Every train trial has one out-of-fold prediction per seed, so averaging keeps the same
trials and only makes their labels less noisy.
"""

import argparse
import pickle
from pathlib import Path

import lmdb
import numpy as np

from muwave.metrics import classification_metrics


TEACHER_FILES = {"train": "train_oof.npz", "val": "val_ensemble.npz", "test": "test_ensemble.npz"}


def read_split(lmdb_path: Path, split: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    env = lmdb.open(str(lmdb_path), readonly=True, lock=False)
    with env.begin() as txn:
        keys = pickle.loads(txn.get(b"__keys__"))[split]
        first = pickle.loads(txn.get(keys[0].encode()))["sample"]
        x = np.empty((len(keys), *first.shape), dtype=np.float32)
        y = np.empty(len(keys), dtype=np.int64)
        for i, key in enumerate(keys):
            record = pickle.loads(txn.get(key.encode()))
            x[i], y[i] = record["sample"], record["label"]
    env.close()
    return x, y, keys


def read_teacher(path: Path, keys: list[str], y: np.ndarray) -> np.ndarray:
    """Soft labels of one seed, in the order of `keys`."""
    z = np.load(path)
    row = {key: i for i, key in enumerate(z["ids"].tolist())}
    rows = [row[key] for key in keys]  # a KeyError here means the labels belong to another dataset
    if not np.array_equal(z["labels"][rows], y):
        raise ValueError(f"{path}: labels differ from the dataset labels")
    return z["probs"][rows]


def quality(probs: np.ndarray, y: np.ndarray) -> str:
    m = classification_metrics(probs, y)
    return f"{m['acc']:.3f} | {m['nll']:.3f} | {m['mean_max_prob']:.3f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--lmdb", type=Path, default=Path("data/source/processed"))
    parser.add_argument("--teachers", type=Path, default=Path("data/source/teacher_labels"), help="one subdir per seed")
    parser.add_argument("--out", type=Path, default=Path("data/physionet_mi"))
    args = parser.parse_args()

    seeds = sorted(path for path in args.teachers.iterdir() if path.is_dir())
    args.out.mkdir(parents=True, exist_ok=True)
    readme = [
        "# PhysioNet-MI with REVE teacher labels",
        "",
        "Built by `scripts/build_dataset.py`; this folder is all the training code needs.",
        "",
        "`train.npz`, `val.npz`, `test.npz`, each with:",
        "",
        "- `x` [N, 64, 800] float32: trials in uV, 64 channels (order of `src/muwave/montage.json`), 4 s at 200 Hz",
        "- `y` [N]: 0 left fist, 1 right fist, 2 both fists, 3 both feet (imagined)",
        "- `keys` [N]: `S001R04-12` = subject, run, epoch index within the run",
        f"- `teacher` [N, 4]: REVE-Base soft labels, mean of {len(seeds)} cross-fitting seeds; out-of-fold on train,",
        "  5-teacher ensembles on val and test",
        "",
        "| split | trials | subjects | trials per class |",
        "|---|---|---|---|",
    ]
    labels = [
        "",
        "Teacher label quality against the true labels:",
        "",
        "| split | labels | acc | NLL | mean max prob |",
    ]
    labels.append("|---|---|---|---|---|")
    for split, teacher_file in TEACHER_FILES.items():
        x, y, keys = read_split(args.lmdb, split)
        per_seed = [read_teacher(seed / teacher_file, keys, y) for seed in seeds]
        teacher = np.mean(per_seed, axis=0).astype(np.float32)
        np.savez(args.out / f"{split}.npz", x=x, y=y, keys=np.array(keys), teacher=teacher)

        readme.append(f"| {split} | {len(keys)} | {len({key[:4] for key in keys})} | {np.bincount(y).tolist()} |")
        labels += [f"| {split} | {seed.name} | {quality(probs, y)} |" for seed, probs in zip(seeds, per_seed)]
        labels.append(f"| {split} | **mean = `teacher`** | {quality(teacher, y)} |")
        print(f"{split}: {len(keys)} trials, teacher acc | NLL | mean max prob = {quality(teacher, y)}")

    (args.out / "README.md").write_text("\n".join(readme + labels) + "\n")
    print(f"saved to {args.out}")


if __name__ == "__main__":
    main()

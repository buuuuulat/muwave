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
import json
import pickle
from pathlib import Path

import lmdb
import numpy as np

from muwave.data import trial_window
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
    with np.load(path) as z:
        ids = z["ids"].tolist()
        row = {key: i for i, key in enumerate(ids)}
        if len(row) != len(ids) or set(row) != set(keys):
            raise ValueError(f"{path}: expected exactly one row per trial ID of this split")
        rows = [row[key] for key in keys]
        if not np.array_equal(z["labels"][rows], y):
            raise ValueError(f"{path}: labels differ from the dataset labels")
        probs = z["probs"][rows]
    if probs.shape != (len(keys), 4) or np.any(probs < 0) or not np.allclose(probs.sum(1), 1, atol=1e-5):
        raise ValueError(f"{path}: invalid teacher probabilities")
    return probs


def quality(probs: np.ndarray, y: np.ndarray) -> str:
    m = classification_metrics(probs, y)
    return f"{m['balanced_acc']:.3f} | {m['acc']:.3f} | {m['nll']:.3f} | {m['mean_max_prob']:.3f}"


def cross_fitted_labels(root: Path, lmdb_path: Path) -> dict[str, Path]:
    """Match all three completed subject-wise runs to the LMDB used by the students."""
    labels = {}
    for seed in range(3):
        run = root / f"seed{seed}"
        manifest = json.loads((run / "manifest.json").read_text())
        cf = manifest["cross_fitting"]
        if (
            manifest["status"] != "finished"
            or manifest["seed"] != seed
            or Path(manifest["source_dataset"]["path"]).resolve() != lmdb_path.resolve()
            or cf["n_folds"] != 5
            or cf["group_by"] != "subject"
            or manifest["n_train_groups"] != 70
        ):
            raise ValueError(f"{run}: expected a finished 5-fold run on the specified LMDB")
        labels[run.name] = run / manifest["outputs"]["soft_labels"]
    return labels


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--lmdb", type=Path, default=Path("data/source/processed"))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--teachers", type=Path, help="legacy 4 s soft-label directories, one subdir per seed")
    group.add_argument("--cross-fitting-runs", type=Path, help="directory containing seed{0,1,2}/manifest.json")
    parser.add_argument("--out", type=Path, default=Path("data/physionet_mi"))
    args = parser.parse_args()

    window = trial_window(args.lmdb)
    start, stop, hz = window["start_sample"], window["stop_sample"], window["sfreq"]
    if args.cross_fitting_runs:
        seeds = cross_fitted_labels(args.cross_fitting_runs, args.lmdb)
    else:
        if start:
            parser.error("cropped trials require --cross-fitting-runs to verify the origin of the teacher targets")
        teachers = args.teachers or Path("data/source/teacher_labels")
        seeds = {path.name: path for path in sorted(teachers.iterdir()) if path.is_dir()}
        if not seeds:
            parser.error(f"no teacher soft-label directories in {teachers}")
    args.out.mkdir(parents=True, exist_ok=True)
    readme = [
        "# PhysioNet-MI with REVE teacher labels",
        "",
        "Built by `scripts/build_dataset.py`; this folder is all the training code needs.",
        "",
        "`train.npz`, `val.npz`, `test.npz`, each with:",
        "",
        f"- `x` [N, 64, {stop - start}] float32 in uV, [{start / hz:g}, {stop / hz:g}) s after cue at {hz} Hz",
        "- channel order follows `src/muwave/montage.json`",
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
        "| split | labels | balanced acc | acc | NLL | mean max prob |",
    ]
    labels.append("|---|---|---|---|---|---|")
    for split, teacher_file in TEACHER_FILES.items():
        x, y, keys = read_split(args.lmdb, split)
        if x.shape[1:] != (64, stop - start):
            raise ValueError(f"{split}: signal shape {x.shape} disagrees with the stored window {window}")
        per_seed = [read_teacher(path / teacher_file, keys, y) for path in seeds.values()]
        teacher = np.mean(per_seed, axis=0).astype(np.float32)
        np.savez(args.out / f"{split}.npz", x=x, y=y, keys=np.array(keys), teacher=teacher)

        readme.append(f"| {split} | {len(keys)} | {len({key[:4] for key in keys})} | {np.bincount(y).tolist()} |")
        labels += [f"| {split} | {seed} | {quality(probs, y)} |" for seed, probs in zip(seeds, per_seed)]
        labels.append(f"| {split} | **mean = `teacher`** | {quality(teacher, y)} |")
        print(f"{split}: {len(keys)} trials, teacher balanced acc | acc | NLL | mean max prob = {quality(teacher, y)}")
        if split == "test" and args.cross_fitting_runs:
            refs = {"15-teacher ensemble": classification_metrics(teacher, y)["balanced_acc"]}
            (args.out / "teacher_references.json").write_text(json.dumps(refs, indent=2) + "\n")

    (args.out / "README.md").write_text("\n".join(readme + labels) + "\n")
    (args.out / "window.json").write_text(json.dumps(window) + "\n")
    print(f"saved to {args.out}")


if __name__ == "__main__":
    main()

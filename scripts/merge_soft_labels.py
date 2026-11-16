"""Average the soft labels of several cross-fitting runs (one per seed) into one set of teacher labels.

    uv run python scripts/merge_soft_labels.py RUN_DIR [RUN_DIR ...] --out data/downstream/PhysioNet-MI/soft_labels_ens3

RUN_DIR is an output directory of reve_eeg/src/dt_cross_fitting.py (it contains data/soft_labels/*.npz).
Every train trial has one out-of-fold prediction per run, every val/test trial one K-teacher ensemble per run;
the merged label is their mean. The trials stay the same, only the labels get less noisy.

Output, joined with the dataset by `ids` (= LMDB keys):

    train_oof.npz      ids, labels, groups (subjects), probs, logits
    val_ensemble.npz   ids, labels, probs, logits, teacher_logits [n_runs * K, N, C]
    test_ensemble.npz  same as val

`probs` is the mean of the runs' temperature-scaled probabilities (what the students are trained on),
`logits` the mean of the runs' raw logits.
"""

import argparse
from pathlib import Path

import numpy as np

from muwave.metrics import classification_metrics


def describe(name: str, probs: np.ndarray, labels: np.ndarray):
    m = classification_metrics(probs, labels)
    print(
        f"  {name:28} acc {m['acc']:.4f}  bal_acc {m['balanced_acc']:.4f}  "
        f"NLL {m['nll']:.4f}  conf {m['mean_max_prob']:.4f}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("runs", nargs="+", type=Path, help="cross-fitting run directories")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    for name in ("train_oof", "val_ensemble", "test_ensemble"):
        parts = [np.load(run / "data" / "soft_labels" / f"{name}.npz") for run in args.runs]
        ids, labels = parts[0]["ids"], parts[0]["labels"]
        for run, part in zip(args.runs, parts):
            if not (np.array_equal(part["ids"], ids) and np.array_equal(part["labels"], labels)):
                raise ValueError(f"{run}: {name} ids/labels differ from {args.runs[0]}")

        merged = {
            "ids": ids,
            "labels": labels,
            "probs": np.mean([part["probs"] for part in parts], axis=0).astype(np.float32),
            "logits": np.mean([part["logits"] for part in parts], axis=0).astype(np.float32),
        }
        if name == "train_oof":
            merged["groups"] = parts[0]["groups"]
        else:
            merged["teacher_logits"] = np.concatenate([part["teacher_logits"] for part in parts])
        np.savez_compressed(args.out / f"{name}.npz", **merged)

        print(name)
        for run, part in zip(args.runs, parts):
            describe(run.name[-28:], part["probs"], labels)
        describe(f"mean of {len(parts)} runs", merged["probs"], labels)
    print(f"saved to {args.out}")


if __name__ == "__main__":
    main()

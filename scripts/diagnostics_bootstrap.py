"""Recompute the original student comparisons using a paired bootstrap over test participants."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from muwave.metrics import classification_metrics, softmax


TEACHER = "15-teacher-ensemble"
# SHA256 of "key,label\n" rows in the original 0–4 s test NPZ. Historical logits contain no trial IDs.
LEGACY_TEST_DIGEST = "98e7fed312e4e1bb5a24cd78d1ea1958754ccf9cdd92d822993ebd1021e572db"
SMALL = "eegnet-4k_pos-mlp_kd0.5"
BEST = "eegnet-17k_pos-mlp_kd0.5"
BASE = "eegnet-4k_pos-none_hard"
MINI = "reve-68k_pos-reve_kd1"
V1 = [
    (BEST, MINI),
    (TEACHER, BEST),
    ("eegnet-17k_pos-none_kd1", "eegnet-17k_pos-none_hard"),
    (BEST, "eegnet-17k_pos-mlp_hard"),
    (BEST, SMALL),
    (MINI, "reve-68k_pos-mlp_kd1"),
]
V2 = [
    (BEST, BASE),
    (SMALL, BASE),
    (TEACHER, BEST),
    (BEST, SMALL),
    (BASE, MINI),
    (SMALL, "reve-4k_pos-reve_kd1"),
    (MINI, "reve-68k_pos-mlp_kd1"),
    (MINI, "reve-4k_pos-reve_kd1"),
    ("reve-68k_pos-mlp_kd1", "reve-4k_pos-mlp_kd1"),
]
for size in ("4k", "17k"):
    prefix = f"eegnet-{size}_pos-"
    V2.extend(
        [
            (prefix + "none_kd0.5", prefix + "none_hard"),
            (prefix + "mlp_hard", prefix + "none_hard"),
            (prefix + "mlp_kd0.5", prefix + "mlp_hard"),
            (prefix + "mlp_kd0.5", prefix + "none_kd0.5"),
        ]
    )


def aligned_logits(run, keys, y):
    """Align new keyed archives. Legacy logits follow the original test NPZ row order."""
    with np.load(run / "predictions.npz") as archive:
        logits = archive["test_logits"]
        if logits.shape != (len(y), 4) or not np.isfinite(logits).all():
            raise ValueError(f"{run}: invalid test logits")
        if "test_keys" in archive:
            saved = archive["test_keys"].tolist()
            index = {k: i for i, k in enumerate(saved)}
            if len(index) != len(saved) or set(index) != set(keys):
                raise ValueError(f"{run}: test keys differ")
            order = [index[k] for k in keys]
            if not np.array_equal(archive["test_labels"][order], y):
                raise ValueError(f"{run}: test labels differ")
            logits = logits[order]
        else:
            trial_order = "".join(f"{key},{label}\n" for key, label in zip(keys, y, strict=True))
            if hashlib.sha256(trial_order.encode()).hexdigest() != LEGACY_TEST_DIGEST:
                raise ValueError(f"{run}: unkeyed logits require the original ordered 0–4 s test trials")
    metrics = json.loads((run / "metrics.json").read_text())["test"]
    actual = classification_metrics(softmax(logits), y)
    for metric in ("n", "acc", "balanced_acc", "nll"):
        if not np.isclose(metrics[metric], actual[metric], rtol=0, atol=1e-7):
            raise ValueError(f"{run}: {metric} differs from archived test evaluation")
    return logits


def collect(exp, test):
    with np.load(test) as dataset:
        keys, y, teacher = dataset["keys"], dataset["y"], dataset["teacher"]
    if len(set(keys)) != len(y) or len(keys) != len(y) or set(y) != set(range(4)):
        raise ValueError("Expected distinct test keys with four classes")
    if teacher.shape != (len(y), 4) or (teacher < 0).any() or not np.allclose(teacher.sum(1), 1):
        raise ValueError("Invalid teacher probabilities")
    subjects = np.array([key.split("R")[0] for key in keys])
    names = np.unique(subjects)
    masks = np.array([[(subjects == subject) & (y == c) for c in range(4)] for subject in names])
    totals = masks.sum(2)
    if (totals == 0).any():
        raise ValueError("Each test participant must cover all classes")
    predictions = {TEACHER: {"ensemble": teacher.argmax(1)}}
    for path in sorted(exp.glob("*/seed*/predictions.npz")):
        run = path.parent
        predictions.setdefault(run.parent.name, {})[run.name] = aligned_logits(run, keys, y).argmax(1)
    if len(predictions) == 1:
        raise ValueError(f"No student predictions under {exp}")
    rows = []
    for model, runs in predictions.items():
        # Integer sums across seed-specific predictions retain mean single-model accuracy.
        correct = masks @ np.sum(np.array(list(runs.values())) == y, axis=0)
        for name, n, hits in zip(names, totals, correct, strict=True):
            row = {"model": model, "seeds": "|".join(runs), "participant": name}
            row.update({f"trials_{c}": n[c] for c in range(4)})
            row.update({f"correct_{c}": hits[c] for c in range(4)})
            rows.append(row)
    return rows


def compare(rows, pairs, draws, seed, *, expected_seeds=None):
    if draws < 1:
        raise ValueError("Number of bootstrap draws must be positive")
    groups = {}
    for row in rows:
        subjects = groups.setdefault(row["model"], {})
        subject = row["participant"]
        if subject in subjects:
            raise ValueError(f"Duplicate participant {subject} in {row['model']}")
        subjects[subject] = row
    if not groups:
        raise ValueError("Empty participant counts")
    names = sorted(next(iter(groups.values())))
    totals, scores = None, {}
    for model, subjects in groups.items():
        if sorted(subjects) != names or len({r["seeds"] for r in subjects.values()}) != 1:
            raise ValueError(f"{model}: unmatched participants or seeds")
        n = np.array([[int(subjects[s][f"trials_{c}"]) for c in range(4)] for s in names])
        if totals is not None and not np.array_equal(totals, n):
            raise ValueError(f"{model}: unmatched trial counts")
        totals = n
        seeds = subjects[names[0]]["seeds"].split("|")
        if expected_seeds is not None and model != TEACHER and set(seeds) != expected_seeds:
            raise ValueError(f"{model}: expected seeds {sorted(expected_seeds)}")
        num_seeds = len(seeds)
        hits = np.array([[int(subjects[s][f"correct_{c}"]) for c in range(4)] for s in names])
        if (n <= 0).any() or (hits < 0).any() or (hits > n * num_seeds).any():
            raise ValueError(f"{model}: inconsistent class counts")
        scores[model] = hits / num_seeds
    indices = np.random.default_rng(seed).integers(len(names), size=(draws, len(names)))
    denominators = totals[indices].sum(1)
    contrasts = []
    for a, b in pairs:
        delta = scores[a] - scores[b]
        gain = (delta.sum(0) / totals.sum(0)).mean()
        sample = (delta[indices].sum(1) / denominators).mean(1)
        low, high = np.quantile(sample, [0.025, 0.975])
        contrasts.append({"model_a": a, "model_b": b, "delta_ba": gain, "ci_low": low, "ci_high": high})
    return contrasts


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    gather = commands.add_parser("collect", help="Build sufficient statistics from local predictions")
    gather.add_argument("exp", type=Path)
    gather.add_argument("test", type=Path, help="Original test.npz with labels, keys and teacher probabilities")
    gather.add_argument("out", type=Path)
    report = commands.add_parser("compare", help="Recompute archived contrasts from participant counts")
    report.add_argument("series", choices=("v1", "v2"))
    report.add_argument("counts", type=Path)
    report.add_argument("out", type=Path)
    report.add_argument("--draws", type=int, default=10_000)
    report.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.command == "collect":
        rows = collect(args.exp, args.test)
    else:
        with args.counts.open(newline="") as stream:
            rows = compare(
                csv.DictReader(stream),
                V1 if args.series == "v1" else V2,
                args.draws,
                args.seed,
                expected_seeds={"seed0", "seed1", "seed2"} if args.series == "v2" else None,
            )
    write_csv(args.out, rows)


if __name__ == "__main__":
    main()

"""Report paired changes in balanced accuracy over windows, models, seeds and held-out people."""

import csv
import json
import sys
from pathlib import Path

import numpy as np


MODELS = ("REVE", "EEGNet")
WINDOWS = ("0s4s", "1s5s")
SEEDS = (0, 1, 2)


def scores(run, split, keys, labels):
    with np.load(run / "predictions.npz") as z:
        if not np.array_equal(z[f"{split}_keys"], keys) or not np.array_equal(z[f"{split}_labels"], labels):
            raise ValueError(f"{run}: {split} trial IDs or labels differ from the manifest")
        logits = z[f"{split}_logits"]
        if logits.shape != (len(keys), 4) or not np.isfinite(logits).all():
            raise ValueError(f"{run}: invalid {split} predictions")
        return (logits.argmax(1) == labels).astype(int)


def main(root):
    lines = ["# Full REVE and supervised EEGNet on matched trials", ""]
    with (root / "trials.csv").open() as f:
        trials = [r for r in csv.DictReader(f) if r["status"] == "paired"]
    for split in ("val", "test"):
        rows = [r for r in trials if r["split"] == split]
        keys = [r["key"] for r in rows]
        labels = np.array([int(r["label"]) for r in rows])
        subjects, sub = np.unique([k[:4] for k in keys], return_inverse=True)
        counts = np.zeros((len(subjects), 4), dtype=int)
        np.add.at(counts, (sub, labels), 1)
        if (counts == 0).any():
            raise ValueError(f"{split}: missing class in a subject")
        # Resample whole subjects together across both models, windows and all fixed seeds.
        weights = np.random.default_rng(0).multinomial(len(subjects), np.full(len(subjects), 1 / len(subjects)), 10000)
        denominator = weights @ counts
        lines.extend([f"## {split} · balanced accuracy (%)", "",
                      "| Model and window | Seed 0 | Seed 1 | Seed 2 | Mean ± SD |",
                      "|---|---:|---:|---:|---:|"])
        by_seed, bootstrap = {}, {}
        for model in MODELS:
            for window in WINDOWS:
                values, replicates = [], []
                for seed in SEEDS:
                    base = root / window
                    run = base / "reve" if model == "REVE" else base / "eegnet/eegnet-17k_pos-mlp_hard"
                    run = run / f"seed{seed}"
                    correct = scores(run, split, keys, labels)
                    hits = np.zeros_like(counts)
                    np.add.at(hits, (sub, labels), correct)
                    value = (hits.sum(0) / counts.sum(0)).mean()
                    metrics = (json.loads((run / "plots/summary.json").read_text())["metrics_T1"] if model == "REVE"
                               else json.loads((run / "metrics.json").read_text()))
                    if not np.isclose(value, metrics[split]["balanced_acc"]) or metrics[split]["n"] != len(keys):
                        raise ValueError(f"{run}: {split} score differs from checkpoint evaluation")
                    values.append(100 * value)
                    replicates.append(100 * ((weights @ hits) / denominator).mean(axis=1))
                by_seed[model, window] = np.array(values)
                bootstrap[model, window] = np.mean(replicates, axis=0)
                cells = " | ".join(f"{v:.2f}" for v in values)
                lines.append(f"| {model} {window} | {cells} | {np.mean(values):.2f} ± {np.std(values, ddof=1):.2f} |")
        lines.extend(["", "| Paired difference (pp) | Seed 0 | Seed 1 | Seed 2 | Mean | 95% subject bootstrap CI |",
                      "|---|---:|---:|---:|---:|---:|"])
        contrasts = [((m, "1s5s"), (m, "0s4s")) for m in MODELS]
        contrasts += [(("REVE", w), ("EEGNet", w)) for w in WINDOWS]
        for a, b in contrasts:
            delta = by_seed[a] - by_seed[b]
            lo, hi = np.percentile(bootstrap[a] - bootstrap[b], [2.5, 97.5])
            cells = " | ".join(f"{d:+.2f}" for d in delta)
            lines.append(f"| {' '.join(a)} − {' '.join(b)} | {cells} | {delta.mean():+.2f} | [{lo:+.2f}, {hi:+.2f}] |")
        lines.append("")
    report = "\n".join(lines) + "\n"
    (root / "comparison.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

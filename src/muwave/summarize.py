"""Aggregate the finished runs of an experiment over seeds.

    uv run python -m muwave.summarize runs/students_v1

Prints a markdown table (one row per model x position mode x target, mean ± std over seeds) and writes it to
<exp>/summary.md, together with summary.csv and summary.png (test balanced accuracy vs parameter count).
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from muwave import plots
from muwave.models.students import STUDENTS


POS_ORDER = ("none", "mlp", "reve")
# Test balanced accuracy of the teachers (from the REVE fork's experiment log), drawn as reference lines.
REFERENCES = {"REVE-Base teacher": 0.650, "15-teacher ensemble": 0.677}
EXPERIMENT_FIELDS = (
    "epochs", "batch_size", "lr", "weight_decay", "warmup_epochs", "mixup",
    "device", "torch", "smoke", "dataset_sha256", "training_code_sha256",
)


def validate_experiment(exp_dir: Path, config: dict | None = None, replacing: Path | None = None):
    """Keep distinct training cohorts and recipes out of a shared summary."""
    for path in exp_dir.glob("*/seed*/metrics.json"):
        if path.parent == replacing:
            continue
        config_path = path.with_name("config.json")
        # Metrics-only archives can still be summarized together. Adding a newly fingerprinted seed will fail.
        previous = json.loads(config_path.read_text()) if config_path.is_file() else {}
        if config is None:
            config = previous
            continue
        changed = [key for key in EXPERIMENT_FIELDS if config.get(key) != previous.get(key)]
        if changed:
            raise ValueError(f"{path.parent}: conflicting experiment settings ({', '.join(changed)}). "
                             "Use a fresh --exp for a different training series.")


def teacher_references(exp_dir: Path) -> dict[str, float]:
    path = exp_dir / "teacher_references.json"
    return json.loads(path.read_text()) if path.exists() else {}


def mean_std(values: list[float]) -> tuple[float, float]:
    return float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def collect(exp_dir: Path) -> list[dict]:
    """One row per configuration, sorted by model size, position mode and alpha."""
    validate_experiment(exp_dir)
    runs = defaultdict(list)
    for path in sorted(exp_dir.glob("*/seed*/metrics.json")):
        metrics = json.loads(path.read_text())
        runs[metrics["model"], metrics["pos"], metrics["alpha"]].append(metrics)

    rows = []
    for model, pos, alpha in sorted(runs, key=lambda k: (list(STUDENTS).index(k[0]), POS_ORDER.index(k[1]), k[2])):
        seeds = runs[model, pos, alpha]
        row = {
            "model": model,
            "family": model.split("-")[0],
            "pos": pos,
            "target": seeds[0]["target"],
            "n_params": seeds[0]["n_params"],
            "n_seeds": len(seeds),
        }
        for split in ("test", "val"):
            mean, std = mean_std([s[split]["balanced_acc"] for s in seeds])
            row[f"{split}_balanced_acc_mean"], row[f"{split}_balanced_acc_std"] = mean, std
        row["train_acc"] = np.mean([s["train"]["acc"] for s in seeds])
        row["test_nll"] = np.mean([s["test"]["nll"] for s in seeds])
        row["temperature"] = np.mean([s["temperature"] for s in seeds])
        agreements = [s["teacher_agreement"]["test"]["agreement"] for s in seeds if "teacher_agreement" in s]
        row["teacher_agreement"] = np.mean(agreements) if agreements else None
        row["best_epoch"] = np.mean([s["best_epoch"] for s in seeds])
        rows.append(row)
    return rows


def markdown(rows: list[dict]) -> str:
    columns = ["model", "pos", "target", "params", "seeds", "test bal. acc", "val bal. acc", "train acc"]
    columns += ["test NLL", "T", "teacher agr.", "best epoch"]
    lines = ["| " + " | ".join(columns) + " |", "|---" * len(columns) + "|"]
    best = max(row["test_balanced_acc_mean"] for row in rows)
    for row in rows:
        test = f"{row['test_balanced_acc_mean']:.3f} ± {row['test_balanced_acc_std']:.3f}"
        agreement = "—" if row["teacher_agreement"] is None else f"{row['teacher_agreement']:.3f}"
        lines.append(
            f"| {row['model']} | {row['pos']} | {row['target']} | {row['n_params']:,} | {row['n_seeds']} | "
            f"{f'**{test}**' if row['test_balanced_acc_mean'] == best else test} | "
            f"{row['val_balanced_acc_mean']:.3f} ± {row['val_balanced_acc_std']:.3f} | {row['train_acc']:.3f} | "
            f"{row['test_nll']:.3f} | {row['temperature']:.2f} | {agreement} | "
            f"{row['best_epoch']:.0f} |",
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("exp_dir", type=Path, help="experiment directory, e.g. runs/students_v1")
    exp_dir = parser.parse_args(argv).exp_dir

    rows = collect(exp_dir)
    if not rows:
        print(f"no finished runs in {exp_dir}")
        return
    table = markdown(rows)
    print(table)
    (exp_dir / "summary.md").write_text(table + "\n")
    with open(exp_dir / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    try:
        plots.plot_summary(
            rows, exp_dir / "summary.png", f"{exp_dir.name}: test balanced accuracy",
            teacher_references(exp_dir) if any(row["teacher_agreement"] is not None for row in rows) else {},
        )
    except Exception as error:  # noqa: BLE001
        print(f"WARNING: summary plot failed: {error!r}")
    print(f"\nsummary.md, summary.csv and summary.png saved to {exp_dir}")


if __name__ == "__main__":
    main()

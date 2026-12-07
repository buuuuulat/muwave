"""Extract small, model-independent inputs for the 0–4 s research report."""

import csv
import json

import numpy as np


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No records for {path.name}")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def collect(project, out):
    students = project / "runs/students_v2"
    teachers = project / "data/teachers/physio_mixup_last_ft10"
    with np.load(project / "data/physionet_mi/test.npz") as data:
        keys, labels = data["keys"], data["y"]
        predictions = data["teacher"].argmax(axis=1)
    if len(set(keys)) != len(keys) or labels.shape != keys.shape:
        raise ValueError("Invalid trial keys or labels")
    ensemble_ba = np.mean([np.mean(predictions[labels == c] == c) for c in range(4)])
    teacher_rows = []
    for path in sorted(teachers.glob("seed*/plots/summary.json")):
        row = json.loads(path.read_text())
        teacher_rows.append(
            dict(
                seed=path.parents[1].name,
                **{
                    f"{split}_{metric}": row["metrics_T1"][split][metric]
                    for split in ("val", "test")
                    for metric in ("balanced_acc", "nll", "ece")
                },
                temperature=row["temperature_fitted_on_val"],
            )
        )
    if len(teacher_rows) != 3:
        raise ValueError(f"Expected three full-data teachers in {teachers}")
    curves, metrics = [], []
    for path in sorted(students.glob("*/seed*/metrics.json")):
        config = path.parents[1].name
        m = json.loads(path.read_text())
        metrics.append({"configuration": config, "seed": m["seed"], "test_ece": m["test"]["ece"]})
        if config.startswith("eegnet-17k_pos-mlp_"):
            with path.with_name("history.csv").open(newline="") as stream:
                curves.extend(
                    {
                        "configuration": config,
                        "seed": m["seed"],
                        "best_epoch": m["best_epoch"],
                        "epoch": r["epoch"],
                        "val_balanced_acc": r["val_balanced_acc"],
                        "train_acc": r["train_acc"],
                    }
                    for r in csv.DictReader(stream)
                )
    if len(metrics) != 42 or len({r["configuration"] for r in metrics}) != 14:
        raise ValueError("Expected the complete students_v2 sweep of 14 configurations × 3 seeds")
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "learning_curves.csv", curves)
    write_csv(out / "student_metrics.csv", metrics)
    write_csv(out / "teacher_metrics.csv", teacher_rows)
    write_csv(out / "ensemble.csv", [{"test_balanced_acc": ensemble_ba}])

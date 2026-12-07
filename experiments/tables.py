"""Generate the eight experimental tables from measurements in the release archive."""

import csv
from collections import defaultdict

import numpy as np
from collect import write_csv


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def mean(rows, field):
    return float(np.mean([float(r[field]) for r in rows]))


def paired_intervals(rows, baseline):
    intervals = {baseline: (0.0, 0.0)}
    for row in rows:
        a, b = row["model_a"], row["model_b"]
        lo, hi = 100 * float(row["ci_low"]), 100 * float(row["ci_high"])
        if b == baseline:
            intervals[a] = (lo, hi)
        elif a == baseline:
            intervals[b] = (-hi, -lo)
    return intervals


def render(archive, research, derived, out):
    out.mkdir(parents=True, exist_ok=True)
    inputs = archive / "research_inputs"
    students = {f"{r['model']}_pos-{r['pos']}_{r['target']}": r for r in read(archive / "students_v2/summary.csv")}
    teacher = read(inputs / "teacher_metrics.csv")
    teacher_ba = 100 * mean(teacher, "test_balanced_acc")
    ensemble = 100 * float(read(inputs / "ensemble.csv")[0]["test_balanced_acc"])
    uncalibrated = defaultdict(list)
    for row in read(inputs / "student_metrics.csv"):
        uncalibrated[row["configuration"]].append(row)
    baseline = "eegnet-4k_pos-none_hard"
    baseline_ba = 100 * float(students[baseline]["test_balanced_acc_mean"])
    intervals = paired_intervals(read(derived / "diagnostics/v2_contrasts.csv"), baseline)
    cpu = read(research / "cpu_benchmark/benchmark.csv")
    n_teacher = int(next(r["parameters"] for r in cpu if r["model"] == "REVE-Base"))
    main = [
        {
            "model": "REVE 15-teacher ensemble",
            "parameters": n_teacher * 15,
            "test_ba_pct": ensemble,
            "seed_sd_pp": "",
            "val_ba_pct": "",
            "difference_pp": ensemble - baseline_ba,
            "ci_low_pp": "",
            "ci_high_pp": "",
            "test_nll": "",
            "test_ece": "",
        },
        {
            "model": "REVE-Base",
            "parameters": n_teacher,
            "test_ba_pct": teacher_ba,
            "seed_sd_pp": 100 * np.std([float(r["test_balanced_acc"]) for r in teacher], ddof=1),
            "val_ba_pct": 100 * mean(teacher, "val_balanced_acc"),
            "difference_pp": teacher_ba - baseline_ba,
            "ci_low_pp": "",
            "ci_high_pp": "",
            "test_nll": mean(teacher, "test_nll"),
            "test_ece": mean(teacher, "test_ece"),
        },
    ]
    for model in (baseline, "eegnet-4k_pos-mlp_kd0.5", "eegnet-17k_pos-mlp_kd0.5", "reve-68k_pos-reve_kd1"):
        row = students[model]
        ba = 100 * float(row["test_balanced_acc_mean"])
        lo, hi = intervals[model]
        main.append(
            {
                "model": model,
                "parameters": row["n_params"],
                "test_ba_pct": ba,
                "seed_sd_pp": 100 * float(row["test_balanced_acc_std"]),
                "val_ba_pct": 100 * float(row["val_balanced_acc_mean"]),
                "difference_pp": ba - baseline_ba,
                "ci_low_pp": lo,
                "ci_high_pp": hi,
                "test_nll": row["test_nll"],
                "test_ece": mean(uncalibrated[model], "test_ece"),
            }
        )
    write_csv(out / "main.csv", main)
    ablations, calibration = [], []
    for model, row in students.items():
        if row["family"] == "eegnet":
            ablations.append(
                {
                    "model": model,
                    "parameters": row["n_params"],
                    "test_ba_pct": 100 * float(row["test_balanced_acc_mean"]),
                    "seed_sd_pp": 100 * float(row["test_balanced_acc_std"]),
                }
            )
        if row["model"] == "eegnet-17k":
            calibration.append(
                {
                    "model": model,
                    "test_nll": row["test_nll"],
                    "test_ece": mean(uncalibrated[model], "test_ece"),
                    "temperature": row["temperature"],
                    "agreement_pct": 100 * float(row["teacher_agreement"]),
                }
            )
    calibration.append(
        {
            "model": "REVE-Base",
            "test_nll": mean(teacher, "test_nll"),
            "test_ece": mean(teacher, "test_ece"),
            "temperature": mean(teacher, "temperature"),
            "agreement_pct": "",
        }
    )
    write_csv(out / "ablation.csv", ablations)
    write_csv(out / "calib.csv", calibration)
    timings = defaultdict(dict)
    for row in cpu:
        timing = timings[row["model"]]
        timing.update(model=row["model"], fp32_mb=int(row["fp32_bytes"]) / 1e6)
        for metric in ("median_ms", "p95_ms"):
            repeats = [float(v) for k, v in row.items() if k.startswith(metric + "_r") and v]
            timing[f"threads_{row['threads']}_{metric}_min"] = min(repeats)
            timing[f"threads_{row['threads']}_{metric}_max"] = max(repeats)
    write_csv(out / "cpu.csv", list(timings.values()))
    write_csv(
        out / "stream.csv",
        [
            {
                k: row[k]
                for k in (
                    "model",
                    "batch_p95_ms",
                    "response_median_ms",
                    "response_p95_ms",
                    "response_max_ms",
                    "state_bytes",
                )
            }
            for row in read(derived / "esp32s3/streaming-summary.csv")
        ],
    )
    adapt = read(research / "one_shot_kd_vs_hard/per_config.csv")
    (reve,) = (
        r
        for r in read(archive / "one_shot_0s4s_mps/summary.csv")
        if r["model"] == "physio_mixup_last_ft10_seed0" and r["split"] == "test"
    )
    adapt.append(
        {
            "configuration": "REVE-Base seed 0",
            "before_pct_mean": 100 * float(reve["before"]),
            "before_pct_std": "",
            "after_pct_mean": 100 * float(reve["after"]),
            "after_pct_std": "",
            "gain_pp_mean": reve["gain_pp"],
            "gain_pp_std": "",
        }
    )
    write_csv(out / "adapt.csv", adapt)
    write_csv(out / "adabn.csv", read(research / "adabn/per_config.csv"))
    fields = ("configuration", "min_pct", "q25_pct", "median_pct", "mean_pct", "below_50")
    write_csv(
        out / "subjects.csv",
        [
            {k: r[k] for k in fields}
            for r in read(research / "per_subject_kd/summary.csv")
            if r["statistic"] == "distribution"
        ],
    )

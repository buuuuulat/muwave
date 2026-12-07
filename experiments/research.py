# ruff: noqa: PLC0415 -- load only the optional dependencies of the selected command.
"""Reproduce the 0–4 s research report and the four additional evaluations."""

import argparse
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "docs/results"
DEFAULT_OUT = ROOT / "runs/research"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    report = sub.add_parser("report", help="Render 11 PDF/PNG figures and eight CSV tables from the release archive")
    report.add_argument("--archive", type=Path, default=ARCHIVE)
    report.add_argument("--derived", type=Path, help="Directory with rebuilt diagnostics/ and esp32s3/ CSVs")
    report.add_argument(
        "--research-results", type=Path, help="Override the four archived evaluations with fresh results"
    )
    report.add_argument("--out", type=Path, default=ROOT / "build/research")
    collect = sub.add_parser("collect", help="Extract compact report inputs from the original full 0–4 s runs")
    collect.add_argument("--project", type=Path, default=ROOT)
    collect.add_argument("--out", type=Path, default=ROOT / "build/research_inputs")
    for command, desc in (
        ("one-shot", "Evaluate 15 checkpoints and summarize matched KD vs hard contrasts"),
        ("adabn", "Evaluate BatchNorm calibration using the one-shot episodes and baselines"),
        ("per-subject", "Compare models on full test trials by participant"),
        ("cpu", "Measure fresh-process CPU latency and memory on an idle Mac"),
    ):
        task = sub.add_parser(command, help=desc)
        task.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Parent directory for the four evaluations")
        if command == "one-shot":
            task.add_argument("--analysis-only", action="store_true", help="Use evaluation outputs already in --out")
            task.add_argument(
                "--reference",
                type=Path,
                default=ARCHIVE / "one_shot_kd_vs_hard/evaluation",
                help="Reference manifests, summary and predictions from the original one-shot protocol",
            )
    args = parser.parse_args()
    out = args.out.resolve()
    if out.is_relative_to(ARCHIVE) or (args.command == "report" and out.is_relative_to(args.archive.resolve())):
        parser.error("Choose an output outside the archived release measurements")
    if args.command == "report":
        from figures import plots
        from tables import render

        research = args.research_results or args.archive
        derived = args.derived or args.archive
        render(args.archive, research, derived, out / "tables")
        plots.render(args.archive, research, derived, out / "figures")
        return
    if args.command == "collect":
        from collect import collect as extract

        extract(args.project, out)
        return
    os.environ["MUWAVE_RESEARCH_RESULTS"] = str(out)
    if args.command == "one-shot":
        os.environ["MUWAVE_ONE_SHOT_REFERENCE"] = str(args.reference.resolve())
        from analyze_kd_vs_hard import main as analyze
        from evaluation import CONFIGS, STUDENTS

        if not args.analysis_only:
            runs = [STUDENTS / directory / f"seed{s}" for directory in CONFIGS.values() for s in range(3)]
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/eval_one_shot.py"),
                    "--device",
                    "cpu",
                    "--runs",
                    *runs,
                    "--out",
                    out / "one_shot_kd_vs_hard/evaluation",
                ],
                check=True,
            )
        analyze()
    elif args.command == "adabn":
        from eval_adabn import evaluate, summarize

        summarize(evaluate())
    elif args.command == "per-subject":
        from per_subject_kd import main as evaluate

        evaluate()
    else:
        from cpu_benchmark import main as benchmark

        benchmark()


if __name__ == "__main__":
    main()

"""Run MuWave experiments and rebuild the published results from the repository root."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from muwave import artifacts


# Each entry selects one published protocol. The launchers own its settings and resume logic.
PHYSIONET_RECIPES = {
    "prepare": ("0s4s", "prepare", "Prepare 0–4 s student data using existing teacher labels."),
    "crossfit": ("0s4s", "crossfit", "Train three sets of five out-of-fold REVE teachers on 0–4 s (long, CUDA)."),
    "teachers": ("0s4s", "full", "Train three full-data REVE teachers on 0–4 s (long, CUDA)."),
    "students-v1": ("0s4s", "students-v1", "Repeat the exploratory 0–4 s student sweep (long training)."),
    "students-v2": ("0s4s", "students-v2", "Repeat the final 0–4 s student sweep (long training)."),
    "full-1s4s": ("1s4s", "full", "Train three full-data REVE teachers on 1–4 s (long, CUDA)."),
    "crossfit-1s4s": ("1s4s", "crossfit", "Train out-of-fold teachers and prepare 1–4 s data (long, CUDA)."),
    "students-1s4s": ("1s4s", "students-v2", "Repeat the final student sweep on 1–4 s (long training)."),
}
PAIRED_RECIPES = {
    "paired-prepare": ("prepare", "Download EDFs and prepare the matched 0–4 s and 1–5 s windows (Linux)."),
    "paired-windows": ("all", "Train and compare teachers and students on both windows (long, Linux/CUDA)."),
    "paired-repeat": ("repeat", "Repeat REVE seed 2 on 1–5 s in a completed paired run (long, Linux/CUDA)."),
}
FEW_SHOT_HELP = "Compare head-only and full-model adaptation on saved checkpoints (long evaluation)."
BENCHMARKS = {
    "export": ("export.py", "RUN", "Export an EEGNet checkpoint and FP32 firmware fixtures."),
    "precision": ("precision.py", "RUN", "Validate reduced precision and export firmware fixtures."),
    "impulse": ("impulse.py", "RUN", "Measure a checkpoint's response to an impulse by sample."),
    "capture": ("capture.py", "PORT LOG", "Reset a flashed board and capture UART measurements."),
    "host": ("host.py", "", "Check exported fixtures against the C++ host implementation."),
    "report": ("report.py", "", "Rebuild ESP32-S3 tables from archived measurements."),
    "streaming-summary": ("summarize_streaming.py", "UART_LOG BATCH_CSV OUT_CSV", "Summarize streaming measurements."),
}
LABELS = ("EEGNet-17k", "EEGNet-4k", "REVE-Base")


def add_physionet_options(parser, stage):
    """Keep the CLI and the Python launcher's accepted arguments in sync."""
    parser.set_defaults(teachers=None, device="cuda", out=None, data=None)
    if stage == "prepare":
        parser.add_argument("--teachers", type=Path, help="directory with the three existing soft-label sets")
    if stage.startswith("students-"):
        parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda", help="training device (default: cuda)")
    if stage != "full":
        action = "read training data from" if stage.startswith("students-") else "write the prepared dataset to"
        parser.add_argument("--data", type=Path, help=f"{action} this NPZ directory")
    if stage == "prepare":
        parser.add_argument("--out", type=Path, help="read existing cross-fitting runs from this directory")
    else:
        parser.add_argument("--out", type=Path, help="write the teacher or student runs to this directory")


def list_commands():
    def show(command, description):
        print(f"  uv run {command:<48} {description}")

    print("Run from the checkout root. Supply your paths for uppercase arguments.\n\nLocal checks and results")
    show("muwave report", "Rebuild all archived tables and figures offline.")
    show("--extra prep muwave verify", "Run the offline regression suite.")
    show("--extra hub muwave download OWNER/DATASET", "Download the prepared 0–4 s student dataset.")
    show("muwave train --help", "Configure a custom student training sweep.")
    show("muwave summarize EXP_DIR", "Summarize completed student runs in an experiment directory.")
    show("muwave one-shot --help", "Set checkpoints and output for one-shot evaluation.")
    show("muwave few-shot --help", "Set checkpoints, shot count and output for few-shot evaluation.")
    print("\nPublished protocols")
    for name, (_, _, description) in PHYSIONET_RECIPES.items():
        command = f"muwave run {name}"
        if name == "prepare":
            command += " --teachers LABEL_DIR"
        show(command, description)
    for name, (_, description) in PAIRED_RECIPES.items():
        show(f"muwave run {name}", description)
    show("muwave run few-shot", FEW_SHOT_HELP)
    print("\nResearch")
    for command, description in (
        ("report", "Render the eleven research figures and eight tables."),
        ("collect", "Extract compact report inputs from saved runs."),
        ("one-shot", "Compare distillation and hard-label training across 15 checkpoints (long evaluation)."),
        ("adabn", "Evaluate participant-specific BatchNorm calibration."),
        ("per-subject", "Compare models for each test participant."),
        ("cpu", "Measure fresh-process CPU latency and memory on an idle Mac (long benchmark)."),
    ):
        show(f"muwave research {command}", description)
    print("\nESP32-S3")
    for name, (_, arguments, description) in BENCHMARKS.items():
        show(f"muwave benchmark {name} {arguments}".rstrip(), description)
    print("\nUse task-specific help, e.g. 'uv run muwave run prepare --help' or 'uv run muwave benchmark host --help'.")
    print("See docs/commands.md for inputs, outputs and examples.")


def run(*args):
    subprocess.run(args, check=True)


def add_recipes(run_parser):
    recipes = run_parser.add_subparsers(dest="recipe", required=True)
    for name, (window, stage, description) in PHYSIONET_RECIPES.items():
        recipe = recipes.add_parser(name, description=description, help=description, allow_abbrev=False)
        add_physionet_options(recipe, stage)
        recipe.set_defaults(launcher=["uv", "run", "--locked", "--extra", "prep", "python",
                                      "scripts/physionet_recipe.py", window, stage])
    for name, (stage, description) in PAIRED_RECIPES.items():
        recipe = recipes.add_parser(name, description=description, help=description, allow_abbrev=False)
        recipe.add_argument("--out", type=Path, help="run directory (default: runs/physionet_mi_paired_0s4s_1s5s)")
        recipe.set_defaults(launcher=["bash", "scripts/physionet_paired_windows.sh", stage])
    recipe = recipes.add_parser("few-shot", description=FEW_SHOT_HELP, help=FEW_SHOT_HELP, allow_abbrev=False)
    recipe.add_argument("output_root", nargs="?", help="output directory (default: runs/few_shot_0s4s_mps)")
    recipe.add_argument("device", choices=("cpu", "mps"), nargs="?", help="evaluation device (default: mps)")
    recipe.set_defaults(launcher=["bash", "scripts/physionet_few_shot.sh"])


def report(out):
    archive = Path("docs/results")
    if out.resolve().is_relative_to(archive.resolve()):
        raise SystemExit("Choose an output directory outside docs/results to preserve the published measurements")
    out.mkdir(parents=True, exist_ok=True)
    python = sys.executable
    for series in ("v1", "v2"):
        run(python, "scripts/diagnostics_bootstrap.py", "compare", series,
            archive / f"diagnostics/{series}_counts.csv", out / f"diagnostics/{series}_contrasts.csv")
    run(python, "benchmarks/esp32s3/report.py", "--out", out / "esp32s3")
    run(python, "experiments/research.py", "report", "--derived", out, "--out", out / "research")
    run(python, "scripts/plot_main_figure.py", archive / "students_v2", "--out", out / "students_v2")
    run(python, "scripts/plot_pooling_attention.py", "--archive", archive / "diagnostics/pooling_attention.json",
        "--out", out / "students_v2/pooling_attention.png")
    for mode in ("one", "few"):
        name = f"{mode}_shot_0s4s_mps"
        run(python, f"scripts/plot_{mode}_shot.py", archive / name, "--out", out / name, "--labels", *LABELS)
    run(python, "scripts/paired_report.py", archive / "paired_windows", "--out", out / "paired_windows")
    run(python, "scripts/full_window_report.py", archive / "full_reve_windows/per_seed.csv", "--out", out / "full_reve")
    print(f"Results written to {out}")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(prog="muwave", description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="list named recipes and command groups")
    fetch = commands.add_parser("download", help="restore verified research inputs from a Hugging Face dataset")
    fetch.add_argument("repository", help="Hugging Face dataset ID (OWNER/DATASET) or dataset URL")
    fetch.add_argument("--group", choices=artifacts.GROUPS, default="dataset",
                       help="prepared EEG and teacher labels (dataset) or archived student predictions (one-shot)")
    fetch.add_argument("--revision", help="Hub commit or tag (default: main)")
    render = commands.add_parser("report", help="rebuild archived tables and figures offline on CPU")
    render.add_argument("--out", type=Path, default=Path("build/report"))
    recipe = commands.add_parser("run", help="execute a data preparation or training protocol")
    add_recipes(recipe)
    benchmark = commands.add_parser("benchmark", help="export, capture or analyze ESP32-S3 measurements")
    benchmark.add_argument("target", choices=BENCHMARKS)
    benchmark.add_argument("options", nargs=argparse.REMAINDER)
    commands.add_parser("verify", help="run the fast regression suite")
    for command, help_text in (
        ("train", "run the student trainer"),
        ("summarize", "aggregate a student sweep"),
        ("research", "repeat participant analyses, CPU measurements or the research report"),
        ("one-shot", "evaluate a set of checkpoints on shared calibration episodes"),
        ("few-shot", "evaluate head-only and full-model participant adaptation"),
    ):
        commands.add_parser(command, add_help=False, help=help_text)
    args, extra = parser.parse_known_args(argv)
    if args.command in {"list", "verify", "report", "benchmark", "run", "download"} and extra:
        parser.error(f"unexpected arguments: {' '.join(extra)}")
    if args.command == "list":
        list_commands()
        return 0
    if args.command in {"train", "summarize"}:
        command = [sys.executable, "-m", f"muwave.{args.command}", *extra]
    else:
        if not Path("scripts/preprocess_physionet_mi.py").is_file():
            parser.error("run this command from the MuWave repository root")
        if args.command == "download":
            try:
                artifacts.download(Path.cwd(), args.repository, args.group, args.revision)
            except (OSError, ValueError) as error:
                parser.exit(1, f"muwave download: {error}\n")
            return 0
        os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))
        if args.command == "report":
            try:
                report(args.out)
            except subprocess.CalledProcessError as error:
                return error.returncode
            return 0
        if args.command == "run":
            command = [*args.launcher, *argv[2:]]
        elif args.command == "verify":
            command = [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"]
        elif args.command == "benchmark":
            python = sys.executable
            if args.target == "capture" and Path(".cache/esp-venv/bin/python").is_file():
                python = ".cache/esp-venv/bin/python"
            script, _, _ = BENCHMARKS[args.target]
            command = [python, f"benchmarks/esp32s3/{script}", *args.options]
        else:
            research = args.command == "research"
            script = "experiments/research.py" if research else f"scripts/eval_{args.command.replace('-', '_')}.py"
            python = sys.executable
            needs_research_env = research and extra and extra[0] in {"one-shot", "adabn", "per-subject", "cpu"}
            reve_python = Path("reve_eeg/.venv/bin/python")
            if "-h" not in extra and "--help" not in extra:
                if needs_research_env and not reve_python.is_file():
                    parser.error("prepare the REVE environment with uv sync --locked --project reve_eeg")
                if needs_research_env or (not research and reve_python.is_file()):
                    python = str(reve_python)
            command = [python, script, *extra]
    return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    sys.exit(main())

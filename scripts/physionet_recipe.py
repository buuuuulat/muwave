"""Reproduce the original and cropped PhysioNet-MI teacher and student experiments."""

import argparse
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

from filelock import FileLock

from muwave.cli import PHYSIONET_RECIPES, add_physionet_options
from muwave.data import dataset_fingerprint, trial_window


ROOT = Path(__file__).resolve().parents[1]
FORK = ROOT / "reve_eeg"
SEEDS = (0, 1, 2)


def call(*args, cwd=ROOT, log=None):
    cmd = [str(a) for a in args]
    print("+", *cmd, flush=True)
    subprocess.run(cmd, check=True, cwd=cwd, stdout=log, stderr=subprocess.STDOUT if log else None)


def prepare_lmdb(db, start):
    expected = {"start_sample": start, "stop_sample": 800, "sfreq": 200}
    if not db.exists():
        db.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=db.parent) as tmp:
            stage = Path(tmp) / "processed"
            call(
                sys.executable,
                "scripts/preprocess_physionet_mi.py",
                "--download",
                "--raw",
                db.parent / "raw",
                "--out",
                stage,
                *(["--drop-first-second"] if start else []),
            )
            stage.rename(db)
    if not (db / "data.mdb").is_file() or trial_window(db) != expected:
        raise ValueError(f"{db}: expected an LMDB with window {expected}")
    call(sys.executable, "scripts/audit_physionet.py", db)


def seed_protocol(run, fingerprint, protocol, completed):
    tag = run / "dataset.sha256"
    recipe_path = run / "recipe.json"
    if (
        completed
        and tag.is_file()
        and tag.read_text().strip() == fingerprint
        and recipe_path.is_file()
        and json.loads(recipe_path.read_text()) == protocol
    ):
        return True
    if completed:
        raise ValueError(
            f"{run}: existing result has a different or unknown recipe or dataset fingerprint. "
            "Use --out NEW_DIRECTORY to preserve it and train a new series."
        )
    if run.exists():
        backup = Path(mkdtemp(dir=run.parent, prefix=f"interrupted_{run.name}-"))
        run.rename(backup / run.name)
        print(f"Preserved incomplete run in {backup}", flush=True)
    return False


def train_teachers(db, out, crossfit, duration):
    call("git", "submodule", "update", "--init", "--", "reve_eeg")
    call("git", "diff", "--quiet", "HEAD", cwd=FORK)
    call("uv", "sync", "--locked", "--python", sys.executable, cwd=FORK)
    py = FORK / ".venv/bin/python"
    call(py, "-c", "import torch; print(torch.cuda.get_device_name(0))", cwd=FORK)
    fingerprint = dataset_fingerprint(db)
    fork_revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=FORK, text=True).strip()
    out.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        run = out / f"seed{seed}"
        manifest = run / "manifest.json"
        done = (
            manifest.is_file() and json.loads(manifest.read_text())["status"] == "finished"
            if crossfit
            else (run / "plots/summary.json").is_file()
        )
        training = [
            FORK / ".venv/bin/torchrun",
            "--standalone",
            "--nproc_per_node=1",
            "src/dt_cross_fitting.py" if crossfit else "src/dt.py",
            "task=physio",
            f"task.data_loader.dataset.path={db}",
            f"task.duration={duration}",
            "pretrained_path=hf:brain-bzh/reve-base",
            "training_mode=lp+ft",
            f"seed={seed}",
            "task.linear_probing.mixup=true",
            "task.fine_tuning.mixup=true",
            "task.fine_tuning.n_epochs=10",
            "task.classifier.pooling=last",
        ]
        protocol = {
            "reve_revision": fork_revision,
            "source": training[3],
            "overrides": [arg for arg in training[4:] if not arg.startswith("task.data_loader.dataset.path=")],
        }
        if crossfit:
            protocol["overrides"].extend(["cross_fitting.n_folds=5", "cross_fitting.group_by=subject"])
            done = done and all((run / f"models/fold_{i}/teacher.pth").is_file() for i in range(5))
        else:
            done = done and all((run / name).is_file() for name in ("model_best.pth", "model_final.pth"))
        if seed_protocol(run, fingerprint, protocol, done):
            continue
        # The fork chooses a different run name if the cross-fit output already exists.
        if crossfit:
            call(
                *training,
                "cross_fitting.n_folds=5",
                "cross_fitting.group_by=subject",
                f"cross_fitting.output_root={out}",
                f"cross_fitting.run_name=seed{seed}",
                cwd=FORK,
            )
            if json.loads(manifest.read_text())["status"] != "finished":
                raise ValueError(f"{run}: cross-fitting did not finish")
        else:
            run.mkdir()
            with (run / "train.log").open("w") as log:
                call(*training, f"hydra.run.dir={run}", cwd=FORK, log=log)
            call(py, "src/training_plots.py", run, "--log", run / "train.log", "--device", "cuda", cwd=FORK)
        (run / "dataset.sha256").write_text(fingerprint + "\n")
        (run / "recipe.json").write_text(json.dumps(protocol, indent=2) + "\n")


def students(data, exp, v1, device, runs_dir=None):
    runs_dir = runs_dir or ROOT / "runs"
    command = [
        sys.executable,
        "-m",
        "muwave.train",
        "--exp",
        exp,
        "--runs-dir",
        runs_dir,
        "--data",
        data,
        "--device",
        device,
    ]
    if v1:
        # The exploratory sweep stopped mid-way through seed 1. Replay its 61 completed fits.
        call(*command, "--seeds", 0)
        call(*command, "--seeds", 1, "--models", "eegnet-4k", "eegnet-17k")
        call(*command, "--seeds", 1, "--models", "eegnet-68k", "--pos", "none")
        call(*command, "--seeds", 1, "--models", "eegnet-68k", "--pos", "mlp", "--alpha", 0)
    else:
        call(*command, "--models", "eegnet-4k", "eegnet-17k", "--pos", "none", "mlp", "--alpha", 0, 0.5)
        call(*command, "--models", "reve-4k", "reve-17k", "reve-68k", "--pos", "mlp", "reve", "--alpha", 1)
        call(sys.executable, "scripts/plot_main_figure.py", runs_dir / exp)


def package_dataset(db, out, mode, labels):
    # Stage all splits before installing any of them. Preserve an existing dataset on failure.
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "dataset"
        call(sys.executable, "scripts/build_dataset.py", "--lmdb", db, mode, labels, "--out", stage)
        if out.exists():
            if dataset_fingerprint(out) != dataset_fingerprint(stage):
                raise ValueError(f"{out}: a different dataset already exists; preserve it before rebuilding")
            # Original 0–4 s bundles predate these sidecars. Keep the equivalent NPZs and any user notes.
            for name in ("teacher_references.json", "window.json"):
                if not (out / name).exists():
                    (stage / name).replace(out / name)
        else:
            stage.rename(out)


def recipe(args):
    cropped = args.window == "1s4s"
    suffix = "_1s4s" if cropped else ""
    db = ROOT / "data/source" / f"processed{suffix}"
    data = args.data or ROOT / "data" / f"physionet_mi{suffix}"
    crossfit = args.out or ROOT / "runs" / f"teachers_{args.window}"
    if args.stage in {"students-v1", "students-v2"}:
        expected = {"start_sample": 200 if cropped else 0, "stop_sample": 800, "sfreq": 200}
        if trial_window(data) != expected:
            raise ValueError(f"{data}: expected the {args.window} dataset window")
        out = args.out or ROOT / "runs" / (args.stage.replace("-", "_") + suffix)
        students(data, out.name, args.stage == "students-v1", args.device, runs_dir=out.parent)
        return
    if args.stage == "prepare" and not args.teachers and not crossfit.exists():
        raise ValueError("Run the crossfit stage to generate the dataset, or pass --teachers PATH for existing labels")
    prepare_lmdb(db, 200 if cropped else 0)
    if args.stage == "full":
        out = args.out or ROOT / "data/teachers" / f"physio_mixup_last_ft10{suffix}"
        train_teachers(db, out, False, 3 if cropped else 4)
        if all((out.parent / f"physio_mixup_last_ft10{s}/seed2/plots/summary.json").is_file() for s in ("", "_1s4s")):
            call(sys.executable, "scripts/full_window_report.py", out.parent, "--out", ROOT / "runs/full_reve_windows")
        return
    if args.stage == "crossfit":
        train_teachers(db, crossfit, True, 3 if cropped else 4)
    mode = "--teachers" if args.teachers else "--cross-fitting-runs"
    package_dataset(db, data, mode, args.teachers or crossfit)
    if args.stage == "crossfit" and cropped and not args.out and not args.data:
        bundle = ROOT / "runs/physionet_1s4s_teachers.tar"
        with tarfile.open(bundle.with_suffix(".part"), "w") as archive:
            for path in [*(crossfit / f"seed{s}" for s in SEEDS), data]:
                archive.add(path, arcname=path.relative_to(ROOT))
        bundle.with_suffix(".part").replace(bundle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    windows = parser.add_subparsers(dest="window", required=True)
    for window in ("0s4s", "1s4s"):
        stages = windows.add_parser(window).add_subparsers(dest="stage", required=True)
        for recipe_window, stage, description in PHYSIONET_RECIPES.values():
            if recipe_window == window:
                options = stages.add_parser(stage, description=description, help=description, allow_abbrev=False)
                add_physionet_options(options, stage)
    args = parser.parse_args()
    if args.out:
        args.out = args.out.resolve()
    if args.data:
        args.data = args.data.resolve()
    if args.teachers:
        args.teachers = args.teachers.resolve()
    for key, path in {
        "MPLCONFIGDIR": ".cache/matplotlib",
        "HF_MODULES_CACHE": ".cache/huggingface/modules",
        "UV_CACHE_DIR": ".cache/uv",
        "UV_PYTHON_INSTALL_DIR": ".cache/uv-python",
    }.items():
        os.environ.setdefault(key, str(ROOT / path))
    (ROOT / "runs").mkdir(exist_ok=True)
    with FileLock(ROOT / "runs" / f".physionet_{args.window}.lock", timeout=0):
        recipe(args)


if __name__ == "__main__":
    main()

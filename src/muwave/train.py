"""Train students on PhysioNet-MI with true labels, teacher soft labels, or a mix (knowledge distillation).

    uv run python -m muwave.train --exp students_v1 --alpha 0 0.5 1 --seeds 0 1 2

trains every combination of model x position mode x alpha x seed, one after another on one device. The loss is
the cross-entropy against the target `alpha * teacher_probs + (1 - alpha) * one_hot(label)`:
alpha = 0 is plain supervised training (the baseline), alpha = 1 uses only the teacher.

The checkpoint is the epoch with the best val balanced accuracy; test is reported at that epoch and never used
for anything else. One directory per run:

    runs/<exp>/<model>_pos-<pos>_<target>/seed<seed>/
        config.json        everything needed to reproduce the run
        train.log          one line per epoch
        history.csv        per-epoch metrics on a train subset, val and test
        metrics.json       final metrics of the checkpoint (see `final_metrics`)
        model_best.pt      state_dict of the checkpoint
        predictions.npz    val/test logits of the checkpoint
        plots/             learning_curves.png, calibration.png

A finished run (one that has metrics.json) is skipped, so an interrupted sweep continues with the same command.
When the sweep ends, `muwave.summarize` aggregates the seeds into runs/<exp>/summary.{md,csv,png}.
"""

import argparse
import hashlib
import itertools
import json
import math
import random
import subprocess
import sys
import time
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

import numpy as np
import torch
import torch.nn.functional as F
from filelock import FileLock

from muwave import plots, summarize
from muwave.data import Split, dataset_fingerprint, load_data, load_montage
from muwave.metrics import classification_metrics, fit_temperature, softmax, teacher_agreement
from muwave.models.students import STUDENTS, build_student, count_params, pos_modes


GRAD_CLIP = 1.0  # max gradient norm
EVAL_BATCH = 256  # eegnet-68k needs about 2.3 GB per activation at this size
TRAIN_EVAL_TRIALS = 2000  # train trials evaluated every epoch (in eval mode) to show the train/val gap
EPOCH_METRICS = ("acc", "balanced_acc", "nll", "mean_max_prob")
RECIPE_FIELDS = ("model", "pos", "alpha", "seed", *summarize.EXPERIMENT_FIELDS)


def training_code_fingerprint() -> str:
    root = Path(__file__).parent
    digest = hashlib.sha256()
    for name in ("train.py", "data.py", "models/students.py", "metrics.py", "montage.json"):
        digest.update((root / name).read_bytes())
    return digest.hexdigest()


def validate_resume(run_dir: Path, config: dict):
    previous = json.loads((run_dir / "config.json").read_text())
    changed = [key for key in RECIPE_FIELDS if previous.get(key) != config[key]]
    if changed:
        raise ValueError(f"{run_dir}: cannot reuse this checkpoint ({', '.join(changed)}). "
                         "Use a fresh --exp or explicitly --overwrite.")


def install_run(stage: Path, run_dir: Path):
    """Keep the former seed directory, including user artifacts, when installing a replacement."""
    previous = None
    if run_dir.exists():
        archive = Path(mkdtemp(dir=run_dir.parent, prefix=f".previous-{run_dir.name}-"))
        previous = archive / run_dir.name
        run_dir.rename(previous)
    try:
        stage.rename(run_dir)
    except OSError:
        if previous is not None:
            previous.rename(run_dir)
            previous.parent.rmdir()
        raise
    if previous is not None:
        print(f"Preserved previous run at {previous}")

# EEGNet's 0.5 s temporal kernel has an even length (100 samples), which PyTorch pads asymmetrically
warnings.filterwarnings("ignore", message="Using padding='same' with even kernel lengths")


def target_name(alpha: float) -> str:
    return "hard" if alpha == 0 else f"kd{alpha:g}"


class Log:
    """Writes every message to the run's train.log and, unless `echo=False`, to stdout."""

    def __init__(self, path: Path):
        self.file = open(path, "w", buffering=1)  # noqa: SIM115

    def __call__(self, message: str, echo: bool = True):
        self.file.write(message + "\n")
        if echo:
            print(message, flush=True)


def git_commit() -> str | None:
    def git(*command):
        return subprocess.run(["git", *command], cwd=Path(__file__).parent, capture_output=True, text=True, check=True)

    try:
        return git("rev-parse", "HEAD").stdout.strip() + ("-dirty" if git("status", "--porcelain").stdout else "")
    except (OSError, subprocess.CalledProcessError):
        return None


@torch.no_grad()
def predict(model: torch.nn.Module, x: torch.Tensor, montage: torch.Tensor) -> np.ndarray:
    """Logits [N, n_classes] of `x` in eval mode."""
    model.eval()
    return torch.cat([model(batch, montage) for batch in x.split(EVAL_BATCH)]).float().cpu().numpy()


def train_epoch(model, optimizer, scheduler, x, target, montage, generator, args) -> float:
    """One pass over the train split in shuffled batches (the incomplete last batch is dropped)."""
    model.train()
    order = torch.randperm(len(x), generator=generator)
    losses = []
    for batch in order[: len(x) - len(x) % args.batch_size].view(-1, args.batch_size).to(x.device):
        inputs, targets = x[batch], target[batch]
        if args.mixup:  # convex combination of two trials and of their targets
            lam = torch.rand((), generator=generator).item()
            other = torch.randperm(len(batch), generator=generator).to(x.device)
            inputs = lam * inputs + (1 - lam) * inputs[other]
            targets = lam * targets + (1 - lam) * targets[other]

        loss = -(targets * F.log_softmax(model(inputs, montage), dim=-1)).sum(-1).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()
        scheduler.step()
        losses.append(loss.item())
    return float(np.mean(losses))


def final_metrics(logits: dict[str, np.ndarray], data: dict[str, Split]) -> dict:
    """Metrics of the checkpoint on the full splits, calibration (T fitted on val) and agreement with the teacher."""
    labels = {name: split.y.cpu().numpy() for name, split in data.items()}
    out = {name: classification_metrics(softmax(logits[name]), labels[name]) for name in data}
    temperature = fit_temperature(logits["val"], labels["val"])
    out["temperature"] = temperature
    out["test_calibrated"] = classification_metrics(softmax(logits["test"], temperature), labels["test"])
    if data["train"].teacher is not None:
        out["teacher_agreement"] = {
            name: teacher_agreement(softmax(logits[name]), split.teacher.cpu().numpy()) for name, split in data.items()
        }
    return out


def train_run(run_dir: Path, config: dict, data: dict[str, Split], montage: torch.Tensor, args) -> dict:
    """Trains one student and writes everything about the run into `run_dir`. Returns the final metrics."""
    run_dir.mkdir(parents=True, exist_ok=True)
    log = Log(run_dir / "train.log")
    seed, alpha = config["seed"], config["alpha"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)  # batch order and mixup

    config["n_times"] = data["train"].x.shape[-1]
    model = build_student(config["model"], config["pos"], n_times=config["n_times"]).to(args.device)
    config["n_params"] = count_params(model)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))
    log(f"{config['run']}: {config['n_params']:,} parameters, target {config['target']} (alpha {alpha:g}) -> {run_dir}")

    train = data["train"]
    target = F.one_hot(train.y, int(train.y.max()) + 1).float()
    if alpha > 0:
        target = alpha * train.teacher + (1 - alpha) * target
    # per-epoch evaluation sets: a fixed train subset, val and test
    subset = torch.randperm(len(train), generator=torch.Generator().manual_seed(0))[:TRAIN_EVAL_TRIALS].to(args.device)
    eval_sets = {"train": (train.x[subset], train.y[subset]), **{s: (data[s].x, data[s].y) for s in ("val", "test")}}
    eval_sets = {name: (x, y.cpu().numpy()) for name, (x, y) in eval_sets.items()}

    # AdamW with weight decay on matrices only; linear warmup, then cosine decay to zero
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr,
    )
    steps_per_epoch = len(train) // args.batch_size
    warmup, total = args.warmup_epochs * steps_per_epoch, args.epochs * steps_per_epoch

    def lr_scale(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)

    history, best = [], {"score": -1.0, "epoch": None, "state": None}
    start = time.time()
    for epoch in range(args.epochs):
        record = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"]}
        record["train_loss"] = train_epoch(model, optimizer, scheduler, train.x, target, montage, generator, args)
        if not math.isfinite(record["train_loss"]):
            raise RuntimeError(f"{config['run']}: the loss became {record['train_loss']} at epoch {epoch}")
        for name, (x, y) in eval_sets.items():
            metrics = classification_metrics(softmax(predict(model, x, montage)), y)
            record.update({f"{name}_{key}": metrics[key] for key in EPOCH_METRICS})
        history.append(record)

        is_best = record["val_balanced_acc"] > best["score"]
        if is_best:
            state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best = {"score": record["val_balanced_acc"], "epoch": epoch, "state": state}
        log(
            f"epoch {epoch:3d} | loss {record['train_loss']:.4f} | bal_acc train {record['train_balanced_acc']:.3f} "
            f"val {record['val_balanced_acc']:.3f} test {record['test_balanced_acc']:.3f} | "
            f"val NLL {record['val_nll']:.3f} | lr {record['lr']:.2e}" + (" *" if is_best else ""),
            echo=epoch % args.print_every == 0 or epoch == args.epochs - 1,
        )

    # the checkpoint: best val balanced accuracy
    model.load_state_dict(best["state"])
    torch.save(best["state"], run_dir / "model_best.pt")
    logits = {name: predict(model, split.x, montage) for name, split in data.items()}
    predictions = {}
    for split in ("val", "test"):
        predictions[f"{split}_logits"] = logits[split]
        predictions[f"{split}_keys"] = np.array(data[split].keys)
        predictions[f"{split}_labels"] = data[split].y.cpu().numpy()
    np.savez_compressed(run_dir / "predictions.npz", **predictions)
    plots.save_history_csv(history, run_dir / "history.csv")

    metrics = {
        **{key: config[key] for key in ("run", "model", "pos", "alpha", "target", "seed", "n_params")},
        "best_epoch": best["epoch"],
        "epochs": args.epochs,
        "time_min": round((time.time() - start) / 60, 2),
        "last_epoch": {key: history[-1][key] for key in ("val_balanced_acc", "test_balanced_acc")},
        **final_metrics(logits, data),
    }
    metrics_tmp = run_dir / "metrics.json.tmp"
    metrics_tmp.write_text(json.dumps(metrics, indent=2))
    metrics_tmp.replace(run_dir / "metrics.json")
    log(
        f"done in {metrics['time_min']} min | checkpoint epoch {best['epoch']} | balanced acc: "
        f"train {metrics['train']['balanced_acc']:.4f}, val {metrics['val']['balanced_acc']:.4f}, "
        f"test {metrics['test']['balanced_acc']:.4f} | "
        f"test NLL {metrics['test']['nll']:.3f}, T {metrics['temperature']:.2f}",
    )

    if not args.no_plots:
        try:  # plots are diagnostics: they must never kill a sweep
            (run_dir / "plots").mkdir(exist_ok=True)
            title = f"{config['run']} · seed {seed}"
            plots.plot_learning_curves(
                history, run_dir / "plots" / "learning_curves.png", f"{title}: learning curves", best["epoch"]
            )
            labels = {name: split.y.cpu().numpy() for name, split in data.items()}
            plots.plot_calibration(
                {
                    name: {
                        "probs": softmax(logits[name]),
                        "probs_t": softmax(logits[name], metrics["temperature"]),
                        "labels": labels[name],
                    }
                    for name in data
                },
                run_dir / "plots" / "calibration.png",
                f"{title}: calibration (T fitted on val)",
                metrics["temperature"],
            )
        except Exception as error:  # noqa: BLE001
            log(f"WARNING: plots failed: {error!r}")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n")[0], formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    sweep = parser.add_argument_group("sweep: every combination of these is one run")
    sweep.add_argument("--models", nargs="+", default=list(STUDENTS), choices=list(STUDENTS), metavar="MODEL")
    sweep.add_argument("--pos", nargs="+", default=["none", "mlp", "reve"], help="modes a model lacks are skipped")
    sweep.add_argument("--alpha", nargs="+", type=float, default=[0.0, 0.5, 1.0], help="weight of the teacher labels")
    sweep.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])

    recipe = parser.add_argument_group("training recipe, the same for every student")
    recipe.add_argument("--epochs", type=int, default=100)
    recipe.add_argument("--batch-size", type=int, default=64)
    recipe.add_argument("--lr", type=float, default=1e-3)
    recipe.add_argument("--weight-decay", type=float, default=0.01)
    recipe.add_argument("--warmup-epochs", type=int, default=5)
    recipe.add_argument("--mixup", action="store_true", help="mix pairs of trials and their targets")

    io = parser.add_argument_group("data and output")
    io.add_argument("--exp", default="students", help="experiment name: runs go to <runs-dir>/<exp>/")
    io.add_argument("--data", type=Path, default=Path("data/physionet_mi"), help="dataset folder")
    io.add_argument("--runs-dir", type=Path, default=Path("runs"))
    io.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    io.add_argument("--overwrite", action="store_true", help="retrain runs that are already finished")
    io.add_argument("--no-plots", action="store_true")
    io.add_argument("--print-every", type=int, default=10, help="epochs between stdout lines (train.log has all)")
    io.add_argument("--smoke", action="store_true", help="2 epochs on 256 trials, one seed: checks the pipeline")
    args = parser.parse_args()

    if not all(0 <= alpha <= 1 for alpha in args.alpha):
        parser.error("--alpha must be in [0, 1]")
    if args.smoke:
        args.epochs, args.warmup_epochs, args.print_every, args.seeds = 2, 1, 1, args.seeds[:1]
    return args


def main():
    args = parse_args()
    torch.backends.cudnn.benchmark = True
    exp_dir = args.runs_dir / args.exp
    grid = [
        (model, pos, alpha, seed)  # seeds outermost: the whole table exists after the first seed
        for seed, model, pos, alpha in itertools.product(args.seeds, args.models, args.pos, args.alpha)
        if pos in pos_modes(model)
    ]
    print(f"Experiment {exp_dir}: {len(grid)} runs on {args.device}")
    if args.device == "mps" and any(model.startswith("eegnet") for model, *_ in grid):
        sys.exit("EEGNet training uses batches affected by the documented MPS issue. Select --device cpu or cuda.")

    data, summary = load_data(args.data, limit=256 if args.smoke else None)
    if data["train"].teacher is None and any(args.alpha):
        sys.exit("This dataset has only ground-truth labels. Set --alpha 0 for supervised training.")
    if not grid:
        sys.exit("No supported model/position combinations in this sweep")
    print("\n".join(summary))
    data = {name: split.to(args.device) for name, split in data.items()}
    montage = load_montage().to(args.device)
    if len(montage) != data["train"].x.shape[1]:
        sys.exit(f"the montage has {len(montage)} electrodes, the data {data['train'].x.shape[1]} channels")

    shared = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    shared = {key: shared[key] for key in shared if key not in ("models", "pos", "alpha", "seeds", "overwrite")}
    shared.update(command=" ".join(sys.argv), git_commit=git_commit(), torch=torch.__version__)
    shared.update(dataset_sha256=dataset_fingerprint(args.data), training_code_sha256=training_code_fingerprint())
    for i, (model, pos, alpha, seed) in enumerate(grid, 1):
        run = f"{model}_pos-{pos}_{target_name(alpha)}"
        run_dir = exp_dir / run / f"seed{seed}"
        config = dict(shared, run=run, model=model, pos=pos, alpha=alpha, target=target_name(alpha), seed=seed)
        run_dir.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(run_dir.parent / f".seed{seed}.lock", timeout=0):
            if (run_dir / "metrics.json").exists() and not args.overwrite:
                validate_resume(run_dir, config)
                print(f"[{i}/{len(grid)}] {run} seed {seed}: already finished, skipping")
                continue
            with FileLock(exp_dir / ".summary.lock"):
                summarize.validate_experiment(exp_dir, config, replacing=run_dir)
            print(f"\n[{i}/{len(grid)}] ", end="")
            with TemporaryDirectory(dir=run_dir.parent, prefix=f".seed{seed}-") as tmp:
                stage = Path(tmp) / "new"
                train_run(stage, config, data, montage, args)
                # Another seed may have finished during training.
                with FileLock(exp_dir / ".summary.lock"):
                    summarize.validate_experiment(exp_dir, config, replacing=run_dir)
                    install_run(stage, run_dir)

    print()
    with FileLock(exp_dir / ".summary.lock"):
        summarize.validate_experiment(exp_dir, shared)
        refs = args.data / "teacher_references.json"
        # A previous sweep in this directory may have used a different cohort.
        current_refs = json.loads(refs.read_text()) if refs.is_file() else {}
        (exp_dir / refs.name).write_text(json.dumps(current_refs, indent=2) + "\n")
        summarize.main([str(exp_dir)])


if __name__ == "__main__":
    main()

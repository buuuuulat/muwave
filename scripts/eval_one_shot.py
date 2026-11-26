"""Evaluate four-trial, head-only adaptation on PhysioNet-MI with CPU or MPS feature extraction."""

import argparse
import copy
import csv
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


# The Mac's REVE environment supplies the fork's dependencies. Use MuWave from this checkout.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from muwave.data import SCALE, electrode_names, load_montage, trial_window
from muwave.models.students import EEGNet, load_student, max_norm_


SUPPORT_RUNS = {"04", "06"}
QUERY_RUNS = {"08", "10", "12", "14"}
TRIAL_KEY = re.compile(r"(S\d{3})R(\d{2})-\d+")


@dataclass
class EpisodeSet:
    subject: str
    support: np.ndarray  # [draws, 4], in class order
    query: np.ndarray    # fixed for every draw and model


def make_episodes(keys, labels, draws, seed):
    if len(set(keys)) != len(keys) or labels.shape != (len(keys),) or not np.isin(labels, range(4)).all():
        raise ValueError("Expected unique trial keys with one four-class label per trial")
    groups = {}
    for i, key in enumerate(keys):
        match = TRIAL_KEY.fullmatch(key)
        if not match or match[2] not in SUPPORT_RUNS | QUERY_RUNS:
            raise ValueError(f"Unexpected imagery trial key: {key}")
        groups.setdefault(match[1], []).append((match[2], i))

    episodes = []
    for subject, trials in sorted(groups.items()):
        early = np.array([i for run, i in trials if run in SUPPORT_RUNS], dtype=int)
        query = np.array([i for run, i in trials if run in QUERY_RUNS], dtype=int)
        if set(labels[early]) != set(range(4)) or set(labels[query]) != set(range(4)):
            raise ValueError(f"{subject}: early and later runs must each cover all four classes")
        rng = np.random.default_rng([seed, int(subject[1:])])
        support = np.column_stack([rng.choice(early[labels[early] == c], draws) for c in range(4)])
        episodes.append(EpisodeSet(subject, support, query))
    if not episodes:
        raise ValueError("No participants in split")
    return episodes


def load_model(run, n_times):
    """Return the frozen model, its final affine layer and the family-specific input convention."""
    if (run / "config.json").is_file():
        cfg = json.loads((run / "config.json").read_text())
        if cfg.get("n_times", 800) != n_times:
            raise ValueError(f"{run}: student input length differs from the dataset")
        model = load_student(run)
        head = model.head if isinstance(model.head, nn.Linear) else model.head[-1]
        return model.eval().requires_grad_(False), head, False

    if not (run / ".hydra" / "config.yaml").is_file():
        raise ValueError(f"{run}: expected a student config.json or a REVE .hydra/config.yaml")
    sys.path.insert(0, str(ROOT / "reve_eeg" / "src"))
    from models.classifier import ReveClassifier
    from models.encoder import get_reve_model
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(run / ".hydra" / "config.yaml")
    loader = cfg.task.data_loader.dataset
    if (list(loader.electrodes) != electrode_names() or loader.scale_factor != SCALE
            or cfg.task.duration * 200 != n_times or cfg.task.classifier.pooling != "last"):
        raise ValueError(f"{run}: expected a matching PhysioNet montage, scale, duration and last pooling")
    model = ReveClassifier(get_reve_model(cfg), cfg.task.classifier.n_classes,
                           cfg.task.classifier.dropout, cfg.task.classifier.pooling)
    model.load_state_dict(torch.load(run / "model_best.pth", map_location="cpu", weights_only=True), strict=True)
    return model.eval().requires_grad_(False), model.linear_head[-1], True


@torch.no_grad()
def extract_features(model, head, is_reve, signals, batch_size, device="cpu"):
    """Cache only the inputs to the final linear layer; all upstream operations stay in eval mode."""
    features = []
    model.to(device)
    montage = load_montage().to(device)

    def capture(_module, inputs):
        features.append(inputs[0].detach().cpu())

    with head.register_forward_pre_hook(capture):
        for batch in signals.split(batch_size):
            pos = montage.expand(len(batch), -1, -1) if is_reve else montage
            model(batch.to(device), pos)
    result = torch.cat(features)
    if not torch.isfinite(result).all():
        raise ValueError("Non-finite checkpoint features")
    return result


def adapted_predictions(base, support_x, support_y, query_x, lr, steps, eegnet):
    head = copy.deepcopy(base).requires_grad_(True)
    for _ in range(steps):
        head.zero_grad(set_to_none=True)
        F.cross_entropy(head(support_x), support_y).backward()
        with torch.no_grad():
            for param in head.parameters():
                param.add_(param.grad, alpha=-lr)
            if eegnet:
                max_norm_(head.weight, 0.25)  # the same head constraint as EEGNet.forward
    with torch.no_grad():
        return head(query_x).argmax(1).numpy()


def balanced_accuracy(labels, predictions):
    return np.mean([(predictions[..., labels == c] == c).mean(axis=-1) for c in range(4)], axis=0)


def scores_for_rate(base, features, labels, episodes, lr, steps, eegnet):
    predictions, rows = {}, []
    for ep in episodes:
        query_x = features[ep.query]
        truth = labels[ep.query].numpy()
        before = base(query_x).argmax(1).numpy()
        after = np.stack([
            adapted_predictions(base, features[idx], labels[idx], query_x, lr, steps, eegnet)
            for idx in ep.support
        ])
        baseline = float(balanced_accuracy(truth, before))
        adapted = float(balanced_accuracy(truth, after).mean())
        rows.append(dict(subject=ep.subject, queries=len(truth), before=baseline, after=adapted,
                         gain_pp=100 * (adapted - baseline)))
        predictions[ep.subject + "_before"] = before
        predictions[ep.subject + "_after"] = after
        predictions[ep.subject + "_labels"] = truth
    return rows, predictions


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def evaluate(args, out):
    runs = [p.resolve() for p in args.runs]
    names = [p.parent.name + "_" + p.name for p in runs]
    if len(set(names)) != len(names):
        raise ValueError("Use distinct model/seed directories")
    ids = {}
    for split in ("train", "val", "test"):
        with np.load(args.data / f"{split}.npz") as z:
            ids[split] = {s.split("R")[0] for s in z["keys"]}
    if ids["train"] & ids["val"] or ids["train"] & ids["test"] or ids["val"] & ids["test"]:
        raise ValueError("Subject overlap between train, val and test")
    window = trial_window(args.data)
    settings = dict(data=str(args.data.resolve()), checkpoints=dict(zip(names, map(str, runs))),
                    window=window, draws=args.draws, seed=args.seed, steps=args.steps, rates=args.rates,
                    feature_device=args.device, adaptation_device="cpu", batch_size=args.batch_size,
                    threads=torch.get_num_threads(), torch_version=str(torch.__version__))
    (out / "protocol.json").write_text(json.dumps(settings, indent=2))
    chosen, summary = {}, []
    for split in ("val", "test"):
        with np.load(args.data / f"{split}.npz") as z:
            keys, labels = z["keys"], z["y"]
            signals = torch.from_numpy(z["x"]).float().div_(SCALE)
        if signals.shape != (len(keys), len(electrode_names()), window["stop_sample"] - window["start_sample"]):
            raise ValueError(f"{split}: unexpected EEG shape {signals.shape}")
        episodes = make_episodes(keys, labels, args.draws, args.seed)
        targets = torch.from_numpy(labels).long()
        manifest = {ep.subject: dict(support=keys[ep.support].tolist(), query=keys[ep.query].tolist())
                    for ep in episodes}
        (out / f"episodes_{split}.json").write_text(json.dumps(manifest, indent=2))
        for run, name in zip(runs, names):
            print(f"{split} / {name}: extracting features for {len(keys)} trials on {args.device}", flush=True)
            model, head, is_reve = load_model(run, signals.shape[-1])
            features = extract_features(model, head, is_reve, signals, args.batch_size, args.device)
            head.cpu()
            rates = sorted(args.rates) if split == "val" else [chosen[name]]
            best = -math.inf
            folder = out / name / split
            folder.mkdir(parents=True)
            grid = []
            for lr in rates:
                rows, predictions = scores_for_rate(head, features, targets, episodes, lr, args.steps,
                                                     isinstance(model, EEGNet))
                score = float(np.mean([r["after"] for r in rows]))
                grid.append(dict(lr=lr, after=score))
                if score > best:  # lower learning rate wins ties
                    best, best_lr, best_rows, best_predictions = score, lr, rows, predictions
            if split == "val":
                chosen[name] = best_lr
                write_csv(folder / "validation_grid.csv", grid)
            write_csv(folder / "subjects.csv", best_rows)
            np.savez_compressed(folder / "predictions.npz", **best_predictions)
            before = float(np.mean([r["before"] for r in best_rows]))
            gain = 100 * (best - before)
            summary.append(dict(model=name, split=split, subjects=len(episodes), lr=best_lr,
                                before=before, after=best, gain_pp=gain))
            print(f"  {before:.2%} -> {best:.2%} ({gain:+.2f} pp), lr={best_lr:g}", flush=True)
            del model, head, features
        del signals
    write_csv(out / "summary.csv", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, required=True, help="Finished single-model seed directories")
    parser.add_argument("--data", type=Path, default=ROOT / "data/physionet_mi")
    parser.add_argument("--out", type=Path, required=True, help="New result directory")
    parser.add_argument("--draws", type=int, default=20, help="Four-trial support sets per participant")
    parser.add_argument("--seed", type=int, default=0, help="Sampling seed shared across checkpoints")
    parser.add_argument("--steps", type=int, default=1, help="Full-support SGD steps on the final layer")
    parser.add_argument("--rates", type=float, nargs="+", default=[0.0001, 0.001, 0.01],
                        help="Learning rates compared on validation for each checkpoint")
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu", help="Device for the frozen model")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size during feature extraction")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable in this process; run with Metal access or use --device cpu")
    if min(args.draws, args.steps, args.batch_size, args.threads) < 1 or args.seed < 0:
        parser.error("draws, steps, batch-size and threads must be positive and seed non-negative")
    if any(not math.isfinite(lr) or lr <= 0 for lr in args.rates):
        parser.error("rates must be finite and positive")
    if args.out.exists():
        parser.error(f"result directory already exists: {args.out}")
    torch.set_num_threads(args.threads)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent, prefix="." + args.out.name + "-") as tmp:
        evaluate(args, Path(tmp))
        Path(tmp).rename(args.out)
    print(f"Results: {args.out / 'summary.csv'}")


if __name__ == "__main__":
    main()

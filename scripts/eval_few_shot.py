"""Compare one SGD step on the final layer or every weight on paired PhysioNet episodes."""

import argparse
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import eval_one_shot as one
import numpy as np
import torch
from torch.nn import functional as F

from muwave.data import dataset_fingerprint


def nested_episodes(keys, labels, shots, draws, reference_draws, seed):
    """Keep the first draws from the original 1-shot protocol; append distinct trials per class."""
    episodes = one.make_episodes(keys, labels, reference_draws, seed)
    for ep in episodes:
        early = np.array([i for i, k in enumerate(keys) if k[:4] == ep.subject and k[5:7] in one.SUPPORT_RUNS])
        support = []
        for draw, first in enumerate(ep.support[:draws]):
            rng = np.random.default_rng([seed, int(ep.subject[1:]), draw, 1])
            classes = []
            for c, index in enumerate(first):
                others = early[(labels[early] == c) & (early != index)]
                if len(others) < shots - 1:
                    raise ValueError(f"{ep.subject}: insufficient early class {c} trials for {shots}-shot")
                classes.append(np.r_[index, rng.permutation(others)[:shots - 1]])
            support.append(np.stack(classes, axis=1).reshape(-1))
        ep.support = np.stack(support)
    return episodes


def full_predictions(model, init, support, labels, query, rates, montage, is_reve, batch_size):
    """Compute the support gradient once at checkpoint weights and apply each rate from that exact state."""
    def forward(batch):
        pos = montage.expand(len(batch), -1, -1) if is_reve else montage
        return model(batch, pos)

    params = list(model.parameters())
    with torch.no_grad():
        for p, w in zip(params, init):
            p.copy_(w)
    model.zero_grad(set_to_none=True)
    F.cross_entropy(forward(support), labels).backward()
    with torch.no_grad():
        predictions = []
        for lr in rates:
            for p, w in zip(params, init):
                p.copy_(w)
                if p.grad is not None:
                    p.add_(p.grad, alpha=-lr)
            logits = torch.cat([forward(batch) for batch in query.split(batch_size)])
            if not torch.isfinite(logits).all():
                raise ValueError(f"Nonfinite adapted logits at lr {lr}")
            predictions.append(logits.argmax(1).cpu().numpy())
        return np.stack(predictions)


def save_npz(path, arrays):
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as f:
        tmp = Path(f.name)
    try:
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def results(path, scope):
    with np.load(path) as z:
        truth = z["labels"]
        before = float(one.balanced_accuracy(truth, z["before"]))
        gains = {}
        for lr, draws in zip(z[scope + "_rates"], z[scope]):
            after = float(one.balanced_accuracy(truth, draws).mean())
            gains[float(lr)] = (before, after)
    return gains


def score_split(args, root, name, run, split, x, labels, episodes, rates):
    folder = root / name / split
    folder.mkdir(parents=True, exist_ok=True)
    missing = [ep for ep in episodes if not (folder / f"{ep.subject}.npz").exists()]
    if missing:
        model, head, is_reve = one.load_model(run, x.shape[-1])
        features = one.extract_features(model, head, is_reve, x, args.batch_size, args.device)
        # Independent CPU copy so head-only fits never modify the full model.
        fixed_head = copy.deepcopy(head).cpu()
        model.requires_grad_(True)
        init = [p.detach().clone() for p in model.parameters()]
        montage = one.load_montage().to(args.device)
        targets = torch.from_numpy(labels).long()
        for ep in missing:
            q = ep.query
            arrays = {
                "labels": labels[q], "before": fixed_head(features[q]).argmax(1).numpy(),
                "head_rates": rates["head"], "full_rates": rates["full"],
            }
            arrays["head"] = np.stack([
                [one.adapted_predictions(fixed_head, features[idx], targets[idx], features[q], lr, 1,
                                         isinstance(model, one.EEGNet)) for idx in ep.support]
                for lr in rates["head"]
            ])
            query = x[q].to(args.device)
            draws = [full_predictions(model, init, x[idx].to(args.device), targets[idx].to(args.device),
                                      query, rates["full"], montage, is_reve, args.batch_size) for idx in ep.support]
            arrays["full"] = np.stack(draws, axis=1)
            save_npz(folder / f"{ep.subject}.npz", arrays)
            print(f"{split} {name}: saved {ep.subject}", flush=True)
    rows = []
    for ep in episodes:
        for scope in ("head", "full"):
            for lr, (before, after) in results(folder / f"{ep.subject}.npz", scope).items():
                rows.append({"split": split, "model": name, "scope": scope, "lr": lr, "subject": ep.subject,
                             "before": before, "after": after, "gain_pp": 100 * (after - before)})
    return rows


def summarize(rows):
    groups = {}
    for r in rows:
        key = tuple(r[k] for k in ("split", "model", "scope", "lr"))
        groups.setdefault(key, []).append(r)
    summary = []
    for (split, model, scope, lr), group in groups.items():
        gains = np.array([r["gain_pp"] for r in group])
        indices = np.random.default_rng(0).integers(len(group), size=(10000, len(group)))
        lo, hi = np.percentile(gains[indices].mean(axis=1), [2.5, 97.5])
        summary.append({
            "split": split, "model": model, "scope": scope, "lr": lr,
            "before": np.mean([r["before"] for r in group]), "after": np.mean([r["after"] for r in group]),
            "gain_pp": gains.mean(), "ci_low": lo, "ci_high": hi, "subjects": len(group),
        })
    return summary


def checkpoint_fingerprint(run):
    files = ("config.json", "model_best.pt") if (run / "config.json").is_file() else (
        ".hydra/config.yaml", "model_best.pth",
    )
    digest = hashlib.sha256()
    for name in files:
        with (run / name).open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    return digest.hexdigest()


def evaluate(args):
    root = args.out
    root.mkdir(parents=True, exist_ok=True)
    runs = {p.parent.name + "_" + p.name: p.resolve() for p in args.runs}
    if len(runs) != len(args.runs):
        raise ValueError("Checkpoint names must be distinct")
    settings = {
        "shots": args.shots, "draws": args.draws, "reference_draws": args.reference_draws, "seed": args.seed,
        "rates": args.rates, "steps": 1, "device": args.device, "batch_size": args.batch_size, "threads": args.threads,
        "checkpoints": {k: str(v) for k, v in runs.items()}, "data": str(args.data.resolve()),
        "torch_version": str(torch.__version__), "dataset_sha256": dataset_fingerprint(args.data),
        "checkpoint_sha256": {k: checkpoint_fingerprint(v) for k, v in runs.items()},
    }
    config = root / "protocol.json"
    if config.exists() and json.loads(config.read_text()) != settings:
        raise ValueError(f"{root}: different protocol or unverified inputs. Use --out NEW_DIRECTORY.")
    if not config.exists():
        if any(root.glob("*/*/*.npz")):
            raise ValueError(f"{root}: existing participant results have no protocol. Use --out NEW_DIRECTORY.")
        stage = config.with_suffix(".tmp")
        stage.write_text(json.dumps(settings, indent=2))
        stage.replace(config)
    seen = set()
    with np.load(args.data / "train.npz") as z:
        seen.update(k[:4] for k in z["keys"])
    chosen = {}
    all_rows = []
    for split in ("val", "test"):
        with np.load(args.data / f"{split}.npz") as z:
            keys, labels = z["keys"], z["y"]
            x = torch.from_numpy(z["x"]).float().div_(one.SCALE)
        episodes = nested_episodes(keys, labels, args.shots, args.draws, args.reference_draws, args.seed)
        ids = {e.subject for e in episodes}
        if seen & ids:
            raise ValueError("Overlap between participants in train/validation/test")
        seen.update(ids)
        manifest = {e.subject: {"support": keys[e.support].tolist(), "query": keys[e.query].tolist()} for e in episodes}
        manifest_path = root / f"episodes_{split}.json"
        if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
            raise ValueError(f"{manifest_path}: cached trial assignments differ from this dataset")
        manifest_path.write_text(json.dumps(manifest))
        for name, run in runs.items():
            # Always display the head-only test curve as a diagnostic. Full-network test uses its validation winner.
            rates = {"head": args.rates, "full": args.rates if split == "val" else [chosen[name, "full"]]}
            rows = score_split(args, root, name, run, split, x, labels, episodes, rates)
            all_rows.extend(rows)
            if split == "val":
                grid = summarize(rows)
                for scope in ("head", "full"):
                    candidates = [r for r in grid if r["scope"] == scope]
                    chosen[name, scope] = max(candidates, key=lambda r: (r["after"], -r["lr"]))["lr"]
                print("Validation rates:", name, chosen[name, "head"], chosen[name, "full"], flush=True)
        del x
    summary = summarize(all_rows)
    for r in summary:
        r["selected"] = r["lr"] == chosen[r["model"], r["scope"]]
    one.write_csv(root / "subjects.csv", all_rows)
    one.write_csv(root / "summary.csv", summary)
    for r in summary:
        if r["split"] == "test" and r["selected"]:
            print(r["model"], r["scope"], f'{r["gain_pp"]:+.3f} pp [{r["ci_low"]:.3f}, {r["ci_high"]:.3f}]')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", nargs="+", type=Path, required=True)
    p.add_argument("--data", type=Path, default=one.ROOT / "data/physionet_mi")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--shots", type=int, required=True)
    p.add_argument("--rates", nargs="+", type=float, default=[.0001, .001, .01, .03, .1])
    p.add_argument("--draws", type=int, default=5)
    p.add_argument("--reference-draws", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", choices=["mps", "cpu"], default="cpu")
    args = p.parse_args()
    if min(args.shots, args.draws, args.batch_size, args.threads) < 1 or args.reference_draws < args.draws:
        p.error("Positive counts and at least as many reference draws as evaluation draws are required")
    if args.seed < 0 or not all(np.isfinite(lr) and lr > 0 for lr in args.rates):
        p.error("Invalid seed or learning rates")
    if args.device == "mps" and not torch.backends.mps.is_available():
        p.error("MPS unavailable")
    args.rates = sorted(set(args.rates))
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        evaluate(args)


if __name__ == "__main__":
    main()

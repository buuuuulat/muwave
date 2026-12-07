"""Validation-selected participant BatchNorm calibration on fixed one-shot episodes."""

import copy
import json
from contextlib import ExitStack

import numpy as np
import torch
from evaluation import CONFIGS, DATA, RESULTS, STUDENTS, one, paired, report, table
from torch.nn import functional as F


OUT = RESULTS / "adabn"
B = RESULTS / "one_shot_kd_vs_hard"
LAMBDAS = (0.25, 0.5, 1.0)
RATES = (0.0001, 0.001, 0.01)
VARIANTS = ("adabn", "adabn+head", "adabn-unlabeled-all")


def moments(x):
    var, mean = torch.var_mean(x, dim=(0, 2, 3), correction=0)
    return mean, var


class Participant:
    """Cache the linear temporal and spatial projections shared by every support draw."""

    def __init__(self, model, x, pos):
        self.model = model
        self.layers = [model.temporal[1], model.pool1[0], model.separable[2]]
        self.source = [(bn.running_mean, bn.running_var) for bn in self.layers]
        f1 = model.spatial.groups
        ones = torch.ones(1, f1, x.shape[1], 1)
        self.weight_sum = model.spatial(ones, pos).flatten()
        means, variances, projections = [], [], []
        for batch in x.split(8):
            temporal = model.temporal[0](batch[:, None])
            var, mean = torch.var_mean(temporal, dim=(2, 3), correction=0)
            means.append(mean)
            variances.append(var)
            projections.append(model.spatial(temporal, pos))
        self.means = torch.cat(means)
        self.variances = torch.cat(variances)
        self.projections = torch.cat(projections)

    def spatial(self, idx, stats):
        # BN1 is affine within a temporal filter. Its scale commutes with the
        # depthwise spatial convolution, and its bias is multiplied by the weight sum.
        bn = self.layers[0]
        mean, var = stats
        scale = bn.weight * torch.rsqrt(var + bn.eps)
        shift = bn.bias - scale * mean
        depth = len(self.weight_sum) // len(mean)
        return (
            self.projections[idx] * scale.repeat_interleave(depth)[:, None, None]
            + (self.weight_sum * shift.repeat_interleave(depth))[:, None, None]
        )

    def normalize(self, x, layer, stats):
        bn = self.layers[layer]
        return F.batch_norm(x, *stats, bn.weight, bn.bias, training=False, eps=bn.eps)

    def separable(self, x, stats):
        model = self.model
        pooled = model.pool1[1:](self.normalize(x, 1, stats))
        return model.separable[:2](pooled)

    def target(self, idx):
        # Combine within-trial biased variances and between-trial mean differences.
        per_trial = self.means[idx]
        mean = per_trial.mean(0)
        var = (self.variances[idx] + (per_trial - mean).square()).mean(0)
        first = (mean, var)
        x = self.spatial(idx, first)
        second = moments(x)
        third = moments(self.separable(x, second))
        return [first, second, third]

    def features(self, idx, target, lam):
        stats = [(a.lerp(c, lam), b.lerp(d, lam)) for (a, b), (c, d) in zip(self.source, target)]
        x = self.separable(self.spatial(idx, stats[0]), stats[1])
        return self.model.separable[3:](self.normalize(x, 2, stats[2])).flatten(1)


def check_reference(cache, x, support, query, pos, target):
    """Compare with a literal batch-stat support pass and native mixed-BN model."""

    model = copy.deepcopy(cache.model)
    layers = [model.temporal[1], model.pool1[0], model.separable[2]]
    captured = []
    with ExitStack() as hooks:
        for bn in layers:
            bn.train()
            hooks.enter_context(bn.register_forward_pre_hook(lambda _, args: captured.append(moments(args[0]))))
        model(x[support], pos)
    model.eval()
    for bn, original, measured, cached in zip(layers, cache.source, captured, target):
        for a, b in zip(measured, cached):
            torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-5)
        bn.running_mean.copy_(original[0].lerp(measured[0], 0.5))
        bn.running_var.copy_(original[1].lerp(measured[1], 0.5))
    direct = model(x[query[:8]], pos)
    fast = model.head(cache.features(query[:8], target, 0.5))
    torch.testing.assert_close(direct, fast, atol=2e-4, rtol=1e-4)


def settings():
    return [
        (variant, lam, lr)
        for variant in VARIANTS
        for lam in LAMBDAS
        for lr in (RATES if variant == "adabn+head" else (0.0,))
    ]


def score_subject(cache, labels, support, early, query, choices):
    head = cache.model.head
    truth = labels[query].numpy()
    scores = {key: [] for key in choices}
    for idx, all_early in [*((draw, False) for draw in support), (early, True)]:
        with torch.no_grad():
            target = cache.target(idx)
        subset = [key for key in choices if (key[0] == "adabn-unlabeled-all") == all_early]
        for lam in sorted({k[1] for k in subset}):
            variants = [k for k in subset if k[1] == lam]
            with torch.no_grad():
                q = cache.features(query, target, lam)
                if any(k[0] == "adabn+head" for k in variants):
                    s = cache.features(idx, target, lam)
            for key in variants:
                if key[0] == "adabn+head":
                    pred = one.adapted_predictions(head, s, labels[idx], q, key[2], 1, True)
                else:
                    pred = head(q).argmax(1).numpy()
                scores[key].append(100 * one.balanced_accuracy(truth, pred))
    return {k: np.mean(v) for k, v in scores.items()}


def evaluate():
    import pandas as pd  # noqa: PLC0415 -- the numerical kernels also run in the core environment

    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    pos = one.load_montage()
    grid, tests, checks = [], [], []
    b = pd.read_csv(B / "per_participant.csv").set_index(["checkpoint", "participant"])
    early_counts = {}
    for split in ("val", "test"):
        with np.load(DATA / f"{split}.npz") as z:
            keys, y = z["keys"], z["y"]
            signals = torch.from_numpy(z["x"]).div_(one.SCALE)
        episodes = one.make_episodes(keys, y, 20, 0)
        counts = [int(np.char.startswith(keys, ep.subject + "R").sum()) - len(ep.query) for ep in episodes]
        early_counts[split] = f"{min(counts)}–{max(counts)}"
        manifest = json.loads((B / "evaluation" / f"episodes_{split}.json").read_text())
        for ep in episodes:
            assert manifest[ep.subject] == {"support": keys[ep.support].tolist(), "query": keys[ep.query].tolist()}
        for config, directory in CONFIGS.items():
            for seed in range(3):
                name = f"{directory}_seed{seed}"
                model, head, _ = one.load_model(STUDENTS / directory / f"seed{seed}", 800)
                one.max_norm_(head.weight, 0.25)
                choices = (
                    settings()
                    if split == "val"
                    else [(r["variant"], r["lam"], r["lr"]) for r in grid if r["checkpoint"] == name and r["selected"]]
                )
                values = {k: [] for k in choices}
                baselines = []
                pred_file = B / "evaluation" / name / split / "predictions.npz"
                with np.load(pred_file) as original:
                    for ep in episodes:
                        ids = np.flatnonzero(np.char.startswith(keys, ep.subject + "R"))
                        x, labels = signals[ids], torch.from_numpy(y[ids]).long()
                        q = np.searchsorted(ids, ep.query)
                        s = np.searchsorted(ids, ep.support)
                        early = np.array(
                            [
                                i
                                for i, key in enumerate(keys[ids])
                                if one.TRIAL_KEY.fullmatch(key)[2] in one.SUPPORT_RUNS
                            ]
                        )
                        assert not np.intersect1d(early, q).size and np.isin(s, early).all()
                        assert len(early) + len(q) == len(ids)
                        with torch.no_grad():
                            cache = Participant(model, x, pos)
                            target = cache.target(s[0])
                            before = head(cache.features(q, target, 0.0)).argmax(1).numpy()
                            np.testing.assert_array_equal(before, original[ep.subject + "_before"])
                            if ep is episodes[0] and split == "val":
                                check_reference(cache, x, s[0], q, pos, target)
                                changes = [(t[0] - v[0]).abs().mean().item() for t, v in zip(target, cache.source)]
                                assert min(changes) > 0
                                checks.append(
                                    dict(
                                        checkpoint=name,
                                        participant=ep.subject,
                                        **dict(zip(("temporal", "pool1", "separable"), changes)),
                                    )
                                )
                                print(
                                    name,
                                    ep.subject,
                                    "mean absolute running_mean change at lambda=1:",
                                    changes,
                                    flush=True,
                                )
                        baseline = 100 * one.balanced_accuracy(labels[q].numpy(), before)
                        baselines.append(baseline)
                        scores = score_subject(cache, labels, s, early, q, choices)
                        if split == "val":
                            for k, v in scores.items():
                                values[k].append(v)
                        else:
                            row = b.loc[name, ep.subject]
                            np.testing.assert_allclose(baseline, row.before_pct)
                            tests.append(
                                dict(
                                    configuration=config,
                                    seed=seed,
                                    checkpoint=name,
                                    participant=ep.subject,
                                    before_pct=baseline,
                                    head_only_pct=row.after_pct,
                                    **{k[0] + "_pct": v for k, v in scores.items()},
                                )
                            )
                if split == "val":
                    means = {key: np.mean(v) for key, v in values.items()}
                    winners = {max([k for k in choices if k[0] == variant], key=means.get) for variant in VARIANTS}
                    grid.extend(
                        {
                            "checkpoint": name,
                            "variant": k[0],
                            "lam": k[1],
                            "lr": k[2],
                            "before_pct": np.mean(baselines),
                            "after_pct": v,
                            "selected": k in winners,
                        }
                        for k, v in means.items()
                    )
                print(split, name, "complete", flush=True)
        if split == "val":
            pd.DataFrame(grid).to_csv(OUT / "validation_grid.csv", index=False)
            pd.DataFrame(checks).to_csv(OUT / "sanity.csv", index=False)
        del signals
    pd.DataFrame(tests).to_csv(OUT / "per_participant.csv", index=False)
    return early_counts


def summarize(early_counts):
    import pandas as pd  # noqa: PLC0415 -- the numerical kernels also run in the core environment

    frame = pd.read_csv(OUT / "per_participant.csv")
    grid = pd.read_csv(OUT / "validation_grid.csv")
    metrics = [c for c in frame if c.endswith("_pct")]
    ckpt = frame.groupby(["configuration", "seed", "checkpoint"])[metrics].mean().reset_index()
    config = ckpt.groupby("configuration")[metrics].agg(["mean", "std"])
    config.columns = ["_".join(col) for col in config]
    config.reset_index(inplace=True)
    selected = grid[grid.selected]
    for variant in VARIANTS:
        sel = selected[selected.variant == variant].set_index("checkpoint")
        ckpt[variant + "_lambda"] = ckpt.checkpoint.map(sel.lam)
        if variant == "adabn+head":
            ckpt["adabn+head_lr"] = ckpt.checkpoint.map(sel.lr)
    b = pd.read_csv(B / "per_checkpoint.csv").set_index("checkpoint")
    ckpt["head_only_lr"] = ckpt.checkpoint.map(b.lr)
    ckpt.to_csv(OUT / "per_checkpoint.csv", index=False)
    config.to_csv(OUT / "per_config.csv", index=False)
    rows = []
    for c, group in frame.groupby("configuration"):
        for metric in metrics[1:]:
            diff = (group[metric] - group.before_pct).groupby(group.participant).mean()
            rows.append(dict(configuration=c, variant=metric.removesuffix("_pct"), **paired(diff)))
    gains = pd.DataFrame(rows)
    gains.to_csv(OUT / "gains.csv", index=False)
    hurt = selected[selected.after_pct < selected.before_pct].groupby("variant").size()
    report(
        OUT,
        "Participant-specific batch normalization",
        "uv run muwave research adabn",
        "The episode assignments and predictions with zero adaptation matched the one-shot head evaluation. "
        "Each calibration set supplied per-channel batch normalization (BN) means and biased variances. "
        "Dropout was disabled and each preceding BN layer used its target statistics. Each mixture started "
        "from the checkpoint. Temporal and spatial projections were cached on four CPU threads. "
        "For the first validation participant at each checkpoint, a separate PyTorch forward pass checked "
        "the cached statistics and the query logits. `sanity.csv` gives the mean absolute change in the "
        "running mean of each of the three BN layers on the first draw at λ=1.\n\n"
        f"The all-unlabeled variant used every early trial once per participant ({early_counts['val']} on validation "
        f"and {early_counts['test']} on test). The one-shot evaluation supplied the head-only scores. "
        "For each variant and checkpoint, validation selected the highest mean participant balanced "
        "accuracy (BA). Ties favored the smaller mixing weight λ, then the smaller learning rate.\n\n"
        + "Of the 15 checkpoints, the following counts scored below baseline at their best validation setting — "
        + ", ".join(f"{v} {hurt.get(v, 0)}" for v in VARIANTS)
        + ". See the full grid for individual cases.\n\n"
        "Test BA (%) with sample SD over three seeds.\n\n"
        + table(config)
        + "\n\nTest gain vs before (pp), with 95% percentile intervals over 10,000 paired resamples "
        "of 20 participants, averaging the three matched seeds within participant. Counts use numerical "
        "ties within 1e-10 pp.\n\n" + table(gains),
    )


if __name__ == "__main__":
    summarize(evaluate())

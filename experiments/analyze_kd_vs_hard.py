"""Check the one-shot archive and compute seed-matched participant contrasts."""

import hashlib
import json

import numpy as np
from evaluation import CONFIGS, PAIRS, REFERENCE, RESULTS, paired, report, table


OUT = RESULTS / "one_shot_kd_vs_hard"
RAW = OUT / "evaluation"
COMMAND = "uv run muwave research one-shot"


def prediction_digest(path):
    """Hash the labelled class-ID arrays independently of ZIP compression or integer width."""
    digest = hashlib.sha256()
    with np.load(path, allow_pickle=False) as arrays:
        for key in sorted(arrays.files):
            values = arrays[key]
            if not np.issubdtype(values.dtype, np.integer) or not np.isin(values, range(4)).all():
                raise ValueError(f"{path}: {key} must contain four-class prediction or label IDs")
            digest.update(json.dumps([key, values.shape], separators=(",", ":")).encode() + b"\n")
            digest.update(values.astype("<i8", copy=False).tobytes())
    return digest.hexdigest()


def verify_predictions(current, reference, relative_path, hashes):
    expected = hashes[relative_path] if hashes is not None else prediction_digest(reference / relative_path)
    if prediction_digest(current / relative_path) != expected:
        raise ValueError(f"{relative_path}: predictions differ from the one-shot reference")


def main():
    import pandas as pd  # noqa: PLC0415 -- only the full analysis needs the REVE environment

    archive = REFERENCE
    summary = pd.read_csv(RAW / "summary.csv")
    old = pd.read_csv(archive / "summary.csv")
    hashes_path = archive / "prediction_hashes.json"
    hashes = json.loads(hashes_path.read_text()) if hashes_path.is_file() else None
    for split in ("val", "test"):
        manifest = f"episodes_{split}.json"
        if (RAW / manifest).read_bytes() != (archive / manifest).read_bytes():
            raise ValueError(f"{manifest}: the one-shot episodes differ from the reference")
        for config, seed in [("EEGNet-17k KD", 0), ("EEGNet-4k KD", 2)]:
            name = f"{CONFIGS[config]}_seed{seed}"
            pred = f"{name}/{split}/predictions.npz"
            verify_predictions(RAW, archive, pred, hashes)
            cols = ["lr", "before", "after", "gain_pp"]

            current = summary.loc[(summary.model == name) & (summary.split == split), cols].to_numpy()
            previous = old.loc[(old.model == name) & (old.split == split), cols].to_numpy()
            if current.shape != (1, len(cols)) or previous.shape != current.shape:
                raise ValueError(f"Missing or duplicate reference row for {name} {split}")
            np.testing.assert_allclose(current, previous, rtol=0, atol=1e-12)
    frames = []
    for config, directory in CONFIGS.items():
        for seed in range(3):
            name = f"{directory}_seed{seed}"
            rows = pd.read_csv(RAW / name / "test/subjects.csv")
            lr = summary.loc[(summary.model == name) & (summary.split == "test"), "lr"].item()
            frames.append(
                pd.DataFrame(
                    {
                        "configuration": config,
                        "seed": seed,
                        "checkpoint": name,
                        "participant": rows.subject,
                        "lr": lr,
                        "before_pct": 100 * rows.before,
                        "after_pct": 100 * rows.after,
                        "gain_pp": rows.gain_pp,
                    }
                )
            )
    subjects = pd.concat(frames, ignore_index=True)
    subjects.to_csv(OUT / "per_participant.csv", index=False)
    metrics = ["before_pct", "after_pct", "gain_pp"]
    ckpt = subjects.groupby(["configuration", "seed", "checkpoint", "lr"])[metrics].mean().reset_index()
    ckpt.to_csv(OUT / "per_checkpoint.csv", index=False)
    config = ckpt.groupby("configuration")[metrics].agg(["mean", "std"])
    config.columns = ["_".join(col) for col in config]
    config.reset_index(inplace=True)
    config.to_csv(OUT / "per_config.csv", index=False)

    rows = []
    for a, b in PAIRS:
        for metric in metrics if (a, b) != PAIRS[-1] else ["after_pct"]:
            matrix = subjects.pivot(index=["participant", "seed"], columns="configuration", values=metric)
            diff = (matrix[a] - matrix[b]).groupby("participant").mean()
            rows.append(dict(contrast=f"{a} minus {b}", metric=metric, **paired(diff)))
    contrasts = pd.DataFrame(rows)
    contrasts.to_csv(OUT / "contrasts.csv", index=False)
    report(
        OUT,
        "Distillation and one-shot head adaptation",
        COMMAND,
        "Each participant contributed 20 calibration draws with one trial per class. For each draw, "
        "one SGD step updated the classifier head. Feature extraction used four CPU threads and batches "
        "of eight. Validation selected the learning rate for each checkpoint. The episode assignments, "
        "predictions before and after adaptation, balanced accuracy, gains and learning rates matched the "
        "reference evaluation for both reference checkpoints.\n\n"
        "Test balanced accuracy (BA) weights participants equally. Scores are percentages, gains are "
        "percentage points (pp), and SD is the sample standard deviation over three training seeds.\n\n"
        + table(config) + "\n\nPaired differences average the three matched seeds within each participant. "
        "The 95% intervals use 10,000 participant bootstrap resamples with NumPy seed 0.\n\n"
        + table(contrasts)
        + "\n\nPer-checkpoint results and selected learning rates appear in `per_checkpoint.csv`. "
        "The evaluator writes balanced accuracy as a fraction in `evaluation/summary.csv`.",
    )


if __name__ == "__main__":
    main()

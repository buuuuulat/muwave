"""Evaluate a full REVE checkpoint with the pinned fork and retain keyed predictions."""

import argparse
import json
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory

import lmdb
import numpy as np
import training_plots as plots
from dt_cross_fitting import fit_temperature
from omegaconf import OmegaConf


def main(run, dataset=None, destination=None, device="cuda"):
    destination = destination or run
    out = destination / "plots"
    out.mkdir(parents=True, exist_ok=True)
    config = run / ".hydra/config.yaml"
    cfg = OmegaConf.load(config)
    if dataset is not None:
        windows = {"0s4s": (0, 800), "1s5s": (200, 1000)}
        original = Path(cfg.task.data_loader.dataset.path).name
        interval = json.loads((dataset / "window.json").read_text())
        if (original not in windows or (interval["start_sample"], interval["stop_sample"]) != windows[original]
                or interval["sfreq"] != 200):
            raise ValueError(f"{dataset}: cue-relative interval differs from the original {original} dataset")
        cfg.task.data_loader.dataset.path = str(dataset.resolve())
    db = cfg.task.data_loader.dataset.path
    history, best = plots.parse_dt_log(run / "train.log")
    if best is None or history[best]["stage"] != "ft":
        raise ValueError(f"{run}: missing fine-tuning history")
    plots.save_history_csv(history, out / "history.csv")
    plots.plot_learning_curves(history, out / "learning_curves.png", run.name, best)
    with TemporaryDirectory() as tmp:
        relocated = Path(tmp) / "config.yaml"
        OmegaConf.save(cfg, relocated)
        result = plots._evaluate_checkpoint(str(run), str(relocated), None, 0, device)
    temperature = fit_temperature(*result["val"])
    summary = {
        "epochs": len(history),
        "checkpoint_epoch": history[best],
        "temperature_fitted_on_val": temperature,
        "metrics_T1": {},
        "metrics_T_val": {},
    }
    predictions, calibration = {}, {}
    with lmdb.open(db, readonly=True, lock=False) as env, env.begin() as txn:
        keys = pickle.loads(txn.get(b"__keys__"))
    for split, (logits, labels) in result.items():
        probs, calibrated = plots._softmax(logits), plots._softmax(logits, temperature)
        summary["metrics_T1"][split] = plots.calibration_metrics(probs, labels)
        summary["metrics_T_val"][split] = plots.calibration_metrics(calibrated, labels)
        calibration[split] = {"probs": probs, "probs_t": calibrated, "labels": labels}
        if split in ("val", "test"):
            predictions[f"{split}_keys"] = np.array(keys[split])
            predictions[f"{split}_labels"] = labels
            predictions[f"{split}_logits"] = logits
    plots.plot_calibration(calibration, out / "calibration.png", run.name, temperature)
    np.savez_compressed(destination / "predictions.npz", **predictions)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--data", type=Path, help="Override the archived LMDB path")
    parser.add_argument("--out", type=Path, help="Write evaluation results into a new directory")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.out and args.out.exists():
        parser.error("--out must be a new directory")
    main(args.run, args.data, args.out, args.device)

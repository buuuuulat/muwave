"""Evaluate a full REVE checkpoint with the pinned fork and retain keyed predictions."""

import json
import pickle
import sys
from pathlib import Path

import lmdb
import numpy as np
import training_plots as plots
from dt_cross_fitting import fit_temperature
from omegaconf import OmegaConf


def main(run):
    out = run / "plots"
    out.mkdir(exist_ok=True)
    config = run / ".hydra/config.yaml"
    db = OmegaConf.load(config).task.data_loader.dataset.path
    history, best = plots.parse_dt_log(run / "train.log")
    if best is None or history[best]["stage"] != "ft":
        raise ValueError(f"{run}: missing fine-tuning history")
    plots.save_history_csv(history, out / "history.csv")
    plots.plot_learning_curves(history, out / "learning_curves.png", run.name, best)
    result = plots._evaluate_checkpoint(str(run), str(config), None, 0, "cuda")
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
        calibration[split] = dict(probs=probs, probs_t=calibrated, labels=labels)
        if split in ("val", "test"):
            predictions[f"{split}_keys"] = np.array(keys[split])
            predictions[f"{split}_labels"] = labels
            predictions[f"{split}_logits"] = logits
    plots.plot_calibration(calibration, out / "calibration.png", run.name, temperature)
    np.savez_compressed(run / "predictions.npz", **predictions)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))

"""Verify the stored trials against the participant, key and label inventory of the original 0–4/1–4 s cohort."""

import argparse
import hashlib
import json
import pickle
from pathlib import Path

import lmdb
import numpy as np

from muwave.data import SPLITS, trial_window


REFERENCE = Path(__file__).resolve().parents[1] / "docs/results/full_reve_windows/cohort.json"


def audit(root, cohort):
    window = trial_window(root)
    shape = (64, window["stop_sample"] - window["start_sample"])
    with lmdb.open(str(root), readonly=True, lock=False) as db, db.begin() as txn:
        splits = pickle.loads(txn.get(b"__keys__"))
        for name in SPLITS:
            keys = splits[name]
            expected = cohort[name]
            if (
                len(keys) != len(set(keys))
                or len(keys) != expected["trials"]
                or sorted({k[:4] for k in keys}) != expected["subjects"]
            ):
                raise ValueError(f"{name}: trial keys or participant set differs from reference cohort")
            labels = []
            for key in keys:
                item = pickle.loads(txn.get(key.encode()))
                if item["sample"].shape != shape or not np.isfinite(item["sample"]).all():
                    raise ValueError(f"{key}: invalid EEG or shape")
                labels.append(f"{key} {item['label']}\n")
            digest = hashlib.sha256("".join(sorted(labels)).encode()).hexdigest()
            if digest != expected["trial_label_sha256"]:
                raise ValueError(f"{name}: trial labels differ from the reference cohort")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    audit(parser.parse_args().dataset, json.loads(REFERENCE.read_text()))

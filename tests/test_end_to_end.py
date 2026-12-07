"""Small, offline checks through the same entry points used by the real workflows."""

import csv
import json
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from muwave.data import load_montage, load_split
from muwave.models.students import build_student


ROOT = Path(__file__).resolve().parents[1]
CXX = shutil.which("c++")


class PublicWorkflowTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                        MPLBACKEND="Agg", MPLCONFIGDIR=str(self.work / "matplotlib"))

    def invoke(self, *args):
        process = subprocess.run(args, cwd=ROOT, env=self.env, capture_output=True, text=True, check=False)
        self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
        return process.stdout

    def cli(self, *args):
        return self.invoke(sys.executable, "-m", "muwave.cli", *args)

    def test_device_report_matches_published_measurements(self):
        out = self.work / "report"
        self.cli("benchmark", "report", "--out", out)
        for name in ("timings.csv", "streaming-summary.csv"):
            self.assertEqual((out / name).read_bytes(), (ROOT / "docs/results/esp32s3" / name).read_bytes())

    def test_train_reload_and_adapt_on_small_synthetic_dataset(self):
        # Distinct people for train/validation/test, with disjoint early and late trials.
        rng = np.random.default_rng(42)
        for subject, split in enumerate(("train", "val", "test"), 1):
            labels = np.tile(np.arange(4), 2)
            keys = [f"S{subject:03}R{run:02}-{i}" for run in (4, 8) for i in range(4)]
            np.savez(self.work / f"{split}.npz", x=rng.normal(size=(8, 64, 800)).astype(np.float32),
                     y=labels, keys=keys, teacher=np.eye(4, dtype=np.float32)[labels] * 0.6 + 0.1)
        self.cli("train", "--models", "eegnet-4k", "--pos", "mlp", "--alpha", "0.5",
                 "--seeds", "0", "--epochs", "1", "--batch-size", "4", "--no-plots", "--device", "cpu",
                 "--data", self.work, "--runs-dir", self.work, "--exp", "student")
        exp = self.work / "student"
        run = exp / "eegnet-4k_pos-mlp_kd0.5/seed0"
        metrics = json.loads((run / "metrics.json").read_text())
        self.assertEqual(metrics["best_epoch"], 0)
        with (exp / "summary.csv").open() as source:
            summary = next(csv.DictReader(source))
        self.assertAlmostEqual(float(summary["test_balanced_acc_mean"]), metrics["test"]["balanced_acc"])
        with np.load(run / "predictions.npz") as pred:
            self.assertEqual(pred["test_logits"].shape, (8, 4))
        out = self.work / "one-shot"
        self.invoke(sys.executable, "scripts/eval_one_shot.py", "--data", self.work, "--runs", run,
                    "--draws", "2", "--rates", "0.001", "--out", out, "--threads", "1")
        episodes = json.loads((out / "episodes_test.json").read_text())["S003"]
        self.assertEqual(len(episodes["support"]), 2)
        for draw in episodes["support"]:
            self.assertEqual(len(set(draw)), 4)
            self.assertTrue(set(draw).isdisjoint(episodes["query"]))
        with (out / "summary.csv").open() as source:
            self.assertEqual({row["split"] for row in csv.DictReader(source)}, {"val", "test"})

    @unittest.skipUnless(CXX, "A C++ compiler is needed for the native firmware checks")
    def test_export_and_verify_three_native_kernels(self):
        # No downloaded signals or weights. A generated checkpoint exercises the full exporter.
        torch.manual_seed(17)
        model = build_student("eegnet-4k", "mlp").eval()
        rng = np.random.default_rng(8)
        labels = np.tile(np.arange(4), 8)
        signals = rng.normal(0, 40, size=(len(labels), 64, 800)).astype(np.float32)
        for name, count in (("train", 32), ("val", 4)):
            np.savez(self.work / f"{name}.npz", x=signals[:count], y=labels[:count],
                     keys=[f"trial{i}" for i in range(count)], teacher=np.eye(4)[labels[:count]])
        with torch.inference_mode():
            reference = model(load_split(self.work / "val.npz").x, load_montage()).numpy()
        (self.work / "config.json").write_text(json.dumps({"model": "eegnet-4k", "pos": "mlp", "n_times": 800}))
        torch.save(model.state_dict(), self.work / "model_best.pt")
        np.savez(self.work / "predictions.npz", val_logits=reference)
        self.cli("benchmark", "export", "--out", self.work, "--data", self.work, self.work)
        self.cli("benchmark", "precision", "--out", self.work, "--data", self.work, self.work)
        with (self.work / "precision-validation.csv").open(newline="") as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 3)
        result = self.cli("benchmark", "host", "--fixtures", self.work, "--cxx", CXX)
        self.assertIn("check,eegnet-4k,impulse_first", result)
        self.assertIn("check,eegnet-4k-bf16", result)
        self.assertIn("check,eegnet-4k-int4", result)

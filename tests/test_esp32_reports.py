"""Verify that damaged measurements cannot replace a completed board report."""

import csv
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from benchmarks.esp32s3.export import validation_logits
from muwave.data import Split


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "docs/results/esp32s3"
REPORT = ROOT / "benchmarks/esp32s3/report.py"


class ESP32ReportTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.archive = Path(work.name) / "archive"
        shutil.copytree(ARCHIVE, self.archive)
        self.out = Path(work.name) / "report"
        self.out.mkdir()

    def assert_rejected(self, reason, out=None):
        output = self.out if out is None else out
        existing = {p.name: p.read_bytes() for p in output.iterdir() if p.is_file()}
        result = subprocess.run(
            [sys.executable, "-B", REPORT, "--archive", self.archive, "--out", output],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(reason, result.stderr)
        self.assertEqual({p.name: p.read_bytes() for p in output.iterdir() if p.is_file()}, existing)

    def test_stream_errors_in_checks_and_replays(self):
        path = self.archive / "streaming-uart.log"
        original = path.read_text().splitlines()
        columns = next(line for line in original if line.startswith("columns,")).split(",")
        # A failed replay must leave both files from the last successful report together.
        for name in ("timings.csv", "streaming-summary.csv"):
            (self.out / name).write_text("previous report")
        for kind, field, reason in (
            ("check", 3, "Invalid reference error"),
            ("check", 4, "Invalid reference error"),
            ("window", columns.index("batch_max_abs"), "Logit check failed"),
            ("window", columns.index("torch_max_abs"), "Logit check failed"),
        ):
            line = next(i for i, row in enumerate(original) if row.startswith(f"{kind},"))
            for value in ("nan", "-0.1", "inf", "0.001"):
                with self.subTest(kind=kind, field=field, value=value):
                    lines = original.copy()
                    cells = lines[line].split(",")
                    cells[field] = value
                    lines[line] = ",".join(cells)
                    path.write_text("\n".join(lines) + "\n")
                    self.assert_rejected(reason)

    def test_rejects_mismatched_trials_between_models(self):
        for filename, reason in (
            ("fp32-uart.log", "Incomplete measurements"),
            ("streaming-uart.log", "Missing input or boundary check"),
        ):
            with self.subTest(filename=filename):
                path = self.archive / filename
                original = path.read_text()
                path.write_text(original.replace(",eegnet-17k,S071R04-1,", ",eegnet-17k,S071R04-999,"))
                self.assert_rejected(reason)
                path.write_text(original)

    def test_rejects_duplicate_or_invalid_validation_scores(self):
        path = self.archive / "fp32-validation.csv"
        with path.open(newline="") as stream:
            original = list(csv.reader(stream))
        for score in ("duplicate", "nan", "-0.2", "1.01"):
            with self.subTest(score=score):
                rows = [r.copy() for r in original]
                if score == "duplicate":
                    rows.append(rows[1])
                else:
                    rows[1][-1] = score
                with path.open("w", newline="") as stream:
                    csv.writer(stream).writerows(rows)
                self.assert_rejected("invalid or duplicate validation score")

    def test_rejects_archive_as_output(self):
        self.assert_rejected("--out must differ", self.archive)

    def test_exports_match_predictions_by_trial_key(self):
        labels = np.arange(4)
        keys = np.array([f"trial{i}" for i in labels])
        logits = np.eye(4)
        split = Split(torch.empty(4, 0), torch.from_numpy(labels), keys.tolist(), None)
        order = [3, 0, 2, 1]
        archive = self.out / "predictions.npz"
        np.savez(archive, val_logits=logits[order], val_keys=keys[order], val_labels=labels[order])
        np.testing.assert_array_equal(validation_logits(self.out, split), logits)
        np.savez(archive, val_logits=logits, val_keys=keys, val_labels=labels[::-1])
        with self.assertRaisesRegex(ValueError, "validation labels differ"):
            validation_logits(self.out, split)
        np.savez(archive, val_logits=logits)
        np.testing.assert_array_equal(validation_logits(self.out, split), logits)

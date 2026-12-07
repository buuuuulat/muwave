import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from muwave.metrics import classification_metrics, softmax
from scripts import diagnostics_bootstrap as bootstrap
from scripts.diagnostics_filters import geometry


RESULTS = Path(__file__).resolve().parents[1] / "docs/results/diagnostics"


class StudentDiagnosticsTests(unittest.TestCase):
    def test_archived_participant_counts_reproduce_reports(self):
        for series, pairs in (("v1", bootstrap.V1), ("v2", bootstrap.V2)):
            with (RESULTS / f"{series}_counts.csv").open(newline="") as stream:
                actual = bootstrap.compare(csv.DictReader(stream), pairs, 10_000, 0)
            with (RESULTS / f"{series}_contrasts.csv").open(newline="") as stream:
                expected = list(csv.DictReader(stream))
            for a, b in zip(actual, expected, strict=True):
                self.assertEqual((a["model_a"], a["model_b"]), (b["model_a"], b["model_b"]))
                for column in ("delta_ba", "ci_low", "ci_high"):
                    self.assertAlmostEqual(a[column], float(b[column]), places=12)
        self.assertAlmostEqual(actual[0]["delta_ba"], 0.040, places=3)

    def test_keyed_predictions_realign_and_legacy_requires_known_order(self):
        keys = np.array([f"S001R04-{i}" for i in range(4)])
        y = np.arange(4)
        scores = np.eye(4)
        reverse = np.arange(3, -1, -1)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            (path / "metrics.json").write_text(json.dumps({"test": classification_metrics(softmax(scores), y)}))
            np.savez(
                path / "predictions.npz", test_logits=scores[reverse], test_keys=keys[reverse], test_labels=y[reverse]
            )
            np.testing.assert_array_equal(bootstrap.aligned_logits(path, keys, y), scores)
            with self.assertRaisesRegex(ValueError, "labels differ"):
                bootstrap.aligned_logits(path, keys, y[reverse])
            np.savez(path / "predictions.npz", test_logits=scores)
            with self.assertRaisesRegex(ValueError, "original ordered"):
                bootstrap.aligned_logits(path, keys, y)

    def test_paired_contrast_pools_class_counts_and_averages_seeds(self):
        rows = []
        for model in ("a", "b"):
            for name, n in (("large", 3), ("small", 1)):
                row = {"model": model, "participant": name, "seeds": "seed0|seed1"}
                for c in range(4):
                    row[f"trials_{c}"] = n
                    row[f"correct_{c}"] = n if model == "a" and name == "large" else 0
                rows.append(row)
        result = bootstrap.compare(rows, [("a", "b"), ("a", "a")], 1000, 0)
        self.assertEqual(result[0]["delta_ba"], 3 / 8)
        self.assertEqual((result[1]["ci_low"], result[1]["ci_high"]), (0, 0))
        with self.assertRaisesRegex(ValueError, "unmatched"):
            bootstrap.compare(rows[:-1], [("a", "b")], 10, 0)
        with self.assertRaisesRegex(ValueError, "expected seeds"):
            bootstrap.compare(rows, [("a", "b")], 10, 0, expected_seeds={"seed0"})

    def test_filter_coordinate_fit_and_group_energy(self):
        xyz = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]])
        weights = np.array([xyz[:, 0] + 1, 2 * xyz[:, 1] - xyz[:, 2]])
        result = geometry(weights, xyz, [0, 2])
        self.assertAlmostEqual(result["mean_xyz_r2"], 1.0)
        self.assertAlmostEqual(
            result["group_energy_fraction"], np.square(weights[:, [0, 2]]).sum() / np.square(weights).sum()
        )

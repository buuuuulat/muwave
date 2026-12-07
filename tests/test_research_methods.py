# ruff: noqa: E402 -- exercise the same imports as the repository entry point.
"""Fast algorithm checks without training, real checkpoints or device measurements."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from analyze_kd_vs_hard import prediction_digest, verify_predictions
from cpu_benchmark import needs_third
from eval_adabn import Participant, check_reference
from evaluation import one, paired


class ResearchMethodsTests(unittest.TestCase):
    def test_one_shot_reference_with_and_without_binary_archives(self):
        with TemporaryDirectory() as work:
            current, reference = (Path(work) / name for name in ("current", "reference"))
            current.mkdir()
            reference.mkdir()
            name = "predictions.npz"
            truth = np.array([3, 0, 1, 2])
            np.savez(reference / name, labels=truth, after=truth[None, :])
            np.savez_compressed(current / name, after=truth[None, :].astype("<i4"), labels=truth)
            hashes = {name: prediction_digest(reference / name)}
            verify_predictions(current, reference, name, None)
            (reference / name).unlink()
            verify_predictions(current, reference, name, hashes)
            for changed in (truth[::-1][None, :], truth):
                with self.subTest(shape=changed.shape):
                    np.savez(current / name, labels=truth, after=changed)
                    with self.assertRaisesRegex(ValueError, "predictions differ"):
                        verify_predictions(current, reference, name, hashes)

    def test_adabn_reference(self):
        torch.manual_seed(4)
        torch.set_num_threads(1)
        model = one.EEGNet(n_times=96, n_chans=64, f1=2, pos="mlp").eval().requires_grad_(False)
        x = torch.randn(10, 64, 96)
        pos = one.load_montage()
        support = np.array([0, 3, 5, 6])
        query = np.array([1, 2, 4, 7, 8, 9])
        with torch.no_grad():
            native = model(x[query], pos)
            cache = Participant(model, x, pos)
            target = cache.target(support)
            torch.testing.assert_close(model.head(cache.features(query, target, 0.0)), native, atol=2e-5, rtol=2e-5)
            check_reference(cache, x, support, query, pos, target)

    def test_paired_participant_bootstrap(self):
        stats = paired(np.ones(20))
        self.assertEqual((stats["low_pp"], stats["high_pp"], stats["improved"]), (1.0, 1.0, 20))
        stats = paired(np.zeros(20))
        self.assertEqual((stats["mean_pp"], stats["median_pp"], stats["unchanged"]), (0.0, 0.0, 20))

    def test_cpu_repeat_rule(self):
        stable = {"median_ms": 1.0, "p95_ms": 1.0, "mean_ms": 1.0, "delta_mb": 1.0, "batch64_trials_s": None}
        runs = {1: [dict(stable), dict(stable)], 4: [dict(stable), dict(stable)]}
        self.assertFalse(needs_third(runs))
        runs[4][1]["mean_ms"] = 1.11
        self.assertTrue(needs_third(runs))


if __name__ == "__main__":
    unittest.main()

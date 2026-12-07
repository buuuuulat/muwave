import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import plot_pooling_attention as pooling


ARCHIVE = Path(__file__).resolve().parents[1] / "docs/results/diagnostics/pooling_attention.json"


class PoolingArchiveTests(unittest.TestCase):
    def test_published_runs_and_weights(self):
        archive = json.loads(ARCHIVE.read_text())
        self.assertEqual(archive["n_trials"], 1803)
        runs = archive["runs"]
        self.assertEqual(len({(r["configuration"], r["seed"]) for r in runs}), 18)
        for run in runs:
            mean = np.array(run["mean_weights"])
            self.assertEqual(mean.shape, (64, 4))
            self.assertTrue(np.all(mean >= 0))
            self.assertAlmostEqual(mean.sum(), 1, places=5)
        best = [r for r in runs if r["configuration"] == "reve-68k_pos-reve_kd1"]
        self.assertEqual([round(r["effective_tokens"]) for r in best], [16, 36, 18])

    def test_render_without_checkpoints_or_test_trials(self):
        with tempfile.TemporaryDirectory() as work:
            out = Path(work) / "figures/map.png"
            args = ["plot_pooling_attention.py", "--archive", str(ARCHIVE), "--out", str(out)]
            with patch("sys.argv", args), patch.object(pooling, "extract", side_effect=AssertionError):
                pooling.main()
            self.assertEqual(out.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

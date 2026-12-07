"""Portable regression checks for the released research results and figure generator."""

import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from matplotlib.text import Text

from experiments.figures import hardware, plots


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "docs/results"


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


class ResearchReportTests(unittest.TestCase):
    def test_public_figure_labels(self):
        rendered = set()

        def inspect(figure, _output, name):
            rendered.add(name)
            figure.canvas.draw()
            with self.subTest(figure=name):
                for artist in figure.findobj(Text):
                    self.assertNotRegex(artist.get_text(), r"[\u0400-\u052f]")
                for ax in figure.axes:
                    for label in (ax.xaxis.label, ax.yaxis.label):
                        if label.get_text():
                            box = label.get_window_extent()
                            self.assertTrue(figure.bbox.contains(*box.p0) and figure.bbox.contains(*box.p1),
                                            f"Clipped axis label: {label.get_text()}")

        with (tempfile.TemporaryDirectory() as work, patch.object(plots, "save_figure", inspect),
              patch.object(hardware, "save_figure", inspect)):
            plots.render(ARCHIVE, ARCHIVE, ARCHIVE, Path(work))
        self.assertIn("pareto", rendered)
        self.assertIn("esp_stream", rendered)

    def test_complete_report_rebuilds_its_own_inputs(self):
        # A public checkout can regenerate the report with only the source measurements.
        with tempfile.TemporaryDirectory() as work:
            checkout = Path(work)
            for name in ("scripts", "experiments", "benchmarks/esp32s3", "docs/results"):
                shutil.copytree(ROOT / name, checkout / name, ignore=shutil.ignore_patterns("__pycache__", "*.npz"))
            archive = checkout / "docs/results"
            for name in ("diagnostics/v2_contrasts.csv", "esp32s3/timings.csv", "esp32s3/streaming-summary.csv"):
                (archive / name).unlink()
            env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), MPLCONFIGDIR=str(checkout / "mpl"))
            command = [sys.executable, "-m", "muwave.cli", "report"]
            rejected = subprocess.run(
                [*command, "--out", archive], cwd=checkout, env=env, capture_output=True, check=False
            )
            self.assertNotEqual(rejected.returncode, 0)
            self.assertFalse((archive / "diagnostics/v2_contrasts.csv").exists())
            subprocess.run(command, cwd=checkout, env=env, check=True)
            out = checkout / "build/report"
            main = {r["model"]: r for r in rows(out / "research/tables/main.csv")}
            self.assertAlmostEqual(float(main["eegnet-17k_pos-mlp_kd0.5"]["ci_low_pp"]), 2.19, places=2)
            stream = {r["model"]: r for r in rows(out / "research/tables/stream.csv")}
            self.assertAlmostEqual(float(stream["eegnet-17k"]["response_p95_ms"]), 49.537)
            for name in ("esp_precision", "esp_stream", "esp_stream_windows", "hardware_latency"):
                self.assertTrue((out / f"research/figures/{name}.png").is_file())

    def test_offline_report(self):
        names = {
            "pareto",
            "ablation",
            "learning_curves",
            "subjects",
            "adapt_ba",
            "adapt_gain",
            "cpu_latency",
            "hardware_latency",
            "esp_precision",
            "esp_stream",
            "esp_stream_windows",
        }
        with tempfile.TemporaryDirectory() as work:
            output = Path(work) / "report"
            env = dict(os.environ, XDG_CACHE_HOME=str(Path(work) / "cache"), MPLCONFIGDIR=str(Path(work) / "mpl"))
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(ROOT / "experiments/research.py"),
                    "report",
                    "--archive",
                    str(ARCHIVE),
                    "--out",
                    str(output),
                ],
                cwd=work,
                env=env,
                check=True,
            )
            generated = output / "figures"
            self.assertEqual({p.name for p in generated.iterdir()}, {f"{n}.{s}" for n in names for s in ("pdf", "png")})
            for name in names:
                self.assertTrue((generated / f"{name}.pdf").read_bytes().startswith(b"%PDF-"))
                self.assertTrue((generated / f"{name}.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
            tables = output / "tables"
            sizes = {"main": 6, "ablation": 8, "calib": 5, "cpu": 5, "stream": 2, "adapt": 6, "adabn": 5, "subjects": 6}
            self.assertEqual({p.stem: len(rows(p)) for p in tables.iterdir()}, sizes)
            main = {r["model"]: r for r in rows(tables / "main.csv")}
            kd = main["eegnet-17k_pos-mlp_kd0.5"]
            self.assertAlmostEqual(float(kd["test_ba_pct"]), 63.56410652, places=6)
            self.assertAlmostEqual(float(kd["difference_pp"]), 3.97760471, places=6)
            self.assertAlmostEqual(float(kd["ci_low_pp"]), 2.19, places=2)
            self.assertAlmostEqual(float(kd["ci_high_pp"]), 5.83, places=2)
            self.assertAlmostEqual(float(main["REVE-Base"]["test_nll"]), 0.912, places=3)
            stream = {r["model"]: r for r in rows(tables / "stream.csv")}
            self.assertAlmostEqual(float(stream["eegnet-17k"]["response_p95_ms"]), 49.537)

    def test_matched_reference_episodes(self):
        series = ARCHIVE / "one_shot_kd_vs_hard"
        summary = rows(series / "evaluation/summary.csv")
        self.assertEqual(len(summary), 30)
        for split, count in (("val", 19), ("test", 20)):
            manifest = json.loads((series / f"evaluation/episodes_{split}.json").read_text())
            self.assertEqual(len(manifest), count)
            for record in manifest.values():
                self.assertEqual(len(record["support"]), 20)
                for draw in record["support"]:
                    self.assertEqual(len(set(draw)), 4)
                    self.assertFalse(set(draw).intersection(record["query"]))
        for row in rows(ARCHIVE / "adabn/per_checkpoint.csv"):
            self.assertTrue(all(0 < float(v) <= 1 for k, v in row.items() if k.endswith("_lambda")))
        self.assertEqual(len(rows(ARCHIVE / "per_subject_kd/per_participant.csv")), 120)
        attempts = [json.loads(line) for line in (ARCHIVE / "cpu_benchmark/attempts.jsonl").read_text().splitlines()]
        self.assertEqual(sum(r["post_load"] < 2 for r in attempts), 22)
        self.assertEqual(len(attempts), 29)


if __name__ == "__main__":
    unittest.main()

"""Check command discovery and argument handling without launching experiments."""

import io
import os
import shutil
import subprocess
import tempfile
import unittest
from contextlib import chdir, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from muwave import cli


ROOT = Path(__file__).resolve().parents[1]


class CommandTests(unittest.TestCase):
    def test_list_names_every_protocol_and_benchmark(self):
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(cli.main(["list"]), 0)
        catalog = output.getvalue()
        for name in (*cli.PHYSIONET_RECIPES, *cli.PAIRED_RECIPES, "few-shot"):
            self.assertIn(f"uv run muwave run {name}", catalog)
        for name in cli.BENCHMARKS:
            self.assertIn(f"uv run muwave benchmark {name}", catalog)
        self.assertIn("long, CUDA", catalog)
        self.assertIn("uv run --extra prep muwave verify", catalog)
        self.assertIn("muwave run prepare --help", catalog)

    def test_help_for_each_recipe_is_local_and_specific(self):
        options = {
            "prepare": "--teachers", "crossfit": "--data", "teachers": "--out", "students-v1": "--device",
            "students-v2": "--device", "full-1s4s": "--out", "crossfit-1s4s": "--data", "students-1s4s": "--device",
            "paired-prepare": "--out", "paired-windows": "--out", "paired-repeat": "--out", "few-shot": "output_root",
        }
        with chdir(ROOT), patch.object(cli.subprocess, "run") as launch:
            for name, flag in options.items():
                with (self.subTest(name=name), redirect_stdout(io.StringIO()) as output,
                      self.assertRaises(SystemExit) as ex):
                    cli.main(["run", name, "--help"])
                self.assertEqual(ex.exception.code, 0)
                self.assertIn(flag, output.getvalue())
                self.assertIn(f"muwave run {name}", output.getvalue())
            launch.assert_not_called()

    def test_invalid_recipe_arguments_never_launch_experiments(self):
        invocations = [
            ["run", "paired-windows", "--dry-run"], ["run", "paired-prepare", "--out"],
            ["run", "paired-repeat", "extra"], ["run", "few-shot", "--typo"],
            ["run", "few-shot", "output", "gpu"], ["run", "teachers", "--device", "cpu"],
            ["run", "students-v2", "--teachers", "labels"], ["run", "prepare", "--teach", "labels"],
            ["run", "--dry-run", "crossfit"], ["benchmark", "--dry-run", "capture"],
        ]
        with chdir(ROOT), patch.object(cli.subprocess, "run") as launch:
            for argv in invocations:
                with self.subTest(argv=argv), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ex:
                    cli.main(argv)
                self.assertEqual(ex.exception.code, 2)
            launch.assert_not_called()

    def test_valid_recipe_arguments_reach_the_launcher(self):
        with chdir(ROOT), patch.object(cli.subprocess, "run") as launch:
            launch.return_value.returncode = 17
            self.assertEqual(cli.main(["run", "students-1s4s", "--out", "my runs", "--device", "cpu"]), 17)
            self.assertEqual(
                launch.call_args.args[0][-6:], ["1s4s", "students-v2", "--out", "my runs", "--device", "cpu"],
            )
            self.assertEqual(cli.main(["run", "paired-prepare", "--out", "my paired run"]), 17)
            self.assertEqual(launch.call_args.args[0][-3:], ["prepare", "--out", "my paired run"])
            self.assertEqual(cli.main(["run", "few-shot", "my run", "cpu"]), 17)
            self.assertEqual(launch.call_args.args[0][-2:], ["my run", "cpu"])

    def test_shell_entry_points_reject_mistakes_before_creating_outputs(self):
        with tempfile.TemporaryDirectory() as work:
            project = Path(work)
            scripts = project / "scripts"
            scripts.mkdir()
            # Give an accidental launch no access to the project, uv, model files or a GPU.
            (project / "dirname").symlink_to(shutil.which("dirname"))
            for filename, args in (
                ("physionet_paired_windows.sh", ["all", "--dry-run"]),
                ("physionet_paired_windows.sh", ["all", "--out"]),
                ("physionet_few_shot.sh", ["--dry-run"]),
                ("physionet_few_shot.sh", ["out", "mps", "extra"]),
            ):
                script = scripts / filename
                shutil.copyfile(ROOT / "scripts" / filename, script)
                with self.subTest(filename=filename, args=args):
                    result = subprocess.run(
                        [shutil.which("bash"), script, *args], env={**os.environ, "PATH": work},
                        capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertIn("Usage", result.stderr)
                    self.assertFalse((project / "runs").exists())

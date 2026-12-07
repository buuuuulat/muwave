"""Regression checks for the original, cropped and paired-window data and report pipelines."""

import csv
import hashlib
import importlib.util
import itertools
import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from muwave.data import dataset_fingerprint, load_split
from muwave.models.students import STUDENTS, pos_modes
from muwave.summarize import teacher_references
from muwave.train import RECIPE_FIELDS, install_run, validate_resume
from scripts import build_dataset, paired_report, physionet_recipe


ROOT = Path(__file__).resolve().parents[1]


def options(args, option, default):
    if option not in args:
        return default
    return itertools.takewhile(lambda arg: not arg.startswith("--"), args[args.index(option) + 1 :])


class PipelineTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.work = Path(work.name)

    def test_paired_archive_reproduces_primary_and_repeat_separately(self):
        src = ROOT / "docs/results/paired_windows"
        with (src / "participant_confusions.csv").open() as f:
            rows = list(csv.DictReader(f))
        data = {s: paired_report.matrices(rows, s) for s in ("val", "test")}
        paired_report.compare(self.work, data)
        self.assertEqual((self.work / "comparison.md").read_text(), (src / "comparison.md").read_text())
        self.assertAlmostEqual(100 * paired_report.accuracy(data["test"]["REVE", "1s5s", "2"].sum(0)), 25.65, places=2)
        self.assertAlmostEqual(100 * paired_report.accuracy(data["test"][paired_report.REPEAT].sum(0)), 43.78, places=2)
        # One missing participant/class in any matched arm invalidates the paired bootstrap.
        with self.assertRaises(ValueError):
            paired_report.matrices(rows[1:], rows[0]["split"])

    def test_dataset_signature_ignores_path_and_detects_changed_window_or_signal(self):
        original = self.work / "db"
        original.mkdir()
        (original / "data.mdb").write_bytes(b"fixture")
        relocated = self.work / "moved"
        shutil.copytree(original, relocated)
        fingerprint = dataset_fingerprint(original)
        self.assertEqual(dataset_fingerprint(relocated), fingerprint)
        (relocated / "window.json").write_text('{"start_sample":200,"stop_sample":1000,"sfreq":200}')
        self.assertNotEqual(dataset_fingerprint(relocated), fingerprint)
        (original / "data.mdb").write_bytes(b"updated")
        self.assertNotEqual(dataset_fingerprint(original), fingerprint)

    def test_smoke_sample_retains_each_short_split_trial_once(self):
        labels = np.arange(4)
        path = self.work / "short.npz"
        np.savez(
            path,
            x=np.zeros((4, 64, 800), dtype=np.float32),
            y=labels,
            keys=["a", "b", "c", "d"],
            teacher=np.eye(4)[labels],
        )
        self.assertEqual(load_split(path, limit=256).keys, ["a", "b", "c", "d"])

    def test_adaptation_figures_rebuild_from_public_csv(self):
        for mode, stems in (
            ("one", ("balanced_accuracy", "participant_gains")),
            ("few", ("validation_rates", "test_gains", "head_rate_check")),
        ):
            archive = ROOT / f"docs/results/{mode}_shot_0s4s_mps"
            out = self.work / mode
            subprocess.run(
                [
                    sys.executable,
                    ROOT / f"scripts/plot_{mode}_shot.py",
                    archive,
                    "--out",
                    out,
                    "--labels",
                    "EEGNet-17k",
                    "EEGNet-4k",
                    "REVE-Base",
                ],
                env=os.environ | {"MPLBACKEND": "Agg", "MPLCONFIGDIR": str(self.work / "mpl")},
                check=True,
                capture_output=True,
            )
            for stem in stems:
                self.assertTrue((out / f"{stem}.pdf").read_bytes().startswith(b"%PDF-"))
                self.assertTrue((out / f"{stem}.png").read_bytes().startswith(b"\x89PNG"))
            # The plotting entry points also rebuild the machine-readable numerical outputs.
            csv_name = "test_gains.csv" if mode == "one" else "sweep.csv"
            with (out / csv_name).open() as got, (archive / csv_name).open() as expected:
                for actual, reference in zip(csv.DictReader(got), csv.DictReader(expected), strict=True):
                    for column, value in actual.items():
                        try:
                            number = float(value)
                        except ValueError:
                            self.assertEqual(value, reference[column])
                        else:
                            self.assertAlmostEqual(number, float(reference[column]), places=10)

    def test_resume_rejects_stale_or_legacy_recipe(self):
        cfg = dict.fromkeys(RECIPE_FIELDS, 1)
        (self.work / "config.json").write_text(json.dumps(cfg))
        validate_resume(self.work, cfg | {"data": "/relocated"})
        for key in ("dataset_sha256", "training_code_sha256", "lr", "epochs", "smoke"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                validate_resume(self.work, cfg | {key: 2})
        (self.work / "config.json").write_text("{}")
        with self.assertRaises(ValueError):
            validate_resume(self.work, cfg)
        self.assertEqual(teacher_references(self.work), {})

    def test_teacher_resume_checks_dataset_and_recipe_before_reusing_completed_run(self):
        run = self.work / "seed0"
        protocol = {"reve_revision": "example", "overrides": ["seed=0"]}
        self.assertFalse(physionet_recipe.seed_protocol(run, "data-id", protocol, False))
        run.mkdir()
        (run / "dataset.sha256").write_text("data-id")
        (run / "recipe.json").write_text(json.dumps(protocol))
        self.assertTrue(physionet_recipe.seed_protocol(run, "data-id", protocol, True))
        with self.assertRaises(ValueError):
            physionet_recipe.seed_protocol(run, "other-data", protocol, True)
        with self.assertRaises(ValueError):
            physionet_recipe.seed_protocol(run, "data-id", protocol | {"reve_revision": "different"}, True)
        self.assertFalse(physionet_recipe.seed_protocol(run, "data-id", protocol, False))
        self.assertFalse(run.exists())
        self.assertEqual(len(list(self.work.glob("interrupted_seed0-*/seed0/recipe.json"))), 1)

    def test_overwrite_preserves_previous_files_and_restores_them_if_install_fails(self):
        run = self.work / "seed0"
        run.mkdir()
        (run / "metrics.json").write_text("legacy metrics")
        (run / "field_notes.txt").write_text("Original notes")
        # A failed directory replacement must leave the previous seed loadable.
        with self.assertRaises(FileNotFoundError):
            install_run(self.work / "missing", run)
        self.assertEqual((run / "metrics.json").read_text(), "legacy metrics")
        stage = self.work / "updated"
        stage.mkdir()
        (stage / "metrics.json").write_text("retrained metrics")
        install_run(stage, run)
        self.assertEqual((run / "metrics.json").read_text(), "retrained metrics")
        notes = next(self.work.glob(".previous-seed0-*/seed0/field_notes.txt"))
        self.assertEqual(notes.read_text(), "Original notes")

    def test_published_student_grids_match_all_recorded_seeds(self):
        for version in (1, 2):
            exp = f"students_v{version}"
            with (ROOT / "docs/results" / exp / "seeds.csv").open() as f:
                archived = {(r["model"], r["pos"], float(r["alpha"]), int(r["seed"])) for r in csv.DictReader(f)}
            proposed = []
            with patch.object(physionet_recipe, "call") as call:
                physionet_recipe.students(self.work, exp, version == 1, "cpu")
            for invocation in call.call_args_list:
                args = list(map(str, invocation.args))
                if "muwave.train" not in args:
                    continue

                models = options(args, "--models", STUDENTS)
                grid = itertools.product(
                    models,
                    options(args, "--pos", ("none", "mlp", "reve")),
                    map(float, options(args, "--alpha", (0, 0.5, 1))),
                    map(int, options(args, "--seeds", (0, 1, 2))),
                )
                proposed.extend(config for config in grid if config[1] in pos_modes(config[0]))
            self.assertEqual(len(proposed), len(archived))
            self.assertEqual(set(proposed), archived)

    def test_teacher_key_alignment_duplicate_and_mismatched_labels(self):
        p = self.work / "targets.npz"
        keys = ["b", "a"]
        probs = np.eye(4)[[1, 0]]
        np.savez(p, ids=keys, labels=[1, 0], probs=probs)
        np.testing.assert_array_equal(build_dataset.read_teacher(p, ["a", "b"], np.array([0, 1])), probs[::-1])
        with self.assertRaisesRegex(ValueError, "labels differ"):
            build_dataset.read_teacher(p, keys, np.array([0, 1]))
        np.savez(p, ids=["a", "a"], labels=[1, 0], probs=probs)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            build_dataset.read_teacher(p, keys, np.array([1, 0]))

    @unittest.skipUnless(importlib.util.find_spec("mne") and importlib.util.find_spec("lmdb"), "Install the prep extra")
    def test_paired_cue_selection_handles_rest_next_cue_and_recording_boundary(self):
        import mne  # noqa: PLC0415 (prep extra)

        with patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path]):
            from prepare_paired_windows import trials  # noqa: PLC0415 (prep extra)

        recording = mne.io.RawArray(np.zeros((1, 4000)), mne.create_info(["C3"], 200, "eeg"), verbose=False)
        recording.set_annotations(
            mne.Annotations([1.0, 5.0, 8.0, 10.0, 15.5, 18.0], [0.0] * 6, ["T1", "T0", "T1", "T2", "T1", "T2"])
        )
        events = list(trials(recording, "04", "S001", "train"))
        self.assertEqual(
            [r["status"] for r in events], ["paired", "next_cue_in_window", "paired", "end_before_5s", "end_before_4s"]
        )
        self.assertEqual(events[0]["key"], "S001R04-0")
        self.assertEqual(events[0]["next_rest_sample"], 1000)
        self.assertEqual([r["label"] for r in events], [0, 0, 1, 0, 1])

    @unittest.skipUnless(importlib.util.find_spec("lmdb"), "Install the prep extra for the real LMDB fixture")
    def test_lmdb_through_verified_crossfit_and_packaging_after_relocation(self):
        import lmdb  # noqa: PLC0415 (prep extra)

        from scripts import audit_physionet  # noqa: PLC0415 (prep extra)

        db = self.work / "db"
        db.mkdir()
        cohort = {}
        splits = {}
        labels = np.arange(4)
        with lmdb.open(str(db), map_size=4 << 20) as env, env.begin(write=True) as txn:
            for i, name in enumerate(("train", "val", "test"), 1):
                subject = f"S{i:03d}"
                keys = [f"{subject}R04-{j}" for j in labels]
                splits[name] = keys
                for key, label in zip(keys, labels, strict=True):
                    sample = np.full((64, 600), label, dtype=np.float32)
                    txn.put(key.encode(), pickle.dumps({"sample": sample, "label": label}))
                digest = hashlib.sha256("".join(f"{k} {j}\n" for k, j in zip(keys, labels, strict=True)).encode())
                cohort[name] = {"trials": 4, "subjects": [subject], "trial_label_sha256": digest.hexdigest()}
            txn.put(b"__keys__", pickle.dumps(splits))
        (db / "window.json").write_text('{"start_sample":200,"stop_sample":800,"sfreq":200}')
        audit_physionet.audit(db, cohort)
        fingerprint = dataset_fingerprint(db)
        teachers = self.work / "teachers"
        for seed in range(3):
            run = teachers / f"seed{seed}"
            out = run / "soft_labels"
            out.mkdir(parents=True)
            (run / "dataset.sha256").write_text(fingerprint)
            manifest = {
                "status": "finished",
                "seed": seed,
                "n_train_groups": 70,
                "source_dataset": {"path": "/previous/host"},
                "cross_fitting": {"n_folds": 5, "group_by": "subject"},
                "outputs": {"soft_labels": "soft_labels"},
            }
            (run / "manifest.json").write_text(json.dumps(manifest))
            for split, filename in build_dataset.TEACHER_FILES.items():
                np.savez(out / filename, ids=splits[split][::-1], labels=labels[::-1], probs=np.eye(4)[labels[::-1]])
        relocated = self.work / "relocated"
        db.rename(relocated)
        result = self.work / "student"
        with patch.object(
            sys,
            "argv",
            ["build", "--lmdb", str(relocated), "--cross-fitting-runs", str(teachers), "--out", str(result)],
        ):
            build_dataset.main()
        with np.load(result / "test.npz") as z:
            self.assertEqual(z["x"].shape, (4, 64, 600))
            np.testing.assert_array_equal(z["teacher"], np.eye(4))
        self.assertEqual(json.loads((result / "teacher_references.json").read_text()), {"15-teacher ensemble": 1.0})
        (teachers / "seed1/dataset.sha256").write_text("wrong")
        with self.assertRaises(ValueError):
            build_dataset.cross_fitted_labels(teachers, relocated)

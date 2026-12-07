"""Compatibility and resume checks for local datasets and the public training recipes."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from muwave.models.students import build_student
from muwave.summarize import collect, validate_experiment
from scripts import paired_provenance, physionet_recipe


ROOT = Path(__file__).resolve().parents[1]


class ProtocolResumeTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)

    def test_preparing_equivalent_legacy_dataset_installs_derived_metadata(self):
        dataset = self.work / "dataset"
        dataset.mkdir()
        for split in ("train", "val", "test"):
            (dataset / f"{split}.npz").write_bytes(split.encode())
        (dataset / "README.md").write_text("Local notes")
        window = {"start_sample": 0, "stop_sample": 800, "sfreq": 200}
        references = {"15-teacher ensemble": 0.63}

        def build(*args):
            output = args[-1]
            output.mkdir()
            for path in dataset.glob("*.npz"):
                (output / path.name).write_bytes(path.read_bytes())
            (output / "window.json").write_text(json.dumps(window))
            (output / "teacher_references.json").write_text(json.dumps(references))

        original_inode = (dataset / "test.npz").stat().st_ino
        with patch.object(physionet_recipe, "call", side_effect=build):
            physionet_recipe.package_dataset(self.work, dataset, "--teachers", self.work)
        self.assertEqual((dataset / "README.md").read_text(), "Local notes")
        self.assertEqual((dataset / "test.npz").stat().st_ino, original_inode)
        self.assertEqual(json.loads((dataset / "window.json").read_text()), window)
        self.assertEqual(json.loads((dataset / "teacher_references.json").read_text()), references)

    def test_paired_pipeline_preserves_old_metadata_on_protocol_or_data_change(self):
        data, out, source = (self.work / name for name in ("data", "out", "source"))
        for path in (data, out, source):
            path.mkdir()
        for name in ("trials.csv", "counts.json", "SHA256SUMS"):
            (data / name).write_bytes(name.encode())
        for name in paired_provenance.PROTOCOL_FILES:
            path = source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(name.encode())
        paired_provenance.verify(data, out)
        (out / "0s4s").mkdir()
        with self.assertRaisesRegex(ValueError, "no verified training protocol"):
            paired_provenance.verify(data, out, "revision1", source)
        (out / "0s4s").rmdir()
        paired_provenance.verify(data, out, "revision1", source)
        (out / "0s4s").mkdir()
        paired_provenance.verify(data, out, "revision1", source)
        protocol = (out / "protocol.json").read_bytes()
        with self.assertRaisesRegex(ValueError, "protocol changed"):
            paired_provenance.verify(data, out, "revision2", source)
        (source / "scripts/eval_paired_reve.py").write_text("updated")
        with self.assertRaisesRegex(ValueError, "protocol changed"):
            paired_provenance.verify(data, out, "revision1", source)
        (data / "SHA256SUMS").write_text("different dataset")
        with self.assertRaisesRegex(ValueError, "inputs or training protocol changed"):
            paired_provenance.verify(data, out)
        self.assertEqual((out / "protocol.json").read_bytes(), protocol)
        self.assertEqual((out / "reve_revision.txt").read_text(), "revision1\n")
        self.assertEqual((out / "SHA256SUMS").read_text(), "SHA256SUMS")

    def test_mixed_study_inputs_fail_before_training_and_before_summarizing(self):
        first = self.work / "eegnet-4k_pos-mlp_hard" / "seed0"
        first.mkdir(parents=True)
        (first / "metrics.json").write_text("{}")
        config = {"dataset_sha256": "dataset-1", "model": "eegnet-4k", "lr": 0.001, "seed": 0}
        (first / "config.json").write_text(json.dumps(config))
        validate_experiment(self.work, config | {"model": "eegnet-17k", "seed": 1})
        for change in ({"dataset_sha256": "dataset-2"}, {"lr": 0.1}):
            with self.assertRaisesRegex(ValueError, "fresh --exp"):
                validate_experiment(self.work, config | change)
        validate_experiment(self.work, config | {"dataset_sha256": "replacement"}, replacing=first)
        second = first.with_name("seed1")
        second.mkdir()
        (second / "config.json").write_text(json.dumps(config | {"dataset_sha256": "another"}))
        (second / "metrics.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "dataset_sha256"):
            collect(self.work)

    def test_metrics_only_legacy_export_can_be_summarized(self):
        metrics = {
            "model": "eegnet-4k", "pos": "mlp", "alpha": 0.0, "target": "hard", "n_params": 4000,
            "train": {"acc": 0.75}, "val": {"balanced_acc": 0.5}, "temperature": 1.0, "best_epoch": 0,
        }
        for seed, accuracy in enumerate((0.25, 0.75)):
            path = self.work / "eegnet-4k_pos-mlp_hard" / f"seed{seed}"
            path.mkdir(parents=True)
            (path / "metrics.json").write_text(json.dumps(metrics | {"test": {"balanced_acc": accuracy, "nll": 1.0}}))
        [row] = collect(self.work)
        self.assertEqual((row["n_seeds"], row["test_balanced_acc_mean"]), (2, 0.5))
        with self.assertRaisesRegex(ValueError, "dataset_sha256"):
            validate_experiment(self.work, {"dataset_sha256": "new-dataset"})

    def test_few_shot_detects_replaced_weights_or_data_before_reusing_participants(self):
        with patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path]):
            import eval_few_shot  # noqa: PLC0415

        torch.manual_seed(7)
        weights = build_student("eegnet-4k", "mlp")
        run = self.work / "student/seed0"
        run.mkdir(parents=True)
        (run / "config.json").write_text(json.dumps({"model": "eegnet-4k", "pos": "mlp", "n_times": 800}))
        checkpoint = run / "model_best.pt"
        torch.save(weights.state_dict(), checkpoint)
        dataset = self.work / "data"
        dataset.mkdir()
        for subject, split in enumerate(("train", "val", "test"), 1):
            labels = np.tile(np.arange(4), 2)
            keys = [f"S{subject:03}R{session:02}-{i}" for session in (4, 8) for i in range(4)]
            np.savez(dataset / f"{split}.npz", x=np.zeros((8, 64, 800), dtype=np.float32), y=labels, keys=keys)
        args = SimpleNamespace(runs=[run], data=dataset, out=self.work / "scores", shots=1, draws=1,
                               reference_draws=1, seed=0, rates=[0.001], device="cpu", batch_size=4, threads=1)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        eval_few_shot.evaluate(args)
        with patch.object(eval_few_shot.one, "load_model", side_effect=AssertionError("should reuse scores")):
            eval_few_shot.evaluate(args)
        original = checkpoint.read_bytes()
        checkpoint.write_bytes(b"replaced")
        with self.assertRaisesRegex(ValueError, "unverified inputs"):
            eval_few_shot.evaluate(args)
        checkpoint.write_bytes(original)
        (dataset / "test.npz").write_bytes(b"replaced")
        with self.assertRaisesRegex(ValueError, "unverified inputs"):
            eval_few_shot.evaluate(args)

"""Offline release download, staging and Git exclusion checks."""

import csv
import hashlib
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from muwave import artifacts
from scripts.stage_hf_dataset import stage


ROOT = Path(__file__).resolve().parents[1]


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name) / "checkout"
        self.hub = Path(work.name) / "hub"
        self.files = {
            "data/physionet_mi/train.npz": b"training",
            "data/physionet_mi/val.npz": b"validation",
            "data/physionet_mi/test.npz": b"test",
            "data/physionet_mi/window.json": b'{"start_sample": 0, "stop_sample": 800, "sfreq": 200}\n',
            "docs/results/evaluation/model/test/predictions.npz": b"predictions",
        }
        manifest = self.root / artifacts.MANIFEST
        manifest.parent.mkdir(parents=True)
        with manifest.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("group", "path", "bytes", "sha256"))
            for name, content in self.files.items():
                group = "dataset" if name.startswith("data/") else "one-shot"
                writer.writerow((group, name, len(content), hashlib.sha256(content).hexdigest()))
                path = self.hub / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
        (manifest.parent / "dataset-card.md").write_text("# Test dataset")
        (manifest.parent / "figures").mkdir()
        (manifest.parent / "figures/class-distribution.png").write_bytes(b"test figure")

    def snapshot(self, repo, *, repo_type, revision, local_dir, allow_patterns):
        self.assertEqual((repo, repo_type, revision), ("owner/research", "dataset", "release-1"))
        for name in allow_patterns:
            dest = local_dir / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.is_file():
                shutil.copyfile(self.hub / name, dest)

    def download(self, group="dataset"):
        with patch.dict(sys.modules), patch.dict("os.environ"):
            client = Mock()
            sys.modules["huggingface_hub"] = client
            client.snapshot_download.side_effect = self.snapshot
            artifacts.download(self.root, "https://huggingface.co/datasets/owner/research/", group, "release-1")
            return client.snapshot_download.call_args

    def test_restore_partial_previous_install_and_both_groups(self):
        local = self.root / "data/physionet_mi"
        local.mkdir(parents=True)
        train = local / "train.npz"
        train.write_bytes(self.files["data/physionet_mi/train.npz"])
        inode = train.stat().st_ino
        request = self.download()
        self.assertCountEqual(request.kwargs["allow_patterns"], [
            "data/physionet_mi/val.npz", "data/physionet_mi/test.npz", "data/physionet_mi/window.json",
        ])
        self.assertEqual(train.stat().st_ino, inode)
        self.assertIsNone(self.download())
        self.download("one-shot")
        for name, content in self.files.items():
            self.assertEqual((self.root / name).read_bytes(), content)

    def test_conflict_detected_before_network_and_corrupt_download_before_install(self):
        local = self.root / "data/physionet_mi"
        local.mkdir(parents=True)
        test = local / "test.npz"
        test.write_bytes(b"oops")
        with patch.object(artifacts, "fetch_files") as client, self.assertRaisesRegex(ValueError, "SHA-256"):
            self.download()
        client.assert_not_called()
        self.assertEqual(test.read_bytes(), b"oops")
        test.unlink()
        (self.hub / "data/physionet_mi/test.npz").write_bytes(b"oops")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.download()
        self.assertEqual(list(local.iterdir()), [])
        self.assertFalse((self.root / ".cache/muwave-download/data/physionet_mi/test.npz").exists())
        (self.hub / "data/physionet_mi/test.npz").write_bytes(b"test")
        self.download()

    def test_owner_stage_uses_manifest_and_preserves_legacy_dataset(self):
        self.download()
        self.download("one-shot")
        old_window = self.root / "data/physionet_mi/window.json"
        old_window.unlink()
        (self.root / "data/secret.pt").write_bytes(b"local only")
        out = self.root / "build/hf-dataset"
        stage(self.root, out)
        self.assertEqual({p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()},
                         {*self.files, "README.md", "figures/class-distribution.png"})
        self.assertEqual((out / "figures/class-distribution.png").read_bytes(), b"test figure")
        self.assertFalse(old_window.exists())
        window = "data/physionet_mi/window.json"
        self.assertEqual((out / window).read_bytes(), self.files[window])
        with self.assertRaisesRegex(ValueError, "already exists"):
            stage(self.root, out)

    def test_release_arrays_and_weights_are_excluded_from_git(self):
        tracked = subprocess.check_output(["git", "ls-files", "*.npz", "*.pt", "*.pth", "*.safetensors"], cwd=ROOT)
        self.assertEqual(tracked, b"")
        for suffix in ("npz", "npy", "pt", "pth", "safetensors", "edf", "mdb"):
            subprocess.run(["git", "check-ignore", "-q", f"example.{suffix}"], cwd=ROOT, check=True)

    def test_rejects_non_hub_urls(self):
        for value in ("https://example.com/datasets/owner/repo", "owner/../../repo", "/datasets/owner/repo"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                artifacts.repository_id(value)

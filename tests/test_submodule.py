"""Exercise recursive clone and pull on a local-only publication fixture."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODULE = "reve_eeg"


def git(directory, *args):
    env = {
        **os.environ,
        "GIT_ALLOW_PROTOCOL": "file",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_TERMINAL_PROMPT": "0",
    }
    return subprocess.check_output(["git", "-C", directory, *args], env=env, text=True).strip()


def fixture_revision(parent, submodule_revision, *parents):
    git(parent, "update-index", "--add", "--cacheinfo", f"160000,{submodule_revision},{MODULE}")
    tree = git(parent, "write-tree")
    commit = git(
        parent, "-c", "user.name=MuWave Test", "-c", "user.email=test@example.invalid",
        "commit-tree", tree, *parents, "-m", "Record submodule test fixture",
    )
    git(parent, "update-ref", "HEAD", commit)
    return commit


class ReveSubmoduleTests(unittest.TestCase):
    def setUp(self):
        self.module_url = git(ROOT, "config", "-f", ".gitmodules", "--get", f"submodule.{MODULE}.url")
        entry = git(ROOT, "ls-files", "--stage", "--", MODULE).split()
        self.assertEqual(len(entry), 4, "Expected one indexed REVE gitlink")
        mode, self.revision, stage, path = entry
        self.assertEqual((mode, stage, path), ("160000", "0", MODULE))

    def test_registration(self):
        self.assertEqual(git(ROOT, "config", "-f", ".gitmodules", "--get", f"submodule.{MODULE}.path"), MODULE)
        self.assertTrue(self.module_url.startswith("https://"), "The public clone needs a portable submodule URL")

    def test_recursive_clone_and_pull_at_indexed_revision(self):
        source = ROOT / MODULE
        if not (source / ".git").exists():
            self.skipTest("Initialize reve_eeg to run the offline recursive clone test")
        revisions = git(source, "rev-list", "--max-count=2", "--first-parent", self.revision).splitlines()
        if len(revisions) < 2:
            self.skipTest("Updating between two REVE revisions requires a checkout with history")
        current, previous = revisions
        rewrite = f"url.{source.as_uri()}.insteadOf={self.module_url}"
        with tempfile.TemporaryDirectory() as work:
            # Build a disposable parent from just the published metadata, including a proposed gitlink
            # that may still be staged. All fixture objects and refs stay under the temporary directory.
            parent = Path(work) / "parent"
            parent.mkdir()
            git(parent, "init", "--quiet")
            (parent / ".gitmodules").write_bytes((ROOT / ".gitmodules").read_bytes())
            git(parent, "add", ".gitmodules")
            first = fixture_revision(parent, previous)

            clone = Path(work) / "clone"
            git(
                parent, "-c", rewrite,
                "clone", "--quiet", "--recurse-submodules", str(parent), str(clone),
            )
            self.assertEqual(git(clone / MODULE, "rev-parse", "HEAD"), previous)
            fixture_revision(parent, current, "-p", first)
            git(clone, "-c", rewrite, "pull", "--quiet", "--ff-only", "--recurse-submodules")
            self.assertEqual(git(clone / MODULE, "rev-parse", "HEAD"), current)
            self.assertTrue((clone / MODULE / "src/dt_cross_fitting.py").is_file())
            self.assertTrue((clone / MODULE / "uv.lock").is_file())
            self.assertEqual(git(clone, "status", "--porcelain"), "")

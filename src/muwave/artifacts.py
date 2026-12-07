"""Restore the research artifacts listed in the checkout from a Hugging Face dataset."""

import csv
import hashlib
import os
import re
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile

from filelock import FileLock


GROUPS = ("dataset", "one-shot")
MANIFEST = Path("docs/artifacts/files.csv")


def repository_id(value):
    """Accept an owner/name ID or its dataset landing page."""
    name = value.removeprefix("https://huggingface.co/datasets/").rstrip("/")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", name, flags=re.ASCII) or ".." in name:
        raise ValueError("Supply OWNER/DATASET or https://huggingface.co/datasets/OWNER/DATASET")
    return name


def read_files(root, group):
    with (root / MANIFEST).open(newline="") as stream:
        return {Path(row["path"]): (int(row["bytes"]), row["sha256"])
                for row in csv.DictReader(stream) if row["group"] == group}


def verify_file(path, size, checksum):
    if not path.is_file() or path.stat().st_size != size:
        raise ValueError(f"{path}: expected a {size}-byte release file")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != checksum:
            raise ValueError(f"{path}: SHA-256 differs from the release manifest")


def fetch_files(repo_id, revision, cache, paths):
    # Import the optional client after setting its default cache locations.
    os.environ.setdefault("HF_HOME", str((cache.parent / "huggingface").resolve()))
    try:
        from huggingface_hub import snapshot_download  # noqa: PLC0415
    except ImportError as error:
        raise ValueError("Install the Hub client with 'uv sync --locked --extra hub'") from error
    try:
        snapshot_download(repo_id, repo_type="dataset", revision=revision, local_dir=cache,
                          allow_patterns=[path.as_posix() for path in paths])
    except Exception as error:
        raise ValueError(f"Hub download of {repo_id} failed ({type(error).__name__}). "
                         "Check access, revision and connection, then rerun the same command.") from error


def install_file(source, target):
    """Install verified bytes exclusively, including when data lives on a separate filesystem."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.stat().st_dev == target.parent.stat().st_dev:
        os.link(source, target)
    else:
        with NamedTemporaryFile(dir=target.parent, delete_on_close=False) as temp:
            temp.close()
            shutil.copyfile(source, temp.name)
            os.link(temp.name, target)
    source.unlink()


def download(root, repository, group, revision=None):
    repo_id = repository_id(repository)
    files = read_files(root, group)
    cache = root / ".cache/muwave-download"
    cache.mkdir(parents=True, exist_ok=True)
    with FileLock(cache / ".install.lock"):
        missing = []
        for path, expected in files.items():
            dest = root / path
            if dest.exists() or dest.is_symlink():
                verify_file(dest, *expected)
            else:
                missing.append(path)
        if missing:
            fetch_files(repo_id, revision, cache, missing)
            for path in missing:
                staged = cache / path
                try:
                    verify_file(staged, *files[path])
                except ValueError:
                    # The Hub's local metadata can describe even a damaged cached file as current.
                    if staged.is_file():
                        staged.unlink()
                    raise
            for path in missing:
                install_file(cache / path, root / path)
    print(f"{group}: verified {len(files)} release files, installed {len(missing)}.")

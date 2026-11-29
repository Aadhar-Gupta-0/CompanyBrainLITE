"""Save parsed passages to disk so files are not re-read on every start.

Reading 50 PDFs can take several seconds; searching takes milliseconds. The
cache stores the passage table together with a *fingerprint* of the folder:
the name, size and modification time of every file. If any file is added,
removed or edited, the fingerprint changes and the folder is re-indexed.
"""

import hashlib
import json
from pathlib import Path

import pandas as pd

from brainlite.loaders import LoadReport, discover_files


# Increase when the way passages are built changes, so old caches are ignored.
CACHE_FORMAT_VERSION = 3


def folder_fingerprint(folder):
    """Return a short hash describing the current state of a folder.

    The hash covers the relative path, size and modification time of every
    supported file, so it changes whenever the collection changes.
    """
    root = Path(folder)
    digest = hashlib.sha1()
    for path in discover_files(root):
        stats = path.stat()
        line = f"{path.relative_to(root).as_posix()}|{stats.st_size}|" \
               f"{int(stats.st_mtime)}\n"
        digest.update(line.encode("utf-8"))
    return digest.hexdigest()[:16]


class PassageCache:
    """Read and write cached passage tables inside one cache directory."""

    def __init__(self, cache_dir):
        """Remember the cache directory (it is created on first save)."""
        self.cache_dir = Path(cache_dir)

    def _paths(self, folder, signature):
        """Return the (table, metadata) file paths for a folder + settings."""
        folder_key = hashlib.sha1(
            str(Path(folder).resolve()).lower().encode("utf-8")).hexdigest()
        stem = self.cache_dir / (f"{folder_key[:12]}-v{CACHE_FORMAT_VERSION}"
                                 f"-{signature}")
        return stem.with_suffix(".pkl"), stem.with_suffix(".json")

    def load(self, folder, signature):
        """Return ``(passages, report)`` if a fresh cache exists, else None."""
        table_path, meta_path = self._paths(folder, signature)
        if not (table_path.exists() and meta_path.exists()):
            return None
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("fingerprint") != folder_fingerprint(folder):
            return None
        report = LoadReport(meta["loaded"], meta["skipped"])
        return pd.read_pickle(table_path), report

    def save(self, folder, signature, passages, report):
        """Write the passage table and its metadata to the cache."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        table_path, meta_path = self._paths(folder, signature)
        passages.to_pickle(table_path)
        meta = {"folder": str(Path(folder).resolve()),
                "fingerprint": folder_fingerprint(folder),
                "loaded": report.loaded, "skipped": report.skipped}
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def clear(self):
        """Delete every cached file; return how many were removed."""
        removed = 0
        for path in self.cache_dir.glob("*-v*-c*-o*.*"):
            path.unlink()
            removed += 1
        return removed

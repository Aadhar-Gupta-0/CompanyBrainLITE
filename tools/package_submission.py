"""Build the submission ZIP and prove it works on its own.

The course asks to unpack the ZIP somewhere else and check that the program
still runs ("Really do this!"). This script does exactly that:

1. ``git archive`` packs every committed file (so caches and other local
   files can never end up in the ZIP) into ``dist/CompanyBrainLite.zip``;
2. the ZIP is unpacked into a fresh temporary folder;
3. the test suite and a command-line search run inside that folder.

Usage (commit your work first)::

    python tools/package_submission.py
"""

import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ZIP_PATH = PROJECT_ROOT / "dist" / "CompanyBrainLite.zip"
PREFIX = "CompanyBrainLite/"


def build_zip():
    """Create the ZIP from the last commit and return its path."""
    ZIP_PATH.parent.mkdir(exist_ok=True)
    subprocess.run(["git", "archive", "--format=zip", f"--prefix={PREFIX}",
                    "-o", str(ZIP_PATH), "HEAD"], cwd=PROJECT_ROOT,
                   check=True)
    return ZIP_PATH


def warn_about_uncommitted_changes():
    """Print a warning when the working tree differs from the last commit."""
    status = subprocess.run(["git", "status", "--porcelain"],
                            cwd=PROJECT_ROOT, capture_output=True,
                            text=True, check=True).stdout
    if status.strip():
        print("WARNING: uncommitted changes are NOT in the ZIP:\n" + status)


def check_unpacked(zip_path):
    """Unpack the ZIP in a temp folder and run tests + a search there."""
    with tempfile.TemporaryDirectory() as temp_dir:
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(temp_dir)
        project = Path(temp_dir) / PREFIX
        commands = [
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
            [sys.executable, "-m", "brainlite", "search", "sample_docs",
             "How many vacation days do I get?", "-k", "1"],
        ]
        for command in commands:
            print("$", " ".join(command[1:]))
            result = subprocess.run(command, cwd=project, check=False)
            if result.returncode != 0:
                return result.returncode
    return 0


def main():
    """Build, verify and report."""
    warn_about_uncommitted_changes()
    zip_path = build_zip()
    with zipfile.ZipFile(zip_path) as archive:
        count = len(archive.namelist())
    size_kb = zip_path.stat().st_size / 1024
    print(f"Built {zip_path} ({count} entries, {size_kb:.0f} KB)")
    status = check_unpacked(zip_path)
    print("Unpacked ZIP works." if status == 0 else "Unpacked ZIP FAILED.")
    return status


if __name__ == "__main__":
    sys.exit(main())

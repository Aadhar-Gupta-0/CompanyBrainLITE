"""Shared pytest fixtures: the sample collection and a tiny temp folder."""

from pathlib import Path

import pytest

from brainlite import CompanyBrain, Settings


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DOCS = PROJECT_ROOT / "sample_docs"
SAMPLE_QUESTIONS = PROJECT_ROOT / "eval" / "sample_questions.csv"


@pytest.fixture(scope="session")
def sample_brain(tmp_path_factory):
    """The sample collection, indexed once for the whole test session."""
    cache_dir = tmp_path_factory.mktemp("cache")
    return CompanyBrain.open(SAMPLE_DOCS, Settings(cache_dir=cache_dir))


@pytest.fixture
def tiny_folder(tmp_path):
    """A folder with one Markdown file, one text file and one empty file."""
    (tmp_path / "notes.md").write_text(
        "# Coffee\nThe coffee machine is on the second floor.\n"
        "# Parking\nBikes can be parked behind the building.\n",
        encoding="utf-8")
    (tmp_path / "rules.txt").write_text(
        "Visitors must sign in at the reception. Badges are returned "
        "at the end of the day.", encoding="utf-8")
    (tmp_path / "empty.txt").write_text("", encoding="utf-8")
    return tmp_path

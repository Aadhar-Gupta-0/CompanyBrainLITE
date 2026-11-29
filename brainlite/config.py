"""Central configuration for Company Brain Lite.

All tunable numbers live in one dataclass so that the CLI, the Streamlit app
and the tests all share the same defaults, and so that an experiment (for
example trying a different passage size) only has to change one object.
"""

from dataclasses import dataclass, field, replace
from pathlib import Path


SUPPORTED_EXTENSIONS = (".pdf", ".txt", ".md", ".markdown")
DEFAULT_CLAUDE_MODEL = "claude-opus-5-5"


@dataclass(frozen=True)
class Settings:
    """Every setting that influences indexing, searching or answering.

    The object is frozen (immutable) so it can be used safely as part of a
    cache key: two equal ``Settings`` always produce the same index.

    Attributes:
        chunk_words: Target length of one passage, in words.
        overlap_words: How many words consecutive passages share, so that a
            sentence cut at a boundary still appears whole in one passage.
        bm25_k1: BM25 term-frequency saturation (1.2 is the textbook value).
        bm25_b: BM25 length normalisation strength (0 = none, 1 = full).
        rrf_k: Damping constant of Reciprocal Rank Fusion (60 in the paper).
        lsa_dimensions: Number of latent "topics" kept by the LSA ranker.
        ranker_weights: Weight of each ranking inside the fusion. TF-IDF and
            LSA are both derived from the same TF-IDF matrix, so together
            they get the same weight as BM25 (one "keyword" vote and one
            "vector" vote).
        candidate_pool: How many results each ranker hands to the fusion.
        cache_dir: Folder where parsed passages are stored between runs.
    """

    chunk_words: int = 120
    overlap_words: int = 30
    bm25_k1: float = 1.2
    bm25_b: float = 0.75
    rrf_k: int = 60
    lsa_dimensions: int = 120
    ranker_weights: dict = field(default_factory=lambda: {
        "bm25": 1.0, "tfidf": 0.5, "lsa": 0.5})
    candidate_pool: int = 50
    cache_dir: Path = Path(".brainlite_cache")

    def with_changes(self, **changes):
        """Return a copy of these settings with some fields replaced."""
        return replace(self, **changes)

    def index_signature(self):
        """Return a short string of the settings that change the index.

        Only the passage-splitting settings affect what is stored on disk,
        so only they are part of the cache signature.
        """
        return f"c{self.chunk_words}-o{self.overlap_words}"

    def __hash__(self):
        """Hash on the index signature (the dict field is not hashable)."""
        return hash((self.index_signature(), self.bm25_k1, self.bm25_b,
                     self.rrf_k, self.lsa_dimensions,
                     tuple(sorted(self.ranker_weights.items()))))

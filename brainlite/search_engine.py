"""The hybrid search engine: three rankers merged with RRF.

:class:`SearchEngine` owns the passage table and the three rankers. Its main
method, :meth:`SearchEngine.search`, returns a pandas DataFrame that the CLI
prints, the Streamlit app displays and the agent reads.
"""

import numpy as np
import pandas as pd

from brainlite.bm25 import BM25Index
from brainlite.config import Settings
from brainlite.fusion import (rank_lookup, ranking_from_scores,
                              reciprocal_rank_fusion)
from brainlite.text_utils import strip_question_phrases, tokenize
from brainlite.vector_rankers import LsaRanker, TfidfRanker, tokenize_passages


RANKER_NAMES = ("bm25", "tfidf", "lsa")
RESULT_COLUMNS = ["rank", "passage_id", "file_name", "page", "section",
                  "score", "bm25_rank", "tfidf_rank", "lsa_rank", "text"]


class SearchEngine:
    """Hybrid keyword + vector search over a table of passages."""

    def __init__(self, passages, settings=None):
        """Index the passages with BM25, TF-IDF and LSA.

        Args:
            passages: DataFrame produced by
                :func:`brainlite.chunker.build_passages`.
            settings: :class:`~brainlite.config.Settings` (defaults if None).
        """
        self.settings = settings or Settings()
        self.passages = passages.reset_index(drop=True)
        self.tokens = tokenize_passages(self.passages["text"].tolist())
        self.bm25 = BM25Index(self.tokens, self.settings.bm25_k1,
                              self.settings.bm25_b)
        self.tfidf = TfidfRanker(self.tokens)
        self.lsa = LsaRanker(self.tfidf, self.settings.lsa_dimensions)

    def __len__(self):
        """Return the number of indexed passages."""
        return len(self.passages)

    def ranker_scores(self, query_tokens):
        """Return ``{ranker name: score array}`` for a tokenised query."""
        return {"bm25": self.bm25.score(query_tokens),
                "tfidf": self.tfidf.score(query_tokens),
                "lsa": self.lsa.score(query_tokens)}

    def _allowed_mask(self, file_filter):
        """Return a boolean array of passages allowed by a file filter."""
        if not file_filter:
            return np.ones(len(self.passages), dtype=bool)
        return self.passages["file_name"].isin(file_filter).to_numpy()

    def rankings(self, query, rankers=RANKER_NAMES, file_filter=None):
        """Return each selected ranker's best-first list of row indices."""
        query_tokens = tokenize(strip_question_phrases(query))
        if not query_tokens or self.passages.empty:
            return {}
        allowed = self._allowed_mask(file_filter)
        scores = self.ranker_scores(query_tokens)
        pool = self.settings.candidate_pool
        return {name: ranking_from_scores(np.where(allowed, scores[name], 0),
                                          pool)
                for name in rankers if name in scores}

    def search(self, query, top_k=5, rankers=RANKER_NAMES,
               file_filter=None):
        """Find the passages that best answer ``query``.

        Args:
            query: Question or keywords in normal words.
            top_k: Number of results to return.
            rankers: Which of ``bm25``, ``tfidf`` and ``lsa`` to fuse.
            file_filter: Optional list of file names to search within.

        Returns:
            A DataFrame with the columns in :data:`RESULT_COLUMNS`, best
            first. ``score`` is the fused RRF score; ``*_rank`` columns show
            each ranker's own position (empty when it did not find it).
        """
        per_ranker = self.rankings(query, rankers, file_filter)
        fused = reciprocal_rank_fusion(per_ranker, self.settings.rrf_k,
                                       self.settings.ranker_weights)
        return self.results_table(fused[:top_k], per_ranker)

    def results_table(self, fused, per_ranker):
        """Build the result DataFrame for fused ``(row, score)`` pairs."""
        lookups = {name: rank_lookup(per_ranker.get(name, []))
                   for name in RANKER_NAMES}
        rows = []
        for position, (row_index, score) in enumerate(fused, start=1):
            passage = self.passages.iloc[row_index]
            row = {"rank": position, "score": round(score, 5)}
            for column in ("passage_id", "file_name", "page", "section",
                           "text"):
                row[column] = passage[column]
            for name in RANKER_NAMES:
                row[f"{name}_rank"] = lookups[name].get(row_index)
            rows.append(row)
        return pd.DataFrame(rows, columns=RESULT_COLUMNS)

    def passage_by_id(self, passage_id):
        """Return one passage row (a pandas Series) or ``None``."""
        matches = self.passages[self.passages["passage_id"] == passage_id]
        return None if matches.empty else matches.iloc[0]

    def row_indices(self, passage_ids):
        """Translate passage ids into row positions of the passage table."""
        id_to_row = {pid: row for row, pid in
                     enumerate(self.passages["passage_id"])}
        return [id_to_row[pid] for pid in passage_ids if pid in id_to_row]

    def term_weight(self, token):
        """Return the BM25 IDF of a token (0 if it is unknown)."""
        return self.bm25.idf.get(token, 0.0)

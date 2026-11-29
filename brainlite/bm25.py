"""Okapi BM25 keyword ranking, written from the formula.

For a query ``Q`` with terms ``q1..qn`` and a passage ``D``::

    score(D, Q) = sum over qi of
                  IDF(qi) * f(qi, D) * (k1 + 1)
                  / (f(qi, D) + k1 * (1 - b + b * |D| / avgdl))

    IDF(qi) = ln( (N - n(qi) + 0.5) / (n(qi) + 0.5) + 1 )

where ``f(qi, D)`` is how often the term occurs in the passage, ``|D|`` the
passage length in tokens, ``avgdl`` the average passage length, ``N`` the
number of passages and ``n(qi)`` the number of passages containing the term.

Intuition:

* rare words (high IDF) count more than common ones;
* repeating a word helps, but with diminishing returns (``k1``);
* long passages are penalised a little, because they contain many words by
  chance (``b``).

The index is an *inverted index*: for every term we store which passages
contain it and how often. Scoring a query then only touches the passages
that contain at least one query term instead of every passage.
"""

import math
from collections import Counter, defaultdict

import numpy as np


class BM25Index:
    """An inverted index that scores passages with Okapi BM25.

    Example:
        >>> index = BM25Index([["cat", "sat"], ["dog", "sat", "sat"]])
        >>> index.score(["dog"]).round(3).tolist()
        [0.0, 0.677]
    """

    def __init__(self, tokenized_passages, k1=1.2, b=0.75):
        """Build the index.

        Args:
            tokenized_passages: One list of tokens per passage.
            k1: Term-frequency saturation parameter.
            b: Length normalisation parameter between 0 and 1.
        """
        self.k1 = k1
        self.b = b
        self.passage_count = len(tokenized_passages)
        self.lengths = np.array([len(tokens) for tokens in tokenized_passages],
                                dtype=float)
        self.average_length = (self.lengths.mean()
                               if self.passage_count else 0.0)
        self.postings = self._build_postings(tokenized_passages)
        self.idf = {term: self._idf(len(posting))
                    for term, posting in self.postings.items()}

    @staticmethod
    def _build_postings(tokenized_passages):
        """Map each term to ``{passage_index: term_frequency}``."""
        postings = defaultdict(dict)
        for index, tokens in enumerate(tokenized_passages):
            for term, frequency in Counter(tokens).items():
                postings[term][index] = frequency
        return dict(postings)

    def _idf(self, document_frequency):
        """Return the (always positive) BM25 inverse document frequency."""
        numerator = self.passage_count - document_frequency + 0.5
        return math.log(numerator / (document_frequency + 0.5) + 1.0)

    def _length_factors(self):
        """Return ``k1 * (1 - b + b * |D| / avgdl)`` for every passage."""
        if self.average_length == 0:
            return np.full(self.passage_count, self.k1)
        relative_length = self.lengths / self.average_length
        return self.k1 * (1.0 - self.b + self.b * relative_length)

    def score(self, query_tokens):
        """Score every passage against the query.

        Duplicate query terms are counted once. Unknown terms add nothing.

        Returns:
            A numpy array with one BM25 score per passage (0 = no match).
        """
        scores = np.zeros(self.passage_count)
        length_factors = self._length_factors()
        for term in set(query_tokens):
            posting = self.postings.get(term)
            if not posting:
                continue
            indices = np.fromiter(posting.keys(), dtype=int)
            frequencies = np.fromiter(posting.values(), dtype=float)
            gain = frequencies * (self.k1 + 1)
            gain /= frequencies + length_factors[indices]
            scores[indices] += self.idf[term] * gain
        return scores

    def vocabulary_size(self):
        """Return how many distinct terms the index contains."""
        return len(self.postings)

    def document_frequency(self, term):
        """Return in how many passages ``term`` occurs."""
        return len(self.postings.get(term, {}))

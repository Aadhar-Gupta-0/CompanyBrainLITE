"""Vector-space rankers built on scikit-learn: TF-IDF and LSA.

* :class:`TfidfRanker` turns every passage into a TF-IDF vector and ranks by
  cosine similarity with the question. It rewards overall word overlap.
* :class:`LsaRanker` ("Latent Semantic Analysis") compresses those vectors
  with a truncated SVD. Words that often appear in the same passages end up
  close together, so a question about a "vehicle" can find a passage that
  only says "bike". This is a small, fully offline form of search by
  meaning: no model download is needed.
"""

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from brainlite.text_utils import tokenize


def identity_analyzer(tokens):
    """Return pre-tokenised input unchanged (used by the vectorizer)."""
    return tokens


class TfidfRanker:
    """Cosine similarity between TF-IDF vectors of question and passages."""

    def __init__(self, tokenized_passages):
        """Fit the TF-IDF vocabulary on already tokenised passages.

        ``sublinear_tf`` uses ``1 + log(tf)`` so that a word repeated ten
        times does not dominate a passage.
        """
        self.vectorizer = TfidfVectorizer(analyzer=identity_analyzer,
                                          sublinear_tf=True, norm="l2")
        self.matrix = self.vectorizer.fit_transform(tokenized_passages)

    def vectorize(self, query_tokens):
        """Return the (sparse, L2-normalised) TF-IDF vector of a query."""
        return self.vectorizer.transform([query_tokens])

    def score(self, query_tokens):
        """Return the cosine similarity of the query with every passage."""
        query_vector = self.vectorize(query_tokens)
        return (self.matrix @ query_vector.T).toarray().ravel()

    def top_terms(self, passage_indices, count=8):
        """Return the highest-weighted terms of some passages together.

        Used by the agent for query expansion ("pseudo-relevance feedback").
        """
        if len(passage_indices) == 0:
            return []
        weights = np.asarray(self.matrix[passage_indices].mean(axis=0))
        vocabulary = self.vectorizer.get_feature_names_out()
        best = np.argsort(weights.ravel())[::-1][:count]
        return [vocabulary[index] for index in best if weights[0, index] > 0]


class LsaRanker:
    """Latent Semantic Analysis on top of a fitted :class:`TfidfRanker`."""

    def __init__(self, tfidf_ranker, dimensions=120):
        """Compute the low-rank passage vectors.

        The number of dimensions is capped at half the number of passages:
        LSA only helps when it *compresses* the matrix (with nearly as many
        dimensions as passages it would just reproduce TF-IDF).
        """
        self.tfidf_ranker = tfidf_ranker
        rows, columns = tfidf_ranker.matrix.shape
        self.dimensions = max(1, min(dimensions, rows // 2, columns - 1))
        self.enabled = rows > 2 and columns > 2
        if self.enabled:
            self.svd = TruncatedSVD(n_components=self.dimensions,
                                    random_state=42)
            reduced = self.svd.fit_transform(tfidf_ranker.matrix)
            self.passage_vectors = normalize(reduced)

    def score(self, query_tokens):
        """Return the cosine similarity in the latent topic space."""
        if not self.enabled:
            return np.zeros(self.tfidf_ranker.matrix.shape[0])
        query_vector = self.tfidf_ranker.vectorize(query_tokens)
        if query_vector.nnz == 0:
            return np.zeros(self.passage_vectors.shape[0])
        reduced_query = normalize(self.svd.transform(query_vector))
        return self.passage_vectors @ reduced_query.ravel()


def tokenize_passages(texts):
    """Tokenise a sequence of passage texts with the shared tokenizer."""
    return [tokenize(text) for text in texts]

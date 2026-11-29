"""Tests for BM25 (checked by hand), the vector rankers and RRF."""

import math

import numpy as np
import pytest

from brainlite.bm25 import BM25Index
from brainlite.fusion import ranking_from_scores, reciprocal_rank_fusion
from brainlite.vector_rankers import LsaRanker, TfidfRanker


DOCS = [["cat", "sat"], ["dog", "sat", "sat"]]


def test_bm25_matches_hand_calculation():
    """Score of "dog" in document 2, worked out with the formula.

    N = 2, n(dog) = 1, so IDF = ln((2 - 1 + 0.5) / (1 + 0.5) + 1) = ln 2.
    |D| = 3, avgdl = 2.5, so K = 1.2 * (1 - 0.75 + 0.75 * 3 / 2.5) = 1.38.
    score = ln 2 * 1 * 2.2 / (1 + 1.38).
    """
    expected = math.log(2) * 2.2 / (1 + 1.38)
    scores = BM25Index(DOCS).score(["dog"])
    assert scores[0] == 0
    assert scores[1] == pytest.approx(expected)


def test_bm25_term_frequency_saturates():
    """Repeating a word helps, but less and less."""
    index = BM25Index([["a"], ["a", "a"], ["a"] * 8, ["b"] * 8])
    one, two, eight = index.score(["a"])[:3]
    assert one < two < eight
    assert (two - one) > (eight - two) / 6


def test_bm25_ignores_unknown_and_duplicate_query_terms():
    """Unknown words score nothing; a repeated query word counts once."""
    index = BM25Index(DOCS)
    assert not index.score(["unicorn"]).any()
    np.testing.assert_allclose(index.score(["dog", "dog"]),
                               index.score(["dog"]))


def test_bm25_idf_is_always_positive():
    """Even a word that occurs everywhere keeps a small positive IDF."""
    index = BM25Index(DOCS)
    assert index.idf["sat"] > 0
    assert index.document_frequency("sat") == 2


def test_tfidf_ranks_matching_document_first():
    """The document sharing the query words gets the highest cosine."""
    ranker = TfidfRanker([["red", "apple"], ["green", "pear"],
                          ["red", "car"]])
    scores = ranker.score(["green", "pear"])
    assert scores.argmax() == 1
    assert ranker.top_terms([1], 2) and set(ranker.top_terms([1], 2)) == \
        {"green", "pear"}


def test_lsa_handles_tiny_collections():
    """LSA switches itself off instead of crashing on 2 documents."""
    lsa = LsaRanker(TfidfRanker(DOCS))
    assert not lsa.score(["dog"]).any()


def test_rrf_rewards_items_ranked_by_several_lists():
    """Item 2 is high in both lists, so it wins the fusion."""
    fused = reciprocal_rank_fusion({"a": [1, 2], "b": [2, 3]}, k=1)
    assert [item for item, _ in fused] == [2, 1, 3]
    assert fused[0][1] == pytest.approx(1 / 3 + 1 / 2)


def test_rrf_weights_change_the_order():
    """A heavier ranker can overrule a lighter one."""
    fused = reciprocal_rank_fusion({"a": [1], "b": [2]},
                                   weights={"a": 1.0, "b": 2.0})
    assert fused[0][0] == 2


def test_ranking_from_scores_skips_zero_scores():
    """Passages that do not match at all never enter the fusion."""
    assert ranking_from_scores(np.array([0.0, 0.5, 0.2, 0.0])) == [1, 2]

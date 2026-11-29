"""Merge several rankings into one with Reciprocal Rank Fusion (RRF).

BM25 scores, cosine similarities and LSA similarities live on completely
different scales, so adding them up would be meaningless. RRF ignores the
raw scores and only looks at *positions*::

    RRF(d) = sum over rankers r of  weight_r / (k + rank_r(d))

where ``rank_r(d)`` is the 1-based position of passage ``d`` in ranker
``r``'s list. A passage ranked highly by several rankers collects the most
points. ``k`` (60 in the original paper by Cormack et al., 2009) stops the
very first position from dominating everything.
"""

import numpy as np


def ranking_from_scores(scores, limit=50, min_score=1e-9):
    """Turn a score array into a list of indices, best first.

    Only passages with a score above ``min_score`` are included, so a
    passage that shares no word with the question never enters the fusion.
    """
    candidates = np.flatnonzero(scores > min_score)
    order = candidates[np.argsort(-scores[candidates], kind="stable")]
    return order[:limit].tolist()


def reciprocal_rank_fusion(rankings, k=60, weights=None):
    """Fuse several best-first rankings into one.

    Args:
        rankings: Mapping ``ranker name -> list of item ids (best first)``.
        k: RRF damping constant.
        weights: Optional mapping ``ranker name -> weight`` (default 1.0).

    Returns:
        A list of ``(item_id, fused_score)`` tuples, best first. Ties are
        broken by the item id so the order is deterministic.

    Example:
        >>> reciprocal_rank_fusion({"a": [1, 2], "b": [2, 3]}, k=1)
        [(2, 0.8333333333333333), (1, 0.5), (3, 0.3333333333333333)]
    """
    weights = weights or {}
    fused = {}
    for name, ranking in rankings.items():
        weight = weights.get(name, 1.0)
        for position, item in enumerate(ranking, start=1):
            fused[item] = fused.get(item, 0.0) + weight / (k + position)
    return sorted(fused.items(), key=lambda pair: (-pair[1], pair[0]))


def rank_lookup(ranking):
    """Map each item to its 1-based position in a ranking."""
    return {item: position for position, item in enumerate(ranking, start=1)}

import math

import pytest

from raglab.metrics import ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank

RANKED = ["a", "b", "c", "d"]


def test_recall_at_k() -> None:
    assert recall_at_k(RANKED, {"a", "c"}, k=4) == 1.0
    assert recall_at_k(RANKED, {"a", "c"}, k=1) == 0.5
    assert recall_at_k(RANKED, set(), k=4) == 0.0


def test_precision_at_k() -> None:
    assert precision_at_k(RANKED, {"a"}, k=3) == pytest.approx(1 / 3)
    assert precision_at_k(RANKED, {"a"}, k=0) == 0.0


def test_reciprocal_rank() -> None:
    assert reciprocal_rank(RANKED, {"c"}) == pytest.approx(1 / 3)
    assert reciprocal_rank(RANKED, {"zzz"}) == 0.0


def test_ndcg_rewards_earlier_hits() -> None:
    first = ndcg_at_k(["a", "x"], {"a"}, k=2)
    third = ndcg_at_k(["x", "y", "a"], {"a"}, k=3)
    assert first == pytest.approx(1.0)
    assert third == pytest.approx(1.0 / math.log2(4))
    # The whole point of a ranking metric: a relevant doc found later must score strictly lower.
    assert third < first

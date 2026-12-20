import pytest

from src.evaluation import average_precision_at_k, ndcg_at_k, precision_at_k, recall_at_k


def test_precision_and_recall_metrics():
    recommended = [1, 2, 3, 4, 5]
    relevant = [2, 4, 6]

    assert precision_at_k(recommended, relevant, 5) == 0.4
    assert recall_at_k(recommended, relevant, 5) == pytest.approx(2 / 3)


def test_map_and_ndcg_metrics():
    recommended = [2, 3, 4, 5, 6]
    relevant = [2, 4, 6]

    # hits at ranks 1, 3, 5 -> AP = (1/1 + 2/3 + 3/5) / 3
    assert average_precision_at_k(recommended, relevant, 5) == pytest.approx((1 + 2 / 3 + 3 / 5) / 3)
    assert 0.0 < ndcg_at_k(recommended, relevant, 5) < 1.0
    assert ndcg_at_k([2, 4, 6], relevant, 3) == pytest.approx(1.0)

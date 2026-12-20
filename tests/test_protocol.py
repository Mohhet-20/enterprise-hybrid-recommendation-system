import numpy as np
import pandas as pd
import pytest
from conftest import CUTOFF, DAY
from scipy import sparse

from src.data import build_matrix, load_tags, select_catalog, temporal_split
from src.evaluation import bootstrap_ci, hit_rate_at_k, paired_bootstrap_difference, per_user_metrics
from src.experiment import ProtocolConfig, evaluate_recommendations, prepare_fold, recommend_users
from src.models import (
    EASE,
    ContentProfile,
    Hybrid,
    ItemKNN,
    Popularity,
    PureSVD,
    gram_matrix,
    item_feature_matrix,
    top_k,
    weight_grid,
)

CONFIG = ProtocolConfig(train_days=365, min_item_positives=1, min_train_positives=1, k_values=(5,))


def fold_for(synthetic):
    ratings, movies, tags = synthetic
    return prepare_fold(ratings, movies, tags, CUTOFF, CUTOFF + 365 * DAY, CONFIG)


def test_temporal_split_has_no_leakage(synthetic):
    ratings, _, _ = synthetic
    split = temporal_split(ratings, cutoff=CUTOFF, train_days=7)
    assert (split.train["timestamp"] < CUTOFF).all()
    assert (split.train["timestamp"] >= CUTOFF - 7 * DAY).all()
    assert (split.test["timestamp"] >= CUTOFF).all()
    assert len(split.train) + len(split.test) < len(ratings)  # ratings older than the window are dropped


def test_matrix_separates_seen_from_positive(synthetic):
    ratings, _, _ = synthetic
    train = ratings[ratings["timestamp"] < CUTOFF]
    catalog = select_catalog(train, 4.0, 1)
    assert 21 not in catalog  # never rated positively -> not recommendable
    data = build_matrix(train, list(catalog) + [21], 4.0)
    col21 = data.item_index[21]
    assert data.seen[:, col21].sum() == 40 and data.positives[:, col21].sum() == 0
    assert data.positives.sum() == 40 * 5


def test_load_tags_drops_missing_and_blank_values(tmp_path):
    path = tmp_path / "tags.csv"
    pd.DataFrame(
        {
            "userId": [1, 1, 1, 1],
            "movieId": [1, 1, None, 2],
            "tag": ["Classic ", None, "x", "  "],
            "timestamp": [1, 2, 3, 4],
        }
    ).to_csv(path, index=False)
    tags = load_tags(str(path))
    assert tags[["movieId", "tag"]].values.tolist() == [[1, "classic"]]


@pytest.mark.parametrize("model_cls", [ItemKNN, EASE, PureSVD, "content"])
def test_models_recommend_within_the_planted_cluster(synthetic, model_cls):
    fold = fold_for(synthetic)
    if model_cls == "content":
        model = ContentProfile(fold.item_features, fold.feature_names)
    elif model_cls is PureSVD:
        model = PureSVD(factors=2)
    elif model_cls is EASE:
        model = EASE(l2=20.0)  # lower values over-fit 40 users and give negative in-cluster weights
    else:
        model = model_cls()
    model.fit(fold.data, fold.gram)
    recs = recommend_users(model, fold, [1, 21], 5)
    assert set(recs[1]) <= set(range(1, 11))
    assert set(recs[21]) <= set(range(11, 21))
    for user in (1, 21):  # nothing already rated comes back
        assert not set(recs[user]) & set(synthetic[0].query("userId == @user and timestamp < @CUTOFF")["movieId"])


def test_ease_matches_per_column_ridge_regression():
    rng = np.random.default_rng(3)
    x = sparse.csr_matrix((rng.random((60, 8)) < 0.3).astype(np.float32))
    l2 = 2.0

    class D:
        positives = x
        n_items = 8

    b = EASE(l2=l2).fit(D, gram_matrix(x)).weights
    dense = x.toarray().astype(np.float64)
    for j in range(8):
        others = [c for c in range(8) if c != j]
        a = dense[:, others]
        direct = np.linalg.solve(a.T @ a + l2 * np.eye(7), a.T @ dense[:, j])
        np.testing.assert_allclose(b[others, j], direct, rtol=1e-4, atol=1e-5)
        assert b[j, j] == 0


def test_recency_popularity_prefers_recent_interactions():
    # item 0: 3 positives a year ago; item 1: 2 positives yesterday
    ts = np.array([0, 0, 0, 365, 365], dtype=np.float64) * DAY
    x = sparse.csr_matrix((np.ones(5, np.float32), ([0, 1, 2, 3, 4], [0, 0, 0, 1, 1])), shape=(5, 2))

    class D:
        positives = x
        positive_timestamps = ts  # aligned with x.data: row-major order

    assert Popularity().fit(D).item_scores.argmax() == 0
    assert Popularity(half_life_days=30).fit(D).item_scores.argmax() == 1


def test_top_k_orders_and_excludes():
    scores = np.array([[0.1, 0.9, 0.5, 0.7]], dtype=np.float32)
    exclude = sparse.csr_matrix(np.array([[0, 1, 0, 0]]))
    assert top_k(scores, 2, exclude=exclude).tolist() == [[3, 2]]


def test_weight_grid_covers_the_simplex():
    grid = list(weight_grid(["a", "b", "c"], 0.25))
    assert len(grid) == 15  # C(4 + 2, 2)
    assert all(abs(sum(w.values()) - 1) < 1e-9 for w in grid)


def test_evaluation_counts_heldout_hits(synthetic):
    """Regression: the old evaluation used training ratings as the relevant set while excluding them from the
    candidates, so every metric was 0 by construction. With held-out relevance a good model scores > 0."""
    fold = fold_for(synthetic)
    model = EASE(l2=20.0).fit(fold.data, fold.gram)
    summary, per_user = evaluate_recommendations(recommend_users(model, fold, fold.warm_users, 5), fold, [5])
    assert summary["precision@5"] == pytest.approx(1.0)  # the 5 unseen cluster items are exactly the held-out ones
    assert summary["recall@5"] == pytest.approx(1.0)
    assert len(per_user["ndcg@5"]) == 40


def test_relevant_items_outside_catalog_stay_in_the_denominator():
    m = per_user_metrics({1: [10, 11]}, {1: [10, 99]}, [2])
    assert m["recall@2"][0] == 0.5 and m["precision@2"][0] == 0.5
    assert hit_rate_at_k([3], [3], 1) == 1.0 and hit_rate_at_k([3], [4], 1) == 0.0


def test_content_features_ignore_tags_from_the_heldout_window(synthetic):
    _, movies, tags = synthetic
    _, names = item_feature_matrix(movies, tags, list(range(1, 21)), before=CUTOFF)
    assert "tag:explosions" in names and "tag:future-tag" not in names


def test_bootstrap_intervals():
    values = np.r_[np.zeros(50), np.ones(50)]
    ci = bootstrap_ci(values, n_resamples=500)
    assert ci["low"] < 0.5 < ci["high"]
    diff = paired_bootstrap_difference(values + 0.1, values, n_resamples=200)
    assert diff["mean"] == pytest.approx(0.1) and diff["p_not_better"] == 0.0


def test_hybrid_is_a_weighted_sum_of_standardised_scores(synthetic):
    fold = fold_for(synthetic)
    components = {"ease": EASE(l2=20.0), "pop": Popularity()}
    hybrid = Hybrid(components, {"ease": 0.7, "pop": 0.3}).fit(fold.data, fold.gram)
    rows = fold.data.positives[:3]
    parts = hybrid.component_scores(rows)
    np.testing.assert_allclose(hybrid.score(rows), 0.7 * parts["ease"] + 0.3 * parts["pop"], rtol=1e-6)
    with pytest.raises(ValueError):
        Hybrid(components, {"missing": 1.0})

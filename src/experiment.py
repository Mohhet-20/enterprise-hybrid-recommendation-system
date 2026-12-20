"""Offline evaluation protocol shared by the benchmark script and the tests.

A *fold* is one temporal split prepared for scoring: the training window's positive matrix over a catalog chosen
from the training window only, the held-out positives, and the users to evaluate. Users are evaluated on items they
had not rated before the cutoff; items they had rated (positive or not) are never recommended.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import sparse

from src.data import (
    InteractionMatrix,
    TemporalSplit,
    build_matrix,
    heldout_relevant,
    select_catalog,
    temporal_split,
)
from src.evaluation import beyond_accuracy, per_user_metrics
from src.models import Recommender, gram_matrix, item_feature_matrix, top_k


@dataclass(frozen=True)
class ProtocolConfig:
    train_days: int = 3 * 365
    validation_days: int = 182
    test_days: int = 182
    positive_threshold: float = 4.0
    min_item_positives: int = 20
    max_items: Optional[int] = None
    min_train_positives: int = 5
    max_eval_users: int = 5000
    seed: int = 42
    k_values: Sequence[int] = (10, 20)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["k_values"] = list(self.k_values)
        return d


@dataclass
class Fold:
    split: TemporalSplit
    data: InteractionMatrix
    relevant: Dict[int, np.ndarray]
    warm_users: List[int]
    cold_users: List[int]
    item_features: sparse.csr_matrix
    feature_names: List[str]
    item_genres: Dict[int, frozenset]
    gram: Optional[np.ndarray] = None
    timings: Dict[str, float] = field(default_factory=dict)

    def describe(self) -> dict:
        d = self.split.describe()
        d.update(
            catalog_items=int(self.data.n_items),
            train_users=int(self.data.n_users),
            train_positives=int(self.data.positives.nnz),
            heldout_users_with_positives=len(self.relevant),
            evaluated_warm_users=len(self.warm_users),
            cold_users=len(self.cold_users),
            heldout_positives_in_catalog_share=_in_catalog_share(self.relevant, self.data.item_index),
        )
        return d


def _in_catalog_share(relevant: Dict[int, np.ndarray], item_index: dict) -> float:
    total = sum(len(v) for v in relevant.values())
    inside = sum(int(np.isin(v, list(item_index)).sum()) for v in relevant.values()) if total else 0
    return inside / total if total else 0.0


def prepare_fold(
    ratings: pd.DataFrame,
    movies: pd.DataFrame,
    tags: pd.DataFrame,
    cutoff: int,
    end: int,
    config: ProtocolConfig,
    with_gram: bool = True,
) -> Fold:
    started = time.perf_counter()
    split = temporal_split(ratings, cutoff=cutoff, end=end, train_days=config.train_days)
    catalog = select_catalog(split.train, config.positive_threshold, config.min_item_positives, config.max_items)
    data = build_matrix(split.train, catalog, config.positive_threshold)
    relevant = heldout_relevant(split.test, config.positive_threshold)

    train_positive_counts = np.asarray(data.positives.sum(axis=1)).ravel()
    warm, cold = [], []
    for user in sorted(relevant):
        row = data.user_index.get(user)
        if row is None:
            cold.append(user)
        elif train_positive_counts[row] >= config.min_train_positives:
            warm.append(user)
    rng = np.random.default_rng(config.seed)
    if len(warm) > config.max_eval_users:
        warm = sorted(rng.choice(warm, size=config.max_eval_users, replace=False).tolist())

    features, names = item_feature_matrix(movies, tags, catalog, before=cutoff)
    genres = movies.set_index("movieId")["genres"]
    item_genres = {
        int(i): frozenset(g for g in str(genres.get(i, "")).split("|") if g and g != "(no genres listed)")
        for i in catalog
    }
    fold = Fold(split, data, relevant, warm, cold, features, names, item_genres)
    fold.timings["prepare_s"] = time.perf_counter() - started
    if with_gram:
        t = time.perf_counter()
        fold.gram = gram_matrix(data.positives)
        fold.timings["gram_s"] = time.perf_counter() - t
    return fold


def user_rows(fold: Fold, users: Sequence[int]) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    idx = [fold.data.user_index[u] for u in users]
    return fold.data.positives[idx], fold.data.seen[idx]


def recommend_users(
    model: Recommender, fold: Fold, users: Sequence[int], k: int, batch_size: int = 1000
) -> Dict[int, np.ndarray]:
    """userId -> top-k movieIds (best first), excluding items the user rated in the training window."""
    out: Dict[int, np.ndarray] = {}
    for start in range(0, len(users), batch_size):
        batch = list(users[start : start + batch_size])
        rows, seen = user_rows(fold, batch)
        cols = top_k(model.score(rows), k, exclude=seen)
        items = fold.data.item_ids[cols]
        out.update({u: items[i] for i, u in enumerate(batch)})
    return out


def evaluate_recommendations(
    recs: Dict[int, np.ndarray], fold: Fold, k_values: Sequence[int]
) -> tuple[Dict[str, float], Dict[str, np.ndarray]]:
    relevant = {u: fold.relevant[u] for u in recs}
    per_user = per_user_metrics(recs, relevant, k_values)
    summary = {name: float(values.mean()) for name, values in per_user.items()}
    counts = np.asarray(fold.data.positives.sum(axis=0)).ravel().tolist()
    popularity = dict(zip(fold.data.item_ids.tolist(), counts, strict=True))
    for k in k_values:
        summary.update(beyond_accuracy(recs, k, fold.data.n_items, popularity, fold.item_genres))
    return summary, per_user

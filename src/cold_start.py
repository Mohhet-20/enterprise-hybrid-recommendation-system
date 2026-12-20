"""Item cold start: ranking titles the collaborative models cannot recommend.

The collaborative models can only recommend catalog items (at least ``min_item_positives`` positives in the
training window). This module evaluates what is left for everything else: new releases and rarely rated older
titles alike. The candidate pool is ranked for each warm user by

* ``content``: cosine similarity between the user's liked catalog items and the new item, in one TF-IDF space of
  genres and tags (tags applied before the cutoff only);
* ``newest``: release year from the title, newest first (metadata known at the cutoff, the same for every user);
* ``random``: a uniformly random order (the floor);
* ``blend``: per-user z-scores of content and newest, mixed with a weight chosen on the validation fold.

Availability is taken from the evaluation window: the pool is every non-catalog item that someone rated in it.
That uses future information about which titles exist, but the same pool is given to every method, so the
comparison between methods stays fair; the absolute numbers are optimistic for that reason.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
from scipy import sparse

from src.models import item_feature_matrix, standardise_rows

_YEAR = re.compile(r"\((\d{4})(?:[-–]\d{0,4})?\)\s*$")


def release_years(movies: pd.DataFrame, item_ids: Sequence[int]) -> np.ndarray:
    """Year from titles such as "Toy Story (1995)"; NaN when the title carries no year."""
    titles = movies.set_index("movieId")["title"]
    out = np.full(len(item_ids), np.nan)
    for i, item in enumerate(item_ids):
        match = _YEAR.search(str(titles.get(item, "")))
        if match:
            out[i] = float(match.group(1))
    return out


def cold_item_pool(test: pd.DataFrame, catalog: Sequence[int]) -> np.ndarray:
    """Non-catalog items that anyone rated in the evaluation window, sorted."""
    rated = pd.unique(test["movieId"].to_numpy(dtype=np.int64))
    return np.sort(np.setdiff1d(rated, np.asarray(catalog, dtype=np.int64)))


@dataclass
class ColdStartTask:
    pool: np.ndarray  # candidate movieIds
    users: List[int]  # warm users with at least one relevant pool item
    relevant: Dict[int, np.ndarray]  # userId -> relevant pool movieIds
    excluded: Dict[int, np.ndarray]  # userId -> pool columns the user already rated in training
    years: np.ndarray  # release year per pool item (NaN if unknown)
    catalog_features: sparse.csr_matrix
    pool_features: sparse.csr_matrix


def build_task(
    fold,
    movies: pd.DataFrame,
    tags: pd.DataFrame,
    positive_threshold: float = 4.0,
) -> ColdStartTask:
    """Pool, users and features for one fold produced by ``src.experiment.prepare_fold``."""
    catalog = fold.data.item_ids
    pool = cold_item_pool(fold.split.test, catalog)
    pool_set = set(pool.tolist())
    column = {int(item): c for c, item in enumerate(pool.tolist())}

    relevant: Dict[int, np.ndarray] = {}
    for user in fold.warm_users:
        items = [int(i) for i in fold.relevant.get(user, ()) if int(i) in pool_set]
        if items:
            relevant[user] = np.asarray(sorted(set(items)), dtype=np.int64)
    users = sorted(relevant)

    train = fold.split.train
    seen = train[train["movieId"].isin(pool_set) & train["userId"].isin(relevant)]
    excluded = {
        int(u): np.asarray(sorted({column[int(i)] for i in g}), dtype=np.int64)
        for u, g in seen.groupby("userId")["movieId"]
    }

    ids = np.concatenate([catalog, pool])
    features, _ = item_feature_matrix(movies, tags, ids, before=fold.split.cutoff)
    return ColdStartTask(
        pool=pool,
        users=users,
        relevant=relevant,
        excluded=excluded,
        years=release_years(movies, pool),
        catalog_features=features[: len(catalog)],
        pool_features=features[len(catalog) :],
    )


def content_scores(task: ColdStartTask, liked_rows: sparse.csr_matrix) -> np.ndarray:
    """Cosine similarity of each user's profile (sum of liked catalog items' TF-IDF vectors) to each pool item."""
    profile = (liked_rows @ task.catalog_features).tocsr()
    norms = np.sqrt(np.asarray(profile.multiply(profile).sum(axis=1))).ravel()
    scores = np.asarray((profile @ task.pool_features.T).toarray(), dtype=np.float64)
    return scores / (norms[:, None] + 1e-12)


def newest_scores(task: ColdStartTask, n_users: int, seed: int = 0) -> np.ndarray:
    """Release year, newest first; ties and unknown years are broken by a fixed random jitter below one year."""
    known = np.isfinite(task.years)
    unknown_year = np.nanmin(task.years) - 1 if known.any() else 0.0
    years = np.where(known, task.years, unknown_year)
    jitter = np.random.default_rng(seed).random(len(years)) * 0.5
    return np.broadcast_to(years + jitter, (n_users, len(years))).astype(np.float64)


def random_scores(task: ColdStartTask, n_users: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).random((n_users, len(task.pool)))


def blend_scores(content: np.ndarray, newest: np.ndarray, content_weight: float) -> np.ndarray:
    return content_weight * standardise_rows(content) + (1.0 - content_weight) * standardise_rows(newest)


def rank(task: ColdStartTask, users: Sequence[int], scores: np.ndarray, k: int) -> Dict[int, np.ndarray]:
    """userId -> top-k pool movieIds, skipping pool items the user already rated in training."""
    scores = np.array(scores, dtype=np.float64, copy=True)
    out: Dict[int, np.ndarray] = {}
    k = min(k, scores.shape[1])
    for row, user in enumerate(users):
        cols = task.excluded.get(user)
        if cols is not None and cols.size:
            scores[row, cols] = -np.inf
        top = np.argpartition(-scores[row], k - 1)[:k]
        top = top[np.argsort(-scores[row, top], kind="stable")]
        out[user] = task.pool[top]
    return out

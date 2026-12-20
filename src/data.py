"""Interaction data: loading, leakage-free temporal splitting and sparse matrix construction.

The evaluation protocol is a *global* temporal split: every interaction before a cutoff is available for training
and every interaction after it is held out. A per-user random split would let a model learn from ratings made after
the ones it is asked to predict, which inflates offline metrics; a global cutoff matches how a deployed recommender
is actually used (fit on the past, serve the future).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from scipy import sparse

from src.config import ROOT_DIR, get_data_path

RATING_DTYPES = {"userId": "int32", "movieId": "int32", "rating": "float32", "timestamp": "int64"}
DAY_SECONDS = 86_400


def _cache_path(source: str) -> str:
    stat = os.stat(source)
    key = f"{os.path.basename(source)}.{stat.st_size}.{int(stat.st_mtime)}.parquet"
    return os.path.join(ROOT_DIR, "data", "cache", key)


def load_ratings(path: Optional[str] = None, use_cache: bool = True) -> pd.DataFrame:
    """Load ratings with compact dtypes; a parquet copy keyed by the CSV's size and mtime speeds up reloads."""
    path = path or get_data_path("ratings")
    cached = _cache_path(path)
    if use_cache and os.path.exists(cached):
        return pd.read_parquet(cached)
    try:
        ratings = pd.read_csv(path, engine="pyarrow", dtype=RATING_DTYPES)
    except (ImportError, ValueError):
        ratings = pd.read_csv(path, dtype=RATING_DTYPES)
    missing = set(RATING_DTYPES) - set(ratings.columns)
    if missing:
        raise ValueError(f"ratings file is missing columns: {sorted(missing)}")
    ratings = ratings.dropna(subset=list(RATING_DTYPES)).astype(RATING_DTYPES)
    if use_cache:
        os.makedirs(os.path.dirname(cached), exist_ok=True)
        ratings.to_parquet(cached, index=False)
    return ratings


def load_movies(path: Optional[str] = None) -> pd.DataFrame:
    movies = pd.read_csv(path or get_data_path("movies"))
    movies["movieId"] = movies["movieId"].astype("int32")
    movies["genres"] = movies["genres"].fillna("(no genres listed)")
    movies["title"] = movies["title"].fillna("")
    return movies


def load_tags(path: Optional[str] = None) -> pd.DataFrame:
    path = path or get_data_path("tags")
    if not os.path.exists(path):
        return pd.DataFrame(
            {"movieId": pd.Series(dtype="int32"), "tag": pd.Series(dtype=str), "timestamp": pd.Series(dtype="int64")}
        )
    tags = pd.read_csv(path, usecols=["movieId", "tag", "timestamp"])
    tags = tags.dropna(subset=["movieId", "tag"])
    tags["tag"] = tags["tag"].astype(str).str.strip().str.lower()
    tags = tags[tags["tag"] != ""]
    return tags.astype({"movieId": "int32", "timestamp": "int64"})


@dataclass(frozen=True)
class TemporalSplit:
    """Train / held-out interactions separated by a single timestamp cutoff."""

    train: pd.DataFrame
    test: pd.DataFrame
    train_start: int
    cutoff: int
    end: int

    def describe(self) -> dict:
        def iso(ts: int) -> str:
            return pd.Timestamp(ts, unit="s").strftime("%Y-%m-%d")

        return {
            "train_start": iso(self.train_start),
            "cutoff": iso(self.cutoff),
            "end": iso(self.end),
            "train_interactions": int(len(self.train)),
            "test_interactions": int(len(self.test)),
        }


def temporal_split(
    ratings: pd.DataFrame, cutoff: int, end: Optional[int] = None, train_days: Optional[int] = None
) -> TemporalSplit:
    """Split at ``cutoff``: train = [cutoff - train_days, cutoff), test = [cutoff, end)."""
    end = int(ratings["timestamp"].max()) + 1 if end is None else int(end)
    train_start = int(ratings["timestamp"].min()) if train_days is None else int(cutoff - train_days * DAY_SECONDS)
    ts = ratings["timestamp"]
    train = ratings[(ts >= train_start) & (ts < cutoff)]
    test = ratings[(ts >= cutoff) & (ts < end)]
    return TemporalSplit(train=train, test=test, train_start=train_start, cutoff=int(cutoff), end=end)


def protocol_cutoffs(ratings: pd.DataFrame, test_days: int = 182, validation_days: int = 182) -> tuple[int, int, int]:
    """(validation_cutoff, test_cutoff, end): the last ``test_days`` are test, the ``validation_days`` before them
    are validation."""
    end = int(ratings["timestamp"].max()) + 1
    test_cutoff = end - test_days * DAY_SECONDS
    return test_cutoff - validation_days * DAY_SECONDS, test_cutoff, end


@dataclass
class InteractionMatrix:
    """Users x items CSR matrix of positive interactions plus the id <-> row/column maps.

    ``seen`` holds *every* training interaction (including low ratings), used only to stop a model from
    recommending something the user has already rated.
    """

    positives: sparse.csr_matrix
    seen: sparse.csr_matrix
    user_ids: np.ndarray
    item_ids: np.ndarray
    item_index: dict = field(default_factory=dict)
    user_index: dict = field(default_factory=dict)
    positive_timestamps: Optional[np.ndarray] = None  # aligned with positives.data (recency popularity)

    @property
    def n_users(self) -> int:
        return len(self.user_ids)

    @property
    def n_items(self) -> int:
        return len(self.item_ids)


def select_catalog(
    train: pd.DataFrame, positive_threshold: float, min_item_positives: int, max_items: Optional[int] = None
) -> np.ndarray:
    """Items with at least ``min_item_positives`` positives in the training window (most popular first)."""
    counts = train.loc[train["rating"] >= positive_threshold, "movieId"].value_counts()
    counts = counts[counts >= min_item_positives]
    if max_items is not None:
        counts = counts.head(max_items)
    return np.sort(counts.index.to_numpy(dtype=np.int64))


def build_matrix(
    train: pd.DataFrame,
    item_ids: Sequence[int],
    positive_threshold: float = 4.0,
    user_ids: Optional[Sequence[int]] = None,
) -> InteractionMatrix:
    item_ids = np.asarray(item_ids, dtype=np.int64)
    item_index = {int(item): col for col, item in enumerate(item_ids.tolist())}
    in_catalog = train["movieId"].isin(item_index)
    rows = train[in_catalog]
    if user_ids is None:
        user_ids = np.sort(train["userId"].unique()).astype(np.int64)
    user_ids = np.asarray(user_ids, dtype=np.int64)
    user_index = {int(user): row for row, user in enumerate(user_ids.tolist())}
    rows = rows[rows["userId"].isin(user_index)]

    r = rows["userId"].map(user_index).to_numpy()
    c = rows["movieId"].map(item_index).to_numpy()
    shape = (len(user_ids), len(item_ids))
    seen = sparse.csr_matrix((np.ones(len(r), dtype=np.float32), (r, c)), shape=shape)
    seen.data[:] = 1.0  # duplicates collapse to 1

    pos_mask = rows["rating"].to_numpy() >= positive_threshold
    pos = sparse.coo_matrix(
        (rows["timestamp"].to_numpy()[pos_mask].astype(np.float64), (r[pos_mask], c[pos_mask])), shape=shape
    ).tocsr()
    pos.sum_duplicates()
    timestamps = pos.data.copy()
    positives = pos.astype(np.float32)
    positives.data[:] = 1.0
    return InteractionMatrix(
        positives=positives,
        seen=seen,
        user_ids=user_ids,
        item_ids=item_ids,
        item_index=item_index,
        user_index=user_index,
        positive_timestamps=timestamps,
    )


def heldout_relevant(test: pd.DataFrame, positive_threshold: float = 4.0) -> dict[int, np.ndarray]:
    """userId -> movieIds the user rated >= threshold in the held-out window (any item, in catalog or not)."""
    positives = test.loc[test["rating"] >= positive_threshold, ["userId", "movieId"]]
    return {int(u): g.to_numpy(dtype=np.int64) for u, g in positives.groupby("userId")["movieId"]}

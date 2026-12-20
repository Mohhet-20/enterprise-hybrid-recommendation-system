"""Synthetic data with planted structure (clearly not MovieLens): two taste clusters.

Users 1-20 like the Action items 1-10, users 21-40 like the Drama items 11-20; each user has rated half of their
cluster before the cutoff and rates the rest after it. Item 21 is rated low by everyone (seen but never positive).
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

DAY = 86_400
CUTOFF = 1_600_000_000


def make_synthetic():
    rng = np.random.default_rng(0)
    rows = []
    for user in range(1, 41):
        cluster = range(1, 11) if user <= 20 else range(11, 21)
        items = rng.permutation(list(cluster))
        for i, item in enumerate(items):
            before = i < 5
            ts = CUTOFF - (i + 1) * DAY if before else CUTOFF + (i + 1) * DAY
            rows.append((user, int(item), 5.0, ts))
        rows.append((user, 21, 1.0, CUTOFF - 30 * DAY))
    ratings = pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"]).astype(
        {"userId": "int32", "movieId": "int32", "rating": "float32", "timestamp": "int64"}
    )
    movies = pd.DataFrame(
        {
            "movieId": np.arange(1, 22, dtype="int32"),
            "title": [f"Movie {i}" for i in range(1, 22)],
            "genres": ["Action|Thriller"] * 10 + ["Drama|Romance"] * 10 + ["Comedy"],
        }
    )
    tags = pd.DataFrame(
        {
            "movieId": np.array([1, 2, 3, 11, 12, 13, 1], dtype="int32"),
            "tag": ["explosions", "explosions", "explosions", "slow burn", "slow burn", "slow burn", "future-tag"],
            "timestamp": np.array([CUTOFF - DAY] * 6 + [CUTOFF + DAY], dtype="int64"),
        }
    )
    return ratings, movies, tags


@pytest.fixture(scope="session")
def synthetic():
    return make_synthetic()

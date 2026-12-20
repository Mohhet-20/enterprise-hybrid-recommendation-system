"""Serving engine: fits the configured models on the most recent training window and answers requests.

The engine uses the same model classes and data preparation as the offline benchmark, so the configuration it
serves (hyperparameters and hybrid weights in ``config.yaml``) is the one that was selected on the validation fold.
"""

from __future__ import annotations

import json
import os
import threading
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import sparse

from src.config import CONFIG, ROOT_DIR
from src.data import DAY_SECONDS, build_matrix, load_movies, load_ratings, load_tags, select_catalog
from src.logging_config import logger
from src.models import (
    EASE,
    ContentProfile,
    Hybrid,
    ItemKNN,
    Popularity,
    PureSVD,
    Recommender,
    gram_matrix,
    item_feature_matrix,
    top_k,
)

BENCHMARK_REPORT = os.path.join(ROOT_DIR, "reports", "benchmark_ml25m.json")


class NotFound(LookupError):
    """An id the engine does not know (unknown movie, or a movie outside the recommendable catalog)."""


class HybridRecommendationEngine:
    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        ratings: Optional[pd.DataFrame] = None,
        movies: Optional[pd.DataFrame] = None,
        tags: Optional[pd.DataFrame] = None,
    ) -> None:
        self.config = config or CONFIG
        self.ratings = ratings
        self.movies = movies
        self.tags = tags
        self.components: Dict[str, Recommender] = {}
        self.hybrid: Optional[Hybrid] = None
        self.popularity: Optional[Popularity] = None
        self.data = None
        self.window: Dict[str, Any] = {}
        self._embeddings = None
        self._embedding_lock = threading.Lock()

    # ------------------------------------------------------------------ fitting
    def initialize(self) -> "HybridRecommendationEngine":
        started = time.perf_counter()
        training = self.config.get("training", {})
        threshold = float(training.get("positive_threshold", 4.0))
        if self.ratings is None:
            self.ratings = load_ratings()
        if self.movies is None:
            self.movies = load_movies()
        if self.tags is None:
            self.tags = load_tags()

        end = int(self.ratings["timestamp"].max()) + 1
        train_days = training.get("train_days")
        start = int(self.ratings["timestamp"].min()) if train_days is None else end - int(train_days) * DAY_SECONDS
        train = self.ratings[self.ratings["timestamp"] >= start]
        catalog = select_catalog(train, threshold, int(training.get("min_item_positives", 20)))
        if len(catalog) < 2:
            raise ValueError("training window yields fewer than two recommendable items")
        self.data = build_matrix(train, catalog, threshold)
        self.movies = self.movies.set_index("movieId", drop=False)
        features, names = item_feature_matrix(self.movies, self.tags, catalog, before=end)

        params = self.config.get("models", {})
        gram = gram_matrix(self.data.positives)
        self.components = {
            "popularity": Popularity(**params.get("popularity", {})),
            "item_knn": ItemKNN(**params.get("item_knn", {})),
            "ease": EASE(**params.get("ease", {})),
            "pure_svd": PureSVD(**params.get("pure_svd", {})),
            "content": ContentProfile(features, names),
        }
        weights = {k: float(v) for k, v in self.config.get("weights", {}).items()}
        self.hybrid = Hybrid(self.components, weights).fit(self.data, gram)
        # Popularity serves users without history and item_knn backs "similar movies", so both are fitted even if
        # their hybrid weight is zero.
        self.popularity = self.components["popularity"]
        if self.popularity.item_scores is None:
            self.popularity.fit(self.data)
        if self.components["item_knn"].similarity is None:
            self.components["item_knn"].fit(self.data, gram)
        del gram

        def iso(ts: int) -> str:
            return pd.Timestamp(ts, unit="s").strftime("%Y-%m-%d")

        self.window = {
            "train_start": iso(start),
            "train_end": iso(end - 1),
            "catalog_items": int(self.data.n_items),
            "users": int(self.data.n_users),
            "positives": int(self.data.positives.nnz),
            "positive_threshold": threshold,
            "fit_seconds": round(time.perf_counter() - started, 2),
        }
        logger.info("Engine ready: %s", self.window)
        return self

    def _require(self) -> None:
        if self.hybrid is None or self.data is None:
            raise RuntimeError("engine is not initialized")

    # ------------------------------------------------------------------ helpers
    def _movie(self, movie_id: int) -> Dict[str, Any]:
        if movie_id not in self.movies.index:
            raise NotFound(f"movie {movie_id} does not exist")
        row = self.movies.loc[movie_id]
        return {"movieId": int(movie_id), "title": str(row["title"]), "genres": str(row["genres"]).split("|")}

    def _col(self, movie_id: int) -> int:
        col = self.data.item_index.get(int(movie_id))
        if col is None:
            self._movie(int(movie_id))  # raises if the movie does not exist at all
            raise NotFound(f"movie {movie_id} has too few recent ratings to be in the recommendable catalog")
        return col

    def _history_row(self, movie_ids: Sequence[int]) -> tuple[sparse.csr_matrix, List[int]]:
        cols, ignored = [], []
        for mid in dict.fromkeys(int(m) for m in movie_ids):
            col = self.data.item_index.get(mid)
            if col is None:
                ignored.append(mid)
            else:
                cols.append(col)
        row = sparse.csr_matrix(
            (np.ones(len(cols), dtype=np.float32), (np.zeros(len(cols), dtype=int), cols)),
            shape=(1, self.data.n_items),
        )
        return row, ignored

    def _rank(self, row: sparse.csr_matrix, exclude: sparse.csr_matrix, k: int) -> List[Dict[str, Any]]:
        parts = self.hybrid.component_scores(row)
        total = Hybrid.combine(parts, self.hybrid.weights)
        cols = top_k(total, k, exclude=exclude)[0]
        excluded = set(exclude.indices.tolist())
        out = []
        for col in cols:
            if col in excluded:  # fewer unseen items than k
                continue
            item = self._movie(int(self.data.item_ids[col]))
            item["score"] = round(float(total[0, col]), 4)
            item["contributions"] = {
                name: round(self.hybrid.weights[name] * float(parts[name][0, col]), 4) for name in parts
            }
            out.append(item)
        return out

    def _popular(self, k: int, exclude_cols: Sequence[int] = ()) -> List[Dict[str, Any]]:
        scores = self.popularity.item_scores.astype(np.float64).copy()
        scores[list(exclude_cols)] = -np.inf
        out = []
        for col in np.argsort(-scores, kind="stable")[:k]:
            if not np.isfinite(scores[col]):
                break
            item = self._movie(int(self.data.item_ids[col]))
            item["score"] = round(float(scores[col]), 4)
            item["contributions"] = {"popularity": item["score"]}
            out.append(item)
        return out

    # ------------------------------------------------------------------ API
    def recommend_for_user(self, user_id: int, top_k: int = 10) -> Dict[str, Any]:
        self._require()
        row_idx = self.data.user_index.get(int(user_id))
        if row_idx is None or self.data.positives[row_idx].nnz == 0:
            seen = self.data.seen[row_idx].indices if row_idx is not None else []
            return {"userId": int(user_id), "strategy": "popularity_cold_start", "items": self._popular(top_k, seen)}
        row = self.data.positives[row_idx]
        return {"userId": int(user_id), "strategy": "hybrid", "items": self._rank(row, self.data.seen[row_idx], top_k)}

    def recommend_for_history(self, movie_ids: Sequence[int], top_k: int = 10) -> Dict[str, Any]:
        """Anonymous / new-user recommendations from a list of liked movies (fold-in; nothing is stored)."""
        self._require()
        row, ignored = self._history_row(movie_ids)
        if row.nnz == 0:
            return {"strategy": "popularity_cold_start", "ignored_movie_ids": ignored, "items": self._popular(top_k)}
        return {"strategy": "hybrid", "ignored_movie_ids": ignored, "items": self._rank(row, row, top_k)}

    def similar_movies(self, movie_id: int, top_k: int = 10, method: str = "collaborative") -> List[Dict[str, Any]]:
        self._require()
        if method not in ("collaborative", "content"):
            raise ValueError("method must be 'collaborative' or 'content'")
        col = self._col(movie_id)
        if method == "collaborative":
            scores = self.components["item_knn"].similarity[col].toarray().ravel()
        else:
            features = self.components["content"].features
            scores = np.asarray((features @ features[col].T).toarray()).ravel()
        scores = scores.astype(np.float64)
        scores[col] = -np.inf
        out = []
        for c in np.argsort(-scores, kind="stable")[:top_k]:
            if scores[c] <= 0:
                break
            item = self._movie(int(self.data.item_ids[c]))
            item["similarity"] = round(float(scores[c]), 4)
            out.append(item)
        return out

    def explain(self, user_id: int, movie_id: int, evidence: int = 3) -> Dict[str, Any]:
        """Exact additive decomposition of the hybrid score plus the training interactions that drive it."""
        self._require()
        col = self._col(movie_id)
        row_idx = self.data.user_index.get(int(user_id))
        if row_idx is None or self.data.positives[row_idx].nnz == 0:
            raise NotFound(f"user {user_id} has no positive ratings in the training window")
        row = self.data.positives[row_idx]
        parts = self.hybrid.component_scores(row)
        contributions = {n: round(self.hybrid.weights[n] * float(parts[n][0, col]), 4) for n in parts}
        liked = row.indices

        def top_sources(weights: np.ndarray) -> List[Dict[str, Any]]:
            order = np.argsort(-weights, kind="stable")[:evidence]
            return [
                dict(self._movie(int(self.data.item_ids[liked[i]])), weight=round(float(weights[i]), 4))
                for i in order
                if weights[i] > 0
            ]

        knn = self.components["item_knn"].similarity
        reasons: Dict[str, Any] = {
            "because_you_liked": top_sources(np.asarray(knn[liked][:, col].toarray()).ravel()),
        }
        if "ease" in parts:
            reasons["ease_strongest_inputs"] = top_sources(self.components["ease"].weights[liked, col])
        content = self.components["content"]
        shared = content.profiles(row).toarray().ravel() * content.features[col].toarray().ravel()
        strongest = np.argsort(-shared)[:5]
        reasons["shared_content_features"] = [content.feature_names[f] for f in strongest if shared[f] > 0]

        total = Hybrid.combine(parts, self.hybrid.weights)[0]
        seen = set(self.data.seen[row_idx].indices.tolist())
        unseen = np.array([c not in seen for c in range(self.data.n_items)])
        rank = int(((total > total[col]) & unseen).sum()) + 1 if col not in seen else None
        return {
            "userId": int(user_id),
            "movie": self._movie(int(movie_id)),
            "already_rated": col in seen,
            "rank_among_unseen": rank,
            "score": round(float(total[col]), 4),
            "contributions": contributions,
            "weights": self.hybrid.weights,
            "evidence": reasons,
            "note": "contributions are weight x per-user standardised component score; they sum to the score",
        }

    def semantic_search(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        self._require()
        with self._embedding_lock:
            if self._embeddings is None:
                from src.embeddings import EmbeddingIndex  # imported lazily: pulls in torch

                ids = self.data.item_ids
                texts = [
                    f"{self.movies.loc[i, 'title']}. {self.movies.loc[i, 'genres'].replace('|', ', ')}" for i in ids
                ]
                model = self.config.get("semantic_search", {}).get("model", "all-MiniLM-L6-v2")
                self._embeddings = EmbeddingIndex(model, ids, texts)
        return [dict(self._movie(mid), score=round(s, 4)) for mid, s in self._embeddings.search(query, top_k)]

    def model_info(self) -> Dict[str, Any]:
        self._require()
        info: Dict[str, Any] = {
            "window": self.window,
            "weights": self.hybrid.weights,
            "models": self.config.get("models", {}),
        }
        if os.path.exists(BENCHMARK_REPORT):
            with open(BENCHMARK_REPORT, encoding="utf-8") as fh:
                report = json.load(fh)
            test = report.get("test", {})
            info["offline_evaluation"] = {
                "protocol": report.get("protocol"),
                "test_fold": test.get("fold"),
                "test_ndcg@10": {name: m["metrics"].get("ndcg@10") for name, m in test.get("models", {}).items()},
            }
        return info

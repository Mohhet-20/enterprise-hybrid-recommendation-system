import pandas as pd
from typing import Dict, List

import numpy as np

from src.config import CONFIG
from src.content_based import ContentBasedRecommender
from src.collaborative import CollaborativeRecommender
from src.embeddings import EmbeddingService
from src.logging_config import logger


class HybridRanker:
    def __init__(
        self,
        movies: pd.DataFrame,
        ratings: pd.DataFrame,
        content_recommender: ContentBasedRecommender,
        collaborative_recommender: CollaborativeRecommender,
        embedding_service: EmbeddingService,
    ) -> None:
        self.movies = movies
        self.ratings = ratings
        self.content_recommender = content_recommender
        self.collaborative_recommender = collaborative_recommender
        self.embedding_service = embedding_service
        self.weights = {
            "collaborative": float(CONFIG["weights"]["collaborative"]),
            "content": float(CONFIG["weights"]["content"]),
            "embedding": float(CONFIG["weights"]["embedding"]),
            "popularity": float(CONFIG["weights"]["popularity"]),
        }
        self.popularity_scores = self._build_popularity_scores()

    def _build_popularity_scores(self) -> Dict[int, float]:
        popularity = (
            self.ratings.groupby("movieId")["rating"]
            .agg(["count", "mean"])
            .reset_index()
        )
        popularity["popularity_score"] = (
            popularity["count"].astype(float) / popularity["count"].max().astype(float)
        )
        return dict(zip(popularity["movieId"].astype(int), popularity["popularity_score"].astype(float)))

    @staticmethod
    def _normalize(values: List[float]) -> List[float]:
        values = np.asarray(values, dtype=float)
        if values.max() <= values.min():
            return [0.0] * len(values)
        normalized = (values - values.min()) / (values.max() - values.min())
        return normalized.tolist()

    def _get_user_liked_movies(self, user_id: int) -> List[int]:
        liked = self.ratings[(self.ratings["userId"] == user_id) & (self.ratings["rating"] >= 4.0)]
        return liked["movieId"].astype(int).tolist()

    def rank_for_user(self, user_id: int, top_k: int = 10) -> List[Dict[str, object]]:
        candidate_movies = self.movies.copy()
        watched_ids = set(self.ratings[self.ratings["userId"] == user_id]["movieId"].astype(int).tolist())
        candidate_movies = candidate_movies[~candidate_movies["movieId"].isin(watched_ids)].copy()
        liked_movie_ids = self._get_user_liked_movies(user_id)

        if liked_movie_ids:
            content_scores = self.content_recommender.score_against_liked(liked_movie_ids)
            candidate_movies["content_score"] = [content_scores[idx] for idx in candidate_movies.index]
            liked_embeddings = [
                embedding
                for mid in liked_movie_ids
                for embedding in [self.embedding_service.get_movie_embedding(mid)]
                if embedding is not None
            ]
        else:
            candidate_movies["content_score"] = 0.0
            liked_embeddings = []

        popularity = [
            self.popularity_scores.get(int(mid), 0.0)
            for mid in candidate_movies["movieId"].astype(int).tolist()
        ]

        candidate_movies["popularity_score"] = popularity

        def predict_collaborative(movie_id: int) -> float:
            try:
                return float(self.collaborative_recommender.model.predict(user_id, movie_id).est)
            except Exception:
                return 0.0

        candidate_movies["collaborative_score"] = candidate_movies["movieId"].apply(predict_collaborative)

        embedding_scores = []
        if liked_embeddings:
            user_profile_embedding = np.mean(np.vstack(liked_embeddings), axis=0)
            profile_norm = np.linalg.norm(user_profile_embedding)
            candidate_indices = []
            valid_indices = []
            for mid in candidate_movies["movieId"].astype(int).tolist():
                candidate_index = self.embedding_service.movie_index.get(int(mid))
                if candidate_index is not None:
                    valid_indices.append(candidate_index)
                    candidate_indices.append(candidate_index)
                else:
                    candidate_indices.append(None)

            vectors = self.embedding_service.movie_embeddings[valid_indices] if valid_indices else None
            if vectors is not None and len(vectors):
                similarity_values = np.dot(vectors, user_profile_embedding) / (
                    np.linalg.norm(vectors, axis=1) * profile_norm + 1e-10
                )
                embedding_scores = []
                valid_iter = iter(similarity_values.tolist())
                for candidate_index in candidate_indices:
                    embedding_scores.append(next(valid_iter) if candidate_index is not None else 0.0)
            else:
                embedding_scores = [0.0] * len(candidate_movies)
        else:
            embedding_scores = [0.0] * len(candidate_movies)

        candidate_movies["embedding_score"] = embedding_scores
        candidate_movies["content_score"] = self._normalize(candidate_movies["content_score"].tolist())
        candidate_movies["collaborative_score"] = self._normalize(candidate_movies["collaborative_score"].tolist())
        candidate_movies["embedding_score"] = self._normalize(candidate_movies["embedding_score"].tolist())
        candidate_movies["popularity_score"] = self._normalize(candidate_movies["popularity_score"].tolist())

        candidate_movies["final_score"] = (
            self.weights["collaborative"] * candidate_movies["collaborative_score"]
            + self.weights["content"] * candidate_movies["content_score"]
            + self.weights["embedding"] * candidate_movies["embedding_score"]
            + self.weights["popularity"] * candidate_movies["popularity_score"]
        )

        candidate_movies = candidate_movies.sort_values(
            by=["final_score", "collaborative_score", "content_score"],
            ascending=False,
        )

        results = []
        for _, row in candidate_movies.head(top_k).iterrows():
            results.append(
                {
                    "movieId": int(row.movieId),
                    "title": row.title,
                    "final_score": float(row.final_score),
                    "content_score": float(row.content_score),
                    "collaborative_score": float(row.collaborative_score),
                    "embedding_score": float(row.embedding_score),
                    "popularity_score": float(row.popularity_score),
                }
            )
        return results

import os
from typing import Dict, List, Optional

import pandas as pd

from src.config import get_data_path
from src.content_based import ContentBasedRecommender
from src.collaborative import CollaborativeRecommender
from src.embeddings import EmbeddingService
from src.explainability import ExplainabilityEngine
from src.ranking import HybridRanker
from src.evaluation import evaluation_report
from src.logging_config import logger


class HybridRecommendationEngine:
    def __init__(self) -> None:
        self.movies: Optional[pd.DataFrame] = None
        self.ratings: Optional[pd.DataFrame] = None
        self.content_recommender: Optional[ContentBasedRecommender] = None
        self.collaborative_recommender: Optional[CollaborativeRecommender] = None
        self.embedding_service: Optional[EmbeddingService] = None
        self.rank_engine: Optional[HybridRanker] = None
        self.explain_engine: Optional[ExplainabilityEngine] = None

    def load_data(self) -> None:
        movies_path = get_data_path("movies")
        ratings_path = get_data_path("ratings")
        self.movies = pd.read_csv(movies_path)
        self.ratings = pd.read_csv(ratings_path)
        logger.info("Loaded %d movies and %d ratings.", len(self.movies), len(self.ratings))

    def initialize(self) -> None:
        self.load_data()
        self.content_recommender = ContentBasedRecommender(movies=self.movies)
        self.content_recommender.fit(self.movies)
        self.collaborative_recommender = CollaborativeRecommender(ratings=self.ratings)
        self.collaborative_recommender.fit(self.ratings)
        self.embedding_service = EmbeddingService(movies=self.movies)
        self.embedding_service.fit(self.movies)
        self.rank_engine = HybridRanker(
            movies=self.movies,
            ratings=self.ratings,
            content_recommender=self.content_recommender,
            collaborative_recommender=self.collaborative_recommender,
            embedding_service=self.embedding_service,
        )
        self.explain_engine = ExplainabilityEngine(self.movies)
        logger.info("Hybrid recommendation engine initialized.")

    def recommend_for_user(self, user_id: int, top_k: int = 10) -> List[Dict[str, object]]:
        if self.rank_engine is None:
            raise RuntimeError("Hybrid recommendation engine is not initialized.")
        return self.rank_engine.rank_for_user(user_id, top_k=top_k)

    def get_similar_movies(self, movie_id: int, top_k: int = 10) -> List[Dict[str, object]]:
        if self.content_recommender is None:
            raise RuntimeError("Content recommender is not initialized.")
        return self.content_recommender.get_similar_movies(movie_id, top_k=top_k)

    def semantic_search(self, query: str, top_k: int = 10) -> List[Dict[str, object]]:
        if self.embedding_service is None:
            raise RuntimeError("Embedding service is not initialized.")
        return self.embedding_service.semantic_search(query, top_k=top_k)

    def explain(self, user_id: int, movie_id: int) -> Dict[str, object]:
        if self.rank_engine is None or self.explain_engine is None:
            raise RuntimeError("Hybrid recommendation engine is not initialized.")
        recommended = self.rank_engine.rank_for_user(user_id, top_k=100)
        candidate = next((item for item in recommended if int(item["movieId"]) == int(movie_id)), None)
        if candidate is None:
            raise ValueError(f"Movie {movie_id} is not a top ranked recommendation for user {user_id}.")
        liked_movie_ids = self.ratings[
            (self.ratings["userId"] == user_id) & (self.ratings["rating"] >= 4.0)
        ]["movieId"].astype(int).tolist()
        return self.explain_engine.explain_candidate(user_id, candidate, liked_movie_ids)

    def evaluate_user(self, user_id: int, top_k: int = 10) -> Dict[int, Dict[str, float]]:
        if self.ratings is None:
            raise RuntimeError("Ratings data is not loaded.")
        user_ratings = self.ratings[self.ratings["userId"] == user_id]
        if user_ratings.empty:
            raise ValueError(f"No rating history found for user {user_id}.")
        relevant = user_ratings[user_ratings["rating"] >= 4.0]["movieId"].astype(int).tolist()
        predicted = [item["movieId"] for item in self.recommend_for_user(user_id, top_k=top_k)]
        return evaluation_report(predicted, relevant, [top_k])

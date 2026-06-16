import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from surprise import Dataset, Reader, SVD

from src.config import get_data_path
from src.logging_config import logger


class CollaborativeRecommender:
    def __init__(self, ratings: Optional[pd.DataFrame] = None) -> None:
        self.ratings = ratings
        self.model: Optional[SVD] = None
        self.trainset = None
        self.movie_ids: List[int] = []
        self.user_ids: List[int] = []

    def load_ratings(self) -> pd.DataFrame:
        if self.ratings is None:
            ratings_path = get_data_path("ratings")
            self.ratings = pd.read_csv(ratings_path)
        return self.ratings

    def fit(self, ratings: Optional[pd.DataFrame] = None) -> None:
        self.ratings = ratings if ratings is not None else self.load_ratings()
        reader = Reader(line_format="user item rating timestamp", sep=",", rating_scale=(0.5, 5.0))
        data = Dataset.load_from_df(self.ratings[["userId", "movieId", "rating"]], reader)
        self.trainset = data.build_full_trainset()
        self.model = SVD()
        logger.info("Training collaborative SVD model on %d records.", len(self.ratings))
        self.model.fit(self.trainset)
        self.movie_ids = sorted(self.ratings["movieId"].astype(int).unique().tolist())
        self.user_ids = sorted(self.ratings["userId"].astype(int).unique().tolist())

    def recommend_for_user(self, user_id: int, top_k: int = 10) -> List[Dict[str, object]]:
        if self.model is None:
            self.fit()
        ratings = self.ratings if self.ratings is not None else self.load_ratings()
        if user_id not in self.user_ids:
            logger.warning("Unknown user_id %s; using popularity fallback.", user_id)
            return self._recommend_popular_movies(top_k)

        watched = set(ratings[ratings["userId"] == user_id]["movieId"].astype(int).tolist())
        candidate_ids = [mid for mid in self.movie_ids if mid not in watched]
        predictions = []
        for movie_id in candidate_ids:
            prediction = self.model.predict(user_id, movie_id)
            predictions.append({"movieId": movie_id, "score": float(prediction.est)})
        predictions.sort(key=lambda item: item["score"], reverse=True)
        return predictions[:top_k]

    def _recommend_popular_movies(self, top_k: int = 10) -> List[Dict[str, object]]:
        ratings = self.ratings if self.ratings is not None else self.load_ratings()
        popularity = (
            ratings.groupby("movieId")["rating"]
            .mean()
            .sort_values(ascending=False)
            .head(top_k)
            .reset_index()
        )
        return [
            {"movieId": int(row.movieId), "score": float(row.rating)}
            for _, row in popularity.iterrows()
        ]

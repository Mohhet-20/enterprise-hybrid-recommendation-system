import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from src.config import get_data_path
from src.logging_config import logger


class ContentBasedRecommender:
    def __init__(self, movies: Optional[pd.DataFrame] = None) -> None:
        self.movies = movies
        self.tags: Optional[pd.DataFrame] = None
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=25000)
        self.tfidf_matrix: Optional[np.ndarray] = None
        self.movie_index: Dict[int, int] = {}

    def load_movies(self) -> pd.DataFrame:
        if self.movies is None:
            movies_path = get_data_path("movies")
            self.movies = pd.read_csv(movies_path)
        return self.movies

    def load_tags(self) -> pd.DataFrame:
        tags_path = get_data_path("tags")
        if os.path.exists(tags_path):
            self.tags = pd.read_csv(tags_path)
        else:
            self.tags = pd.DataFrame(columns=["movieId", "tag"])
        return self.tags

    def prepare_metadata(self) -> pd.DataFrame:
        movies = self.load_movies().copy()
        movies["genres"] = movies["genres"].fillna("")
        tags = self.load_tags()
        if not tags.empty:
            tags = tags.groupby("movieId")["tag"].apply(lambda values: " ".join(values.astype(str))).reset_index()
            movies = movies.merge(tags, on="movieId", how="left")
        movies["tag"] = movies.get("tag", "").fillna("")
        movies["metadata_text"] = (
            movies["title"].fillna("")
            + " "
            + movies["genres"].fillna("")
            + " "
            + movies["tag"].fillna("")
        )
        return movies

    def fit(self, movies: Optional[pd.DataFrame] = None) -> None:
        if movies is not None:
            self.movies = movies
        movies = self.prepare_metadata()
        logger.info("Fitting content-based TF-IDF model for %d movies.", len(movies))
        self.tfidf_matrix = self.vectorizer.fit_transform(movies["metadata_text"].astype(str))
        self.movies = movies
        self.movie_index = {
            int(movie_id): index
            for index, movie_id in enumerate(self.movies["movieId"].astype(int).tolist())
        }

    def get_similar_movies(self, movie_id: int, top_k: int = 10) -> List[Dict[str, object]]:
        if self.tfidf_matrix is None:
            self.fit()
        movie_id = int(movie_id)
        if movie_id not in self.movie_index:
            raise ValueError(f"Movie ID {movie_id} not found in content dataset.")
        query_idx = self.movie_index[movie_id]
        query_vector = self.tfidf_matrix[query_idx]
        similarity_scores = linear_kernel(query_vector, self.tfidf_matrix).flatten()
        top_indices = similarity_scores.argsort()[::-1][1 : top_k + 1]
        results = []
        for index in top_indices:
            results.append(
                {
                    "movieId": int(self.movies.iloc[index]["movieId"]),
                    "title": self.movies.iloc[index]["title"],
                    "content_score": float(similarity_scores[index]),
                }
            )
        return results

    def score_against_liked(self, liked_movie_ids: List[int]) -> List[float]:
        if self.tfidf_matrix is None:
            self.fit()
        liked_indices = [self.movie_index.get(int(mid)) for mid in liked_movie_ids if int(mid) in self.movie_index]
        if not liked_indices:
            return [0.0] * len(self.movies)
        liked_matrix = self.tfidf_matrix[liked_indices]
        similarity_matrix = linear_kernel(self.tfidf_matrix, liked_matrix)
        return list(np.mean(similarity_matrix, axis=1))

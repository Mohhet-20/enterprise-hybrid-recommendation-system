import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from src.config import get_data_path, CONFIG
from src.logging_config import logger


class EmbeddingService:
    def __init__(self, model_name: Optional[str] = None, movies: Optional[pd.DataFrame] = None):
        self.model_name = model_name or CONFIG.get("embedding_model")
        self.movies = movies
        self.model = SentenceTransformer(self.model_name)
        self.movie_embeddings: Optional[np.ndarray] = None
        self.movie_index: Dict[int, int] = {}

    def load_movies(self) -> pd.DataFrame:
        if self.movies is None:
            movies_path = get_data_path("movies")
            self.movies = pd.read_csv(movies_path)
        return self.movies

    def build_metadata_text(self, movies: pd.DataFrame) -> List[str]:
        tags_path = get_data_path("tags")
        tag_text = ""
        if os.path.exists(tags_path):
            try:
                tags = pd.read_csv(tags_path)
                tags = tags.groupby("movieId")["tag"].apply(lambda values: " ".join(values.astype(str))).reset_index()
                movies = movies.merge(tags, on="movieId", how="left")
                tag_text = movies["tag"].fillna("")
            except Exception:
                tag_text = ""
        else:
            movies["tag"] = ""

        genre_text = movies["genres"].fillna("")
        title_text = movies["title"].fillna("")
        combined = title_text + " " + genre_text + " " + tag_text
        return combined.astype(str).tolist()

    def fit(self, movies: Optional[pd.DataFrame] = None) -> None:
        self.movies = movies if movies is not None else self.load_movies()
        metadata = self.build_metadata_text(self.movies.copy())
        logger.info("Computing sentence-transformer embeddings for %d movies.", len(metadata))
        self.movie_embeddings = np.asarray(self.model.encode(metadata, show_progress_bar=True, convert_to_numpy=True))
        self.movie_index = {int(mid): idx for idx, mid in enumerate(self.movies["movieId"].astype(int).tolist())}

    def semantic_search(self, query: str, top_k: int = 10) -> List[Dict[str, object]]:
        if self.movie_embeddings is None:
            self.fit()
        query_embedding = self.model.encode([query], convert_to_numpy=True)[0]
        norms = np.linalg.norm(self.movie_embeddings, axis=1)
        query_norm = np.linalg.norm(query_embedding)
        similarities = (self.movie_embeddings @ query_embedding) / (norms * query_norm + 1e-10)
        top_indices = similarities.argsort()[::-1][:top_k]
        results = []
        for idx in top_indices:
            results.append(
                {
                    "movieId": int(self.movies.iloc[idx]["movieId"]),
                    "title": self.movies.iloc[idx]["title"],
                    "score": float(similarities[idx]),
                }
            )
        return results

    def get_movie_embedding(self, movie_id: int) -> Optional[np.ndarray]:
        if self.movie_embeddings is None:
            self.fit()
        idx = self.movie_index.get(int(movie_id))
        if idx is None:
            return None
        return self.movie_embeddings[idx]

"""REST API for the hybrid recommender.

Run: ``uvicorn app.api:app``. The engine is fitted once at startup (lifespan), not at import time, and
``create_app(engine)`` lets tests inject an engine fitted on a small synthetic dataset.
"""

from __future__ import annotations

import os
import sys
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Literal, Optional

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from src.hybrid_engine import HybridRecommendationEngine, NotFound  # noqa: E402
from src.logging_config import logger  # noqa: E402


class Movie(BaseModel):
    movieId: int
    title: str
    genres: List[str]


class RankedMovie(Movie):
    score: float
    contributions: Dict[str, float] = Field(
        description="Each component's additive share of the score (weight x per-user standardised score)."
    )


class Recommendations(BaseModel):
    strategy: Literal["hybrid", "popularity_cold_start"]
    items: List[RankedMovie]
    userId: Optional[int] = None
    ignored_movie_ids: List[int] = []


class SimilarMovie(Movie):
    similarity: float


class SearchHit(Movie):
    score: float


class HistoryRequest(BaseModel):
    movie_ids: List[int] = Field(min_length=1, max_length=500, description="Movies the visitor liked.")
    top_k: int = Field(10, gt=0, le=100)


def create_app(engine: Optional[HybridRecommendationEngine] = None) -> FastAPI:
    state: Dict[str, Any] = {"engine": engine}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if state["engine"] is None:
            state["engine"] = HybridRecommendationEngine().initialize()
        yield

    api = FastAPI(title="Hybrid Recommendation API", version="2.0.0", lifespan=lifespan)

    def get_engine() -> HybridRecommendationEngine:
        current = state["engine"]
        if current is None or current.hybrid is None:
            raise HTTPException(status_code=503, detail="model is not loaded")
        return current

    @api.get("/health")
    def health() -> dict:
        current = state["engine"]
        ready = current is not None and current.hybrid is not None
        return {"status": "ok" if ready else "starting", "model_loaded": ready}

    @api.get("/model")
    def model() -> dict:
        return get_engine().model_info()

    @api.get("/users/{user_id}/recommendations", response_model=Recommendations)
    def recommend(user_id: int, top_k: int = Query(10, gt=0, le=100)) -> dict:
        return get_engine().recommend_for_user(user_id, top_k=top_k)

    @api.post("/recommendations", response_model=Recommendations)
    def recommend_from_history(body: HistoryRequest) -> dict:
        return get_engine().recommend_for_history(body.movie_ids, top_k=body.top_k)

    @api.get("/movies/{movie_id}/similar", response_model=List[SimilarMovie])
    def similar(
        movie_id: int,
        top_k: int = Query(10, gt=0, le=100),
        method: Literal["collaborative", "content"] = "collaborative",
    ) -> list:
        try:
            return get_engine().similar_movies(movie_id, top_k=top_k, method=method)
        except NotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @api.get("/users/{user_id}/recommendations/{movie_id}/explanation")
    def explain(user_id: int, movie_id: int) -> dict:
        try:
            return get_engine().explain(user_id, movie_id)
        except NotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @api.get("/search", response_model=List[SearchHit])
    def search(q: str = Query(..., min_length=2, max_length=200), top_k: int = Query(10, gt=0, le=50)) -> list:
        try:
            return get_engine().semantic_search(q, top_k=top_k)
        except ImportError as exc:
            logger.warning("semantic search unavailable: %s", exc)
            raise HTTPException(status_code=503, detail="semantic search is not installed") from exc

    return api


app = create_app()

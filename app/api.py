import os
import sys
from typing import List

from fastapi import FastAPI, HTTPException, Query

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from src.hybrid_engine import HybridRecommendationEngine
from src.logging_config import logger

app = FastAPI(title="Enterprise Hybrid Recommendation API")
engine = HybridRecommendationEngine()
engine.initialize()


@app.get("/")
def health_check() -> dict:
    return {"status": "ok", "service": "Enterprise Hybrid Recommendation API"}


@app.get("/recommend/{user_id}")
def recommend(user_id: int, top_k: int = Query(10, gt=0, le=50)) -> List[dict]:
    try:
        return engine.recommend_for_user(user_id, top_k=top_k)
    except Exception as exc:
        logger.exception("Failed to generate recommendations for user_id=%s", user_id)
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/similar/{movie_id}")
def similar(movie_id: int, top_k: int = Query(10, gt=0, le=50)) -> List[dict]:
    try:
        return engine.get_similar_movies(movie_id, top_k=top_k)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        logger.exception("Similar movies lookup failed for movie_id=%s", movie_id)
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/search")
def search(q: str = Query(..., min_length=2), top_k: int = Query(10, gt=0, le=50)) -> List[dict]:
    try:
        return engine.semantic_search(q, top_k=top_k)
    except Exception as exc:
        logger.exception("Semantic search failed for query=%s", q)
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/explain/{user_id}/{movie_id}")
def explain(user_id: int, movie_id: int) -> dict:
    try:
        return engine.explain(user_id, movie_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        logger.exception("Explanation failed for user_id=%s movie_id=%s", user_id, movie_id)
        raise HTTPException(status_code=500, detail=str(exc))

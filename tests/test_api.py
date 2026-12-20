import numpy as np
import pytest
from conftest import CUTOFF
from fastapi.testclient import TestClient

from app.api import create_app
from src.hybrid_engine import HybridRecommendationEngine

ENGINE_CONFIG = {
    "training": {"train_days": None, "positive_threshold": 4.0, "min_item_positives": 1},
    "models": {
        "popularity": {"half_life_days": 30},
        "item_knn": {"neighbours": 5},
        "ease": {"l2": 20.0},
        "pure_svd": {"factors": 2},
    },
    "weights": {"ease": 0.5, "item_knn": 0.2, "content": 0.2, "popularity": 0.1},
}


@pytest.fixture(scope="module")
def engine(synthetic):
    ratings, movies, tags = synthetic
    train = ratings[ratings["timestamp"] < CUTOFF]  # serve "as of" the cutoff
    return HybridRecommendationEngine(ENGINE_CONFIG, train, movies.copy(), tags).initialize()


@pytest.fixture(scope="module")
def client(engine):
    with TestClient(create_app(engine)) as c:
        yield c


def test_health_and_model_info(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}
    info = client.get("/model").json()
    assert info["window"]["catalog_items"] == 20 and info["weights"]["ease"] == 0.5


def test_known_user_gets_unseen_in_cluster_items_with_additive_contributions(client, synthetic):
    body = client.get("/users/1/recommendations", params={"top_k": 5}).json()
    assert body["strategy"] == "hybrid"
    ids = [m["movieId"] for m in body["items"]]
    ratings = synthetic[0]
    seen = set(ratings.query("userId == 1 and timestamp < @CUTOFF")["movieId"])
    assert set(ids) == set(range(1, 11)) - seen
    for item in body["items"]:
        assert sum(item["contributions"].values()) == pytest.approx(item["score"], abs=1e-3)


def test_unknown_user_gets_popularity_cold_start(client):
    body = client.get("/users/9999/recommendations").json()
    assert body["strategy"] == "popularity_cold_start" and len(body["items"]) == 10


def test_history_fold_in_and_ignored_ids(client):
    body = client.post("/recommendations", json={"movie_ids": [11, 12, 424242], "top_k": 3}).json()
    assert body["strategy"] == "hybrid" and body["ignored_movie_ids"] == [424242]
    assert {m["movieId"] for m in body["items"]} <= set(range(13, 21))
    assert client.post("/recommendations", json={"movie_ids": []}).status_code == 422


def test_similar_movies_both_methods_and_errors(client):
    collab = client.get("/movies/1/similar", params={"top_k": 3}).json()
    assert {m["movieId"] for m in collab} <= set(range(2, 11))
    content = client.get("/movies/11/similar", params={"method": "content", "top_k": 3}).json()
    assert {m["movieId"] for m in content} <= set(range(12, 21))
    assert client.get("/movies/21/similar").status_code == 404  # exists, but not recommendable
    assert client.get("/movies/5000/similar").status_code == 404
    assert client.get("/movies/1/similar", params={"method": "magic"}).status_code == 422


def test_explanation_decomposes_the_score_and_cites_liked_movies(client, engine, synthetic):
    ratings = synthetic[0]
    seen = set(ratings.query("userId == 1 and timestamp < @CUTOFF")["movieId"])
    target = min(set(range(1, 11)) - seen)
    body = client.get(f"/users/1/recommendations/{target}/explanation").json()
    assert sum(body["contributions"].values()) == pytest.approx(body["score"], abs=1e-3)
    assert body["already_rated"] is False and 1 <= body["rank_among_unseen"] <= 5
    cited = {m["movieId"] for m in body["evidence"]["because_you_liked"]}
    assert cited and cited <= seen
    assert any(f.startswith("genre:") for f in body["evidence"]["shared_content_features"])
    assert client.get("/users/9999/recommendations/1/explanation").status_code == 404


def test_semantic_search_with_a_stub_encoder(engine, client, monkeypatch):
    from src import embeddings

    class Stub:
        def encode(self, texts, **_):
            return np.array([[1.0, 0.0] if "Drama" in t or "drama" in t else [0.0, 1.0] for t in texts])

    monkeypatch.setattr(embeddings, "CACHE_DIR", str(__import__("tempfile").mkdtemp()))
    engine._embeddings = embeddings.EmbeddingIndex(
        "stub",
        engine.data.item_ids,
        [f"{engine.movies.loc[i, 'title']} {engine.movies.loc[i, 'genres']}" for i in engine.data.item_ids],
        encoder=Stub(),
    )
    hits = client.get("/search", params={"q": "a slow drama", "top_k": 3}).json()
    assert all("Drama" in h["genres"] for h in hits)
    assert client.get("/search", params={"q": "x"}).status_code == 422

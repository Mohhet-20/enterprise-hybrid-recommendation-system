import pandas as pd
import pytest

from src.content_based import ContentBasedRecommender
from src.evaluation import average_precision_at_k, ndcg_at_k, precision_at_k, recall_at_k


def test_precision_and_recall_metrics():
    recommended = [1, 2, 3, 4, 5]
    relevant = [2, 4, 6]

    assert precision_at_k(recommended, relevant, 5) == 0.4
    assert recall_at_k(recommended, relevant, 5) == pytest.approx(2 / 3)


def test_map_and_ndcg_metrics():
    recommended = [2, 3, 4, 5, 6]
    relevant = [2, 4, 6]

    assert average_precision_at_k(recommended, relevant, 5) > 0.0
    assert ndcg_at_k(recommended, relevant, 5) <= 1.0


def test_content_based_similarity():
    movies = pd.DataFrame(
        {
            "movieId": [1, 2, 3],
            "title": ["A Space Odyssey", "Interstellar", "Romantic Comedy"],
            "genres": ["Sci-Fi|Adventure", "Sci-Fi|Drama", "Romance|Comedy"],
        }
    )
    recommender = ContentBasedRecommender(movies=movies)
    recommender.fit()
    results = recommender.get_similar_movies(1, top_k=2)
    assert len(results) == 2
    assert any(item["movieId"] == 2 for item in results)

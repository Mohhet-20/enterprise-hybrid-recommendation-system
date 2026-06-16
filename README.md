# Enterprise Hybrid Recommendation System

A production-style recommender architecture inspired by Netflix, Amazon, and YouTube.

## Overview

This project combines:
- Content-based filtering with TF-IDF metadata similarity
- Collaborative filtering with Surprise SVD matrix factorization
- Semantic search using Sentence Transformers
- Hybrid ranking across multiple signals
- Explainable recommendations and evaluation metrics
- FastAPI backend and Streamlit dashboard

## Project Structure

```
project/
├── config.yaml
├── data/
├── src/
│   ├── content_based.py
│   ├── collaborative.py
│   ├── embeddings.py
│   ├── evaluation.py
│   ├── explainability.py
│   ├── hybrid_engine.py
│   ├── ranking.py
│   ├── config.py
│   ├── logging_config.py
│   └── __init__.py
├── app/
│   ├── api.py
│   ├── app.py
│   └── streamlit_app.py
├── models/
├── results/
├── notebooks/
├── tests/
├── .gitignore
├── config.yaml
├── LICENSE
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Dataset

Required files:
- `data/movies.csv`
- `data/ratings.csv`
- Optional `data/tags.csv` for richer metadata

Download the MovieLens dataset and place the extracted CSV files into `data/`.

## Key Capabilities

- `get_similar_movies(movie_id)` through metadata similarity
- `recommend_for_user(user_id)` using collaborative filtering
- Semantic search over movie descriptions and tags
- Hybrid ranking with configurable weights
- Explainability for each recommendation
- Precision@K, Recall@K, MAP@K, and NDCG@K evaluation

## Setup

Install dependencies:

```powershell
cd f:\hybrid-recommendation-system
pip install -r requirements.txt
```

## Run the API

```powershell
uvicorn app.api:app --reload
```

Endpoints:
- `GET /` — health check
- `GET /recommend/{user_id}` — personalized recommendations
- `GET /similar/{movie_id}` — similar movies
- `GET /search?q=<query>` — semantic search
- `GET /explain/{user_id}/{movie_id}` — recommendation explanation

## Run the Streamlit Dashboard

```powershell
streamlit run app/streamlit_app.py
```

## Testing

Run tests with:

```powershell
pytest
```

## GitHub Readiness

- `.gitignore` protects local environments, dataset files, logs, and runtime artifacts.
- `LICENSE` provides clear open-source usage terms.
- `pyproject.toml` defines package metadata and dependency metadata.
- GitHub Actions workflow in `.github/workflows/python-ci.yml` runs tests on each push and pull request.

## Notes

- `config.yaml` defines dataset paths and hybrid weights.
- `src/logging_config.py` writes runtime logs to `results/enterprise_recommendation.log`.
- `notebooks/architecture.md` contains the high-level design and data flow.

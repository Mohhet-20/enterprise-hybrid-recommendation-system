# Hybrid Recommendation System

A top-N movie recommender on MovieLens 25M. It combines five ranking models with a leakage-free offline evaluation,
a FastAPI service and a Streamlit dashboard. Every number below was measured with the protocol in
[docs/evaluation.md](docs/evaluation.md).

## What it does

- **Personalised recommendations** for returning users from a hybrid of EASE^R and item-kNN. The weights were chosen
  on a validation window.
- **New-visitor recommendations from a handful of liked titles.** The models score a *history* rather than a stored
  user, so a new session is scored by fold-in, with no retraining and nothing stored.
- **Cold start.** Users with no usable history get recency-weighted popularity, and the response says so
  (`"strategy": "popularity_cold_start"`).
- **Similar movies** by collaborative similarity (rated positively by the same people) or by content (shared genres
  and tags).
- **Explanations that are exact.** The hybrid score is a weighted sum, so each component's share is reported and the
  shares add up to the score. Each explanation also cites the user's own liked movies that drive it, and the genres
  and tags the item shares with the user's profile.
- **Semantic search** over titles and genres with a sentence-transformer (optional dependency, cached on disk).

## Results (MovieLens 25M, held-out test window 2019-05-23 to 2019-11-21)

3,464 returning users; relevant = rated ≥ 4 after the cutoff; items already rated are never recommended.

| Model | NDCG@10 (95% CI) | Recall@20 | HitRate@10 | Catalog coverage@10 |
|-------|------------------|-----------|------------|---------------------|
| Hybrid (EASE 0.8 + item-kNN 0.2) | 0.0935 (0.0878 to 0.0994) | 0.1036 | 0.374 | 21.8% |
| EASE^R | 0.0931 (0.0874 to 0.0992) | 0.1033 | 0.369 | 21.5% |
| Popularity, 7-day half-life | 0.0851 (0.0796 to 0.0905) | 0.0839 | 0.309 | 2.8% |
| PureSVD | 0.0829 (0.0778 to 0.0881) | 0.0876 | 0.340 | 11.1% |
| Item-kNN | 0.0753 (0.0704 to 0.0803) | 0.0847 | 0.323 | 25.6% |
| Content (genres + tags) | 0.0547 (0.0507 to 0.0590) | 0.0595 | 0.248 | 26.5% |

The hybrid's advantage over EASE alone is not statistically significant (paired bootstrap +0.0003, 95% CI −0.0008 to
+0.0014), and it was not significantly better in two earlier periods either (data cut off in 2018 and 2017).
Recent popularity is a strong accuracy baseline on a temporal split but recommends from under 3% of the
catalog. [docs/evaluation.md](docs/evaluation.md) covers the full protocol, beyond-accuracy metrics, the cold-user
analysis (and why its high numbers are a MovieLens sign-up artifact) and the limitations.

## How it works

```
ratings.csv ──► parquet cache ──► training window (last 3 years) ──► catalog (items with ≥ 20 positives)
                                                │
                                   binary positives matrix X (users × items, rating ≥ 4)
                                                │
        ┌──────────────┬────────────┬───────────┼────────────┬─────────────────────┐
   Popularity      Item-kNN       EASE^R     PureSVD     Content TF-IDF (genres, tags)
 (half-life decay) (cosine, top-k) (closed form) (x·V·Vᵀ)    (profile cosine)
        └──────────────┴────────────┴─────┬─────┴────────────┴─────────────────────┘
                     per-user z-score, weighted sum (weights from the validation fold)
                                          │
                   mask already-rated items ─► top-k ─► additive contributions + evidence
```

| Module | Responsibility |
|--------|----------------|
| `src/data.py` | Loading (parquet cache), global temporal split, catalog selection, sparse matrices, held-out relevance |
| `src/models.py` | Popularity, ItemKNN, EASE, PureSVD, ContentProfile, Hybrid; `top_k`; weight grid |
| `src/experiment.py` | Evaluation folds, warm and cold users, batched scoring |
| `src/evaluation.py` | Ranking metrics, coverage, novelty, diversity, bootstrap and paired-bootstrap intervals |
| `src/hybrid_engine.py` | Serving: fits on the latest window; recommendations, fold-in, similar movies, explanations, search |
| `src/embeddings.py` | Sentence-transformer index with an on-disk cache |
| `app/api.py` | FastAPI app (`create_app`), Pydantic schemas |
| `app/streamlit_app.py` | Dashboard |
| `scripts/benchmark.py` | Offline protocol: tune on validation, refit and report on test |
| `src/cold_start.py`, `scripts/cold_start_items.py` | Item cold start: ranking titles outside the catalog |

## Setup

Python 3.11 or newer. Download [MovieLens 25M](https://grouplens.org/datasets/movielens/25m/) and put `movies.csv`,
`ratings.csv` and `tags.csv` in `data/` (the folder is not tracked).

```bash
python -m venv venv && source venv/bin/activate     # Windows: venv\Scripts\activate
pip install -r requirements.txt                     # core
pip install -r requirements-semantic.txt            # optional: semantic search (installs PyTorch)
```

The first load converts `ratings.csv` to a parquet cache in `data/cache/`. Fitting every model on the last three
years (2.06M positives, 6,220 items) then takes about 10 s.

## Run

```bash
uvicorn app.api:app                  # API on :8000, OpenAPI docs at /docs
streamlit run app/streamlit_app.py   # dashboard
python scripts/benchmark.py          # offline evaluation (about 8 minutes), writes reports/benchmark_ml25m.json
```

| Endpoint | Purpose |
|----------|---------|
| `GET /health` | Liveness and whether the model is loaded |
| `GET /model` | Training window, catalog size, weights, hyperparameters, test-fold NDCG of each model |
| `GET /users/{id}/recommendations?top_k=` | Hybrid recommendations, or popularity for users with no history |
| `POST /recommendations` `{"movie_ids": [...], "top_k": 10}` | Recommendations for an anonymous list of liked movies |
| `GET /movies/{id}/similar?method=collaborative\|content` | Similar movies (404 if not in the recommendable catalog) |
| `GET /users/{id}/recommendations/{movie_id}/explanation` | Score decomposition, rank and supporting evidence |
| `GET /search?q=` | Semantic search (503 if the optional dependency is not installed) |

## Tests

```bash
pip install -r requirements-dev.txt
ruff check . && pytest -q
```

The tests run on a small synthetic dataset with planted taste clusters, so they need neither MovieLens nor PyTorch.
They cover:

- that the split and the content features cannot see held-out data;
- EASE against a per-column ridge regression solved directly;
- that each model recommends unseen items from the right cluster;
- the evaluation (including a regression test for an earlier bug where relevance came from training ratings);
- bootstrap intervals and exact additive explanations;
- every API endpoint, including its error codes.

## Limitations

These are evaluated offline on one public dataset, with no online feedback. Titles with fewer than 20 positives are
outside the serving catalog. An offline check shows that content plus release year can rank them better than chance
(NDCG@10 0.005 against 0.0002 for random), but serving does not use it yet. Details are in
[docs/evaluation.md](docs/evaluation.md#limitations).

## License

MIT. MovieLens data is subject to the [GroupLens terms of use](https://grouplens.org/datasets/movielens/) and is
not redistributed here.

# Architecture Diagram

This project is built as a modular enterprise recommendation engine with the following layers:

1. Data ingestion
   - Movie metadata
   - User ratings
   - Optional tags and genres

2. Feature systems
   - Content-based filtering (TF-IDF)
   - Collaborative filtering (SVD)
   - Semantic embeddings (Sentence Transformers)

3. Hybrid ranking
   - Final score = 0.4 * collaborative + 0.3 * content + 0.2 * embedding + 0.1 * popularity

4. Explainability
   - Genre overlap
   - Similar user preferences
   - Semantic match
   - Popularity contribution

5. Application layer
   - FastAPI backend
   - Streamlit dashboard

## Data Flow

- `data/` stores raw movie and rating files.
- `src/config.py` resolves file paths and weights.
- `src/content_based.py` generates genre and metadata similarity.
- `src/collaborative.py` trains the SVD recommender.
- `src/embeddings.py` builds semantic movie embeddings.
- `src/ranking.py` fuses multiple scores into a final ranking.
- `src/explainability.py` constructs human-readable reasons.
- `src/hybrid_engine.py` orchestrates component initialization and serving.
- `app/api.py` exposes REST endpoints.
- `app/streamlit_app.py` delivers a multi-page UI.

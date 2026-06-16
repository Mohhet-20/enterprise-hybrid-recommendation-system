import os
import sys
from typing import Optional

import streamlit as st

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from src.hybrid_engine import HybridRecommendationEngine
from src.logging_config import logger

engine = HybridRecommendationEngine()
engine.initialize()


def home_page() -> None:
    st.title("Enterprise Hybrid Recommendation System")
    st.markdown(
        """
        This demo presents a production-style hybrid recommender built with:
        - TF-IDF content similarity
        - SVD collaborative filtering
        - Sentence Transformer semantic embeddings
        - Rank fusion and explainability
        - FastAPI backend and Streamlit frontend
        """
    )
    st.write("Dataset summary:")
    st.metric("Movies", len(engine.movies))
    st.metric("Ratings", len(engine.ratings))
    st.write("Weights:")
    st.write(engine.rank_engine.weights)


def user_recommendations_page() -> None:
    st.header("User Recommendations")
    user_id = st.number_input("User ID", min_value=1, value=1)
    top_k = st.slider("Top-K", min_value=5, max_value=50, value=10)
    if st.button("Generate Recommendations"):
        with st.spinner("Computing hybrid recommendations..."):
            recommendations = engine.recommend_for_user(int(user_id), top_k=top_k)
            if not recommendations:
                st.warning("No recommendations were generated for this user.")
                return
            st.write("### Recommended Movies")
            st.table(recommendations)


def similar_movies_page() -> None:
    st.header("Similar Movies Explorer")
    movie_options = engine.movies["title"].sort_values().tolist()
    selected_title = st.selectbox("Choose a movie", movie_options)
    if st.button("Find Similar Movies"):
        movie_row = engine.movies[engine.movies["title"] == selected_title].iloc[0]
        with st.spinner("Finding similar movies..."):
            results = engine.get_similar_movies(int(movie_row.movieId), top_k=10)
            st.table(results)


def semantic_search_page() -> None:
    st.header("Semantic Search")
    query = st.text_input("Search query", value="space exploration science fiction")
    top_k = st.slider("Top-K results", min_value=5, max_value=20, value=10)
    if st.button("Search"):
        with st.spinner("Searching semantic space..."):
            results = engine.semantic_search(query, top_k=top_k)
            st.table(results)


def explanation_page() -> None:
    st.header("Recommendation Explanation")
    user_id = st.number_input("User ID", min_value=1, value=1, key="explain_user")
    selected_title = st.selectbox("Movie title", engine.movies["title"].sort_values().tolist(), key="explain_movie")
    if st.button("Explain Recommendation"):
        movie_row = engine.movies[engine.movies["title"] == selected_title].iloc[0]
        with st.spinner("Building explanation..."):
            explanation = engine.explain(int(user_id), int(movie_row.movieId))
            st.json(explanation)


def evaluation_dashboard_page() -> None:
    st.header("Evaluation Dashboard")
    st.write("This dashboard reports Precision, Recall, MAP, and NDCG for sample recommendation results.")
    user_id = st.number_input("Evaluation user ID", min_value=1, value=1, key="eval_user")
    top_k = st.selectbox("Evaluation K", [5, 10, 20])
    if st.button("Run Evaluation"):
        with st.spinner("Computing evaluation metrics..."):
            report = engine.evaluate_user(user_id, top_k=top_k)
            st.json(report)


def main() -> None:
    st.set_page_config(page_title="Enterprise Hybrid Recommender", layout="wide")
    page = st.sidebar.selectbox(
        "Navigation",
        [
            "Home",
            "User Recommendations",
            "Similar Movies Explorer",
            "Semantic Search",
            "Recommendation Explanation",
            "Evaluation Dashboard",
        ],
    )

    if page == "Home":
        home_page()
    elif page == "User Recommendations":
        user_recommendations_page()
    elif page == "Similar Movies Explorer":
        similar_movies_page()
    elif page == "Semantic Search":
        semantic_search_page()
    elif page == "Recommendation Explanation":
        explanation_page()
    elif page == "Evaluation Dashboard":
        evaluation_dashboard_page()
    else:
        st.error("Page not found.")


if __name__ == "__main__":
    main()

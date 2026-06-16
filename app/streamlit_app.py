import os
import sys

import streamlit as st

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from src.hybrid_engine import HybridRecommendationEngine

engine = HybridRecommendationEngine()
engine.initialize()


def home_page() -> None:
    st.title("Enterprise Hybrid Recommendation System")
    st.markdown(
        """
        ## Production-Oriented Recommender Demo

        This project combines:
        - content-based filtering with TF-IDF
        - collaborative filtering with SVD
        - semantic search with sentence embeddings
        - hybrid ranking and explainability
        """
    )
    st.write("### Dataset summary")
    st.metric("Movies", len(engine.movies))
    st.metric("Ratings", len(engine.ratings))
    st.write("### Model weights")
    st.json(engine.rank_engine.weights)


def user_recommendations_page() -> None:
    st.header("User Recommendations")
    user_id = st.number_input("User ID", min_value=1, value=1)
    top_k = st.slider("Top-K", min_value=5, max_value=50, value=10)
    if st.button("Generate Recommendations"):
        with st.spinner("Computing personalized recommendations..."):
            recommendations = engine.recommend_for_user(int(user_id), top_k=top_k)
            st.write("### Recommended Movies")
            st.dataframe(recommendations)


def similar_movies_page() -> None:
    st.header("Similar Movies Explorer")
    title_options = engine.movies["title"].sort_values().tolist()
    selected_title = st.selectbox("Select a movie", title_options)
    if st.button("Find Similar Movies"):
        selected_movie = engine.movies[engine.movies["title"] == selected_title].iloc[0]
        with st.spinner("Searching for similar movies..."):
            results = engine.get_similar_movies(int(selected_movie.movieId), top_k=10)
            st.dataframe(results)


def semantic_search_page() -> None:
    st.header("Semantic Search")
    query = st.text_input("Search query", value="space exploration science fiction")
    top_k = st.slider("Results", min_value=5, max_value=20, value=10)
    if st.button("Search"):
        with st.spinner("Running semantic retrieval..."):
            results = engine.semantic_search(query, top_k=top_k)
            st.dataframe(results)


def explanation_page() -> None:
    st.header("Recommendation Explanation")
    user_id = st.number_input("User ID", min_value=1, value=1, key="explain_user")
    title_options = engine.movies["title"].sort_values().tolist()
    selected_title = st.selectbox("Movie title", title_options, key="explain_title")
    if st.button("Explain"):
        selected_movie = engine.movies[engine.movies["title"] == selected_title].iloc[0]
        with st.spinner("Building explanation..."):
            explanation = engine.explain(int(user_id), int(selected_movie.movieId))
            st.json(explanation)


def evaluation_dashboard_page() -> None:
    st.header("Evaluation Dashboard")
    user_id = st.number_input("User ID", min_value=1, value=1, key="eval_user")
    top_k = st.selectbox("Top K", [5, 10, 20], key="eval_top_k")
    if st.button("Evaluate"):
        with st.spinner("Computing evaluation metrics..."):
            report = engine.evaluate_user(int(user_id), top_k=top_k)
            st.json(report)


def main() -> None:
    st.set_page_config(page_title="Enterprise Recommender", layout="wide")
    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Select a page",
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
        st.error("Unknown page selected.")


if __name__ == "__main__":
    main()

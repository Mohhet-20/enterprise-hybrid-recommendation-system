"""Analyst dashboard for the hybrid recommender. Run: ``streamlit run app/streamlit_app.py``."""

import json
import os
import sys

import pandas as pd
import streamlit as st

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from src.hybrid_engine import BENCHMARK_REPORT, HybridRecommendationEngine, NotFound  # noqa: E402

COMPONENT_LABELS = {
    "ease": "EASE (item-item regression)",
    "item_knn": "Item-kNN (co-rating similarity)",
    "pure_svd": "PureSVD (latent factors)",
    "content": "Content (genres and tags)",
    "popularity": "Recent popularity",
}


@st.cache_resource(show_spinner="Fitting models on the most recent training window...")
def get_engine() -> HybridRecommendationEngine:
    return HybridRecommendationEngine().initialize()


def catalog_options(engine: HybridRecommendationEngine) -> dict:
    movies = engine.movies.loc[engine.data.item_ids]
    return dict(zip(movies["title"], movies["movieId"].astype(int), strict=True))


def ranked_table(items: list) -> pd.DataFrame:
    rows = []
    for rank, item in enumerate(items, start=1):
        row = {
            "rank": rank,
            "movieId": item["movieId"],
            "title": item["title"],
            "genres": ", ".join(item["genres"]),
            "score": item["score"],
        }
        row.update({COMPONENT_LABELS.get(k, k): v for k, v in item["contributions"].items()})
        rows.append(row)
    return pd.DataFrame(rows)


def show_recommendations(result: dict) -> None:
    if result["strategy"] == "popularity_cold_start":
        st.info("No usable history, so these are the most popular recent titles (not personalised).")
    if result.get("ignored_movie_ids"):
        st.caption(f"Ignored (not in the recommendable catalog): {result['ignored_movie_ids']}")
    table = ranked_table(result["items"])
    st.dataframe(table, hide_index=True, use_container_width=True)
    if result["strategy"] == "hybrid" and not table.empty:
        st.caption("Each component column is that model's additive share of the score; the shares sum to the score.")
        contrib = table.set_index("title")[[c for c in table.columns if c in COMPONENT_LABELS.values()]]
        st.bar_chart(contrib, horizontal=True)


def model_page(engine: HybridRecommendationEngine) -> None:
    st.header("Model and offline evaluation")
    info = engine.model_info()
    window = info["window"]
    cols = st.columns(4)
    cols[0].metric("Training window", f"{window['train_start']} to {window['train_end']}")
    cols[1].metric("Recommendable movies", f"{window['catalog_items']:,}")
    cols[2].metric("Users", f"{window['users']:,}")
    cols[3].metric("Positive ratings", f"{window['positives']:,}")
    st.subheader("Hybrid weights (chosen on the validation fold)")
    st.dataframe(
        pd.DataFrame(
            {
                "component": [COMPONENT_LABELS.get(k, k) for k in info["weights"]],
                "weight": list(info["weights"].values()),
            }
        ),
        hide_index=True,
    )
    if not os.path.exists(BENCHMARK_REPORT):
        st.warning("No benchmark report found. Run `python scripts/benchmark.py` to produce one.")
        return
    with open(BENCHMARK_REPORT, encoding="utf-8") as fh:
        report = json.load(fh)
    test = report["test"]
    st.subheader("Held-out test window")
    st.caption(
        f"Global temporal split: trained on ratings before {test['fold']['cutoff']}, evaluated on "
        f"{test['fold']['evaluated_warm_users']:,} returning users' ratings >= 4 from {test['fold']['cutoff']} to "
        f"{test['fold']['end']}. 95% intervals are user-level bootstrap."
    )
    rows = []
    for name, m in test["models"].items():
        ci = m["ndcg@10_ci95"]
        rows.append(
            {
                "model": COMPONENT_LABELS.get(name, name),
                "NDCG@10": m["metrics"]["ndcg@10"],
                "95% CI": f"{ci['low']:.4f} to {ci['high']:.4f}",
                "Recall@20": m["metrics"]["recall@20"],
                "HitRate@10": m["metrics"]["hit_rate@10"],
                "Coverage@10": m["metrics"]["coverage@10"],
                "Novelty@10 (bits)": m["metrics"]["novelty@10"],
            }
        )
    st.dataframe(pd.DataFrame(rows).sort_values("NDCG@10", ascending=False), hide_index=True)


def user_page(engine: HybridRecommendationEngine) -> None:
    st.header("Recommendations for a user")
    user_id = st.number_input("User ID", min_value=1, value=int(engine.data.user_ids[0]), step=1)
    top_k = st.slider("How many", 5, 50, 10)
    show_recommendations(engine.recommend_for_user(int(user_id), top_k=top_k))


def session_page(engine: HybridRecommendationEngine) -> None:
    st.header("New visitor: pick movies you like")
    st.caption("The models score a history directly (fold-in), so no account or retraining is needed.")
    options = catalog_options(engine)
    picked = st.multiselect("Movies you liked", sorted(options))
    if picked:
        show_recommendations(engine.recommend_for_history([options[t] for t in picked], top_k=10))


def similar_page(engine: HybridRecommendationEngine) -> None:
    st.header("Similar movies")
    options = catalog_options(engine)
    title = st.selectbox("Movie", sorted(options))
    method = st.radio(
        "Similarity",
        ["collaborative", "content"],
        horizontal=True,
        help="Collaborative: rated positively by the same people. Content: shares genres and tags.",
    )
    results = engine.similar_movies(options[title], top_k=10, method=method)
    if not results:
        st.info("No similar movies with a positive similarity.")
    st.dataframe(pd.DataFrame(results), hide_index=True, use_container_width=True)


def explanation_page(engine: HybridRecommendationEngine) -> None:
    st.header("Why was this recommended?")
    user_id = st.number_input("User ID", min_value=1, value=int(engine.data.user_ids[0]), step=1, key="xu")
    recs = engine.recommend_for_user(int(user_id), top_k=20)
    if recs["strategy"] != "hybrid":
        st.info("This user has no positive ratings in the training window, so recommendations are not personalised.")
        return
    choice = st.selectbox("Recommended movie", [f"{m['title']} ({m['movieId']})" for m in recs["items"]])
    movie_id = int(choice.rsplit("(", 1)[1].rstrip(")"))
    try:
        exp = engine.explain(int(user_id), movie_id)
    except NotFound as exc:
        st.error(str(exc))
        return
    st.metric("Rank among unseen movies", exp["rank_among_unseen"])
    st.bar_chart(pd.Series({COMPONENT_LABELS.get(k, k): v for k, v in exp["contributions"].items()}), horizontal=True)
    liked = exp["evidence"]["because_you_liked"]
    if liked:
        st.write("**Because you liked:** " + ", ".join(m["title"] for m in liked))
    if exp["evidence"]["shared_content_features"]:
        features = [f.split(":", 1)[1] for f in exp["evidence"]["shared_content_features"]]
        st.write("**Shared genres/tags:** " + ", ".join(features))


def search_page(engine: HybridRecommendationEngine) -> None:
    st.header("Semantic search")
    query = st.text_input("Describe what you want to watch", value="space exploration")
    if query.strip():
        try:
            st.dataframe(
                pd.DataFrame(engine.semantic_search(query, top_k=10)), hide_index=True, use_container_width=True
            )
        except ImportError:
            st.error("sentence-transformers is not installed; semantic search is unavailable.")


PAGES = {
    "Model and evaluation": model_page,
    "User recommendations": user_page,
    "New visitor": session_page,
    "Similar movies": similar_page,
    "Explanations": explanation_page,
    "Semantic search": search_page,
}


def main() -> None:
    st.set_page_config(page_title="Hybrid Recommender", layout="wide")
    page = st.sidebar.radio("Page", list(PAGES))
    PAGES[page](get_engine())


if __name__ == "__main__":
    main()

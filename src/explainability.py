from typing import Dict, List

import pandas as pd


def _normalize_score(score: float) -> float:
    return round(score, 4)


class ExplainabilityEngine:
    def __init__(
        self,
        movies: pd.DataFrame,
    ) -> None:
        self.movies = movies

    def _movie_genres(self, movie_id: int) -> List[str]:
        movie = self.movies[self.movies["movieId"] == movie_id]
        if movie.empty:
            return []
        genres = movie.iloc[0]["genres"]
        return [genre.strip() for genre in str(genres).split("|") if genre.strip()]

    def _liked_genre_overlap(self, user_liked_ids: List[int], candidate_genres: List[str]) -> List[str]:
        liked_genres = []
        for liked_id in user_liked_ids:
            liked_genres.extend(self._movie_genres(liked_id))
        overlap = set(candidate_genres).intersection(set(liked_genres))
        return sorted(overlap)

    def explain_candidate(
        self,
        user_id: int,
        candidate: Dict[str, object],
        liked_movie_ids: List[int],
    ) -> Dict[str, object]:
        candidate_id = int(candidate["movieId"])
        reasons: List[str] = []
        details: Dict[str, object] = {
            "final_score": _normalize_score(candidate.get("final_score", 0.0)),
            "content_score": _normalize_score(candidate.get("content_score", 0.0)),
            "collaborative_score": _normalize_score(candidate.get("collaborative_score", 0.0)),
            "embedding_score": _normalize_score(candidate.get("embedding_score", 0.0)),
            "popularity_score": _normalize_score(candidate.get("popularity_score", 0.0)),
        }

        candidate_genres = self._movie_genres(candidate_id)
        if details["content_score"] >= 0.25:
            overlap = self._liked_genre_overlap(liked_movie_ids, candidate_genres)
            if overlap:
                reasons.append(f"Similar genres: {', '.join(overlap)}")
            else:
                reasons.append("Similar metadata and genre profile to movies you liked.")

        if details["collaborative_score"] >= 0.5:
            reasons.append("Users with similar preferences rated this movie highly.")

        if details["embedding_score"] >= 0.2:
            reasons.append("The movie has a strong semantic match to your taste.")

        if details["popularity_score"] >= 0.6:
            reasons.append("This movie is popular and frequently enjoyed by other viewers.")

        if not reasons:
            reasons.append("This recommendation is generated from the combined hybrid ranking model.")

        return {
            "movieId": candidate_id,
            "title": candidate.get("title", "Unknown"),
            "userId": user_id,
            "reasons": reasons,
            "details": details,
        }

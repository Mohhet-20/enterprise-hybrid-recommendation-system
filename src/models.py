"""Top-N recommendation models over implicit positive feedback.

Every model exposes the same two calls:

* ``fit(data)`` with an :class:`~src.data.InteractionMatrix` (users x items positives), and
* ``score(rows)`` with a CSR matrix of user histories over the same item columns, returning a dense
  ``(n_rows, n_items)`` float32 array.

Because scoring takes a *history* rather than a user id, every model except popularity can score a user who was not
in the training data (fold-in): a new sign-up, or an anonymous session that has only liked a few titles.

References: Steck, "Embarrassingly Shallow Autoencoders for Sparse Data" (WWW 2019) for EASE^R; Cremonesi, Koren &
Turrin, "Performance of Recommender Algorithms on Top-N Recommendation Tasks" (RecSys 2010) for PureSVD; Sarwar et al.
(WWW 2001) for item-based neighbourhoods.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.utils.extmath import randomized_svd

from src.data import DAY_SECONDS, InteractionMatrix


def gram_matrix(positives: sparse.csr_matrix) -> np.ndarray:
    """Dense item x item co-occurrence counts X^T X (float64)."""
    x = positives.astype(np.float64)
    return np.asarray((x.T @ x).toarray())


class Recommender:
    name = "base"

    def fit(self, data: InteractionMatrix, gram: Optional[np.ndarray] = None) -> "Recommender":
        raise NotImplementedError

    def score(self, rows: sparse.csr_matrix) -> np.ndarray:
        raise NotImplementedError


class Popularity(Recommender):
    """Positive-interaction counts in the training window, optionally decayed with a half-life (in days) counted
    back from the cutoff, so that what is popular *now* outranks what was popular three years ago."""

    def __init__(self, half_life_days: Optional[float] = None) -> None:
        self.half_life_days = half_life_days
        self.name = "popularity" if half_life_days is None else f"popularity_hl{half_life_days:g}"
        self.item_scores: Optional[np.ndarray] = None

    def fit(self, data: InteractionMatrix, gram: Optional[np.ndarray] = None) -> "Popularity":
        x = data.positives
        if self.half_life_days is None or data.positive_timestamps is None or x.nnz == 0:
            scores = np.asarray(x.sum(axis=0)).ravel()
        else:
            reference = float(data.positive_timestamps.max())
            age_days = (reference - data.positive_timestamps) / DAY_SECONDS
            weights = np.power(0.5, age_days / float(self.half_life_days))
            weighted = sparse.csr_matrix((weights, x.indices, x.indptr), shape=x.shape)
            scores = np.asarray(weighted.sum(axis=0)).ravel()
        self.item_scores = scores.astype(np.float32)
        return self

    def score(self, rows: sparse.csr_matrix) -> np.ndarray:
        return np.broadcast_to(self.item_scores, (rows.shape[0], len(self.item_scores))).copy()


class ItemKNN(Recommender):
    """Item-based neighbourhood: cosine similarity between item columns with shrinkage, pruned to the
    ``neighbours`` most similar items per target item."""

    name = "item_knn"

    def __init__(self, neighbours: int = 200, shrinkage: float = 10.0) -> None:
        self.neighbours = neighbours
        self.shrinkage = shrinkage
        self.similarity: Optional[sparse.csr_matrix] = None

    def fit(self, data: InteractionMatrix, gram: Optional[np.ndarray] = None) -> "ItemKNN":
        g = gram_matrix(data.positives) if gram is None else gram
        norms = np.sqrt(np.diag(g))
        sim = g / (np.outer(norms, norms) + self.shrinkage + 1e-12)
        np.fill_diagonal(sim, 0.0)
        n = sim.shape[0]
        k = min(self.neighbours, n - 1)
        if k <= 0:
            self.similarity = sparse.csr_matrix((n, n), dtype=np.float32)
            return self
        # keep the top-k sources j for each target column i
        top = np.argpartition(-sim, k - 1, axis=0)[:k, :]
        cols = np.broadcast_to(np.arange(n), top.shape)
        vals = sim[top, cols]
        keep = vals > 0
        self.similarity = sparse.csr_matrix((vals[keep].astype(np.float32), (top[keep], cols[keep])), shape=(n, n))
        return self

    def score(self, rows: sparse.csr_matrix) -> np.ndarray:
        return np.asarray((rows @ self.similarity).toarray(), dtype=np.float32)


class EASE(Recommender):
    """EASE^R: closed-form item-item linear model B = argmin ||X - XB||^2 + lambda ||B||^2 s.t. diag(B) = 0,
    whose solution is B = -P / diag(P) with P = (X^T X + lambda I)^-1."""

    name = "ease"

    def __init__(self, l2: float = 500.0) -> None:
        self.l2 = l2
        self.weights: Optional[np.ndarray] = None

    def fit(self, data: InteractionMatrix, gram: Optional[np.ndarray] = None) -> "EASE":
        g = (gram_matrix(data.positives) if gram is None else gram).copy()
        g[np.diag_indices_from(g)] += self.l2
        p = np.linalg.inv(g)
        b = -p / np.diag(p)[None, :]
        np.fill_diagonal(b, 0.0)
        self.weights = b.astype(np.float32)
        return self

    def score(self, rows: sparse.csr_matrix) -> np.ndarray:
        return np.asarray(rows @ self.weights, dtype=np.float32)


class PureSVD(Recommender):
    """Truncated SVD of the binary user-item matrix; a history x is scored by x V V^T (fold-in)."""

    name = "pure_svd"

    def __init__(self, factors: int = 128, seed: int = 7) -> None:
        self.factors = factors
        self.seed = seed
        self.item_factors: Optional[np.ndarray] = None

    def fit(self, data: InteractionMatrix, gram: Optional[np.ndarray] = None) -> "PureSVD":
        k = max(1, min(self.factors, min(data.positives.shape) - 1))
        _, _, vt = randomized_svd(data.positives.astype(np.float32), n_components=k, random_state=self.seed)
        self.item_factors = vt.T.astype(np.float32)
        return self

    def score(self, rows: sparse.csr_matrix) -> np.ndarray:
        v = self.item_factors
        return np.asarray((rows @ v) @ v.T, dtype=np.float32)


def item_feature_matrix(
    movies: pd.DataFrame, tags: pd.DataFrame, item_ids: Sequence[int], before: Optional[int] = None
) -> tuple[sparse.csr_matrix, List[str]]:
    """TF-IDF item features from genres and user tags (each tag phrase is one token).

    Only tags applied before ``before`` are used, so the content model cannot see tagging activity from the
    evaluation window.
    """
    if before is not None and not tags.empty:
        tags = tags[tags["timestamp"] < before]
    tag_docs = tags.groupby("movieId")["tag"].agg(list) if not tags.empty else pd.Series(dtype=object)
    genres = movies.set_index("movieId")["genres"]
    docs: List[List[str]] = []
    for item in item_ids:
        tokens = [
            f"genre:{g.strip().lower()}"
            for g in str(genres.get(item, "")).split("|")
            if g.strip() and g != "(no genres listed)"
        ]
        tokens += [f"tag:{t}" for t in tag_docs.get(item, [])]
        docs.append(tokens)
    vectorizer = TfidfVectorizer(analyzer=lambda doc: doc, min_df=2, sublinear_tf=True, norm="l2")
    try:
        features = vectorizer.fit_transform(docs)
        names = vectorizer.get_feature_names_out().tolist()
    except ValueError:  # every document empty
        features, names = sparse.csr_matrix((len(item_ids), 0), dtype=np.float64), []
    return features.tocsr().astype(np.float32), names


class ContentProfile(Recommender):
    """Content-based: a user's profile is the sum of the TF-IDF vectors of items they liked; candidates are scored
    by cosine similarity to it. Works for items nobody has interacted with yet (item cold start)."""

    name = "content"

    def __init__(self, features: sparse.csr_matrix, feature_names: Sequence[str]) -> None:
        self.features = features
        self.feature_names = list(feature_names)

    def fit(self, data: InteractionMatrix, gram: Optional[np.ndarray] = None) -> "ContentProfile":
        if self.features.shape[0] != data.n_items:
            raise ValueError("item features do not match the catalog")
        return self

    def profiles(self, rows: sparse.csr_matrix) -> sparse.csr_matrix:
        return (rows @ self.features).tocsr()

    def score(self, rows: sparse.csr_matrix) -> np.ndarray:
        profile = self.profiles(rows)
        norms = np.sqrt(np.asarray(profile.multiply(profile).sum(axis=1))).ravel()
        scores = np.asarray((profile @ self.features.T).toarray(), dtype=np.float32)
        return scores / (norms[:, None] + 1e-12)


def standardise_rows(scores: np.ndarray) -> np.ndarray:
    """Per-user z-scores so that components on different scales can be added."""
    mean = scores.mean(axis=1, keepdims=True)
    std = scores.std(axis=1, keepdims=True)
    return (scores - mean) / np.where(std > 0, std, 1.0)


class Hybrid(Recommender):
    """Weighted sum of per-user standardised component scores. Because the fusion is additive, each component's
    share of an item's score (weight x standardised score) is an exact decomposition, which is what the
    explanations report."""

    name = "hybrid"

    def __init__(self, components: Mapping[str, Recommender], weights: Mapping[str, float]) -> None:
        unknown = set(weights) - set(components)
        if unknown:
            raise ValueError(f"weights for unknown components: {sorted(unknown)}")
        self.components = dict(components)
        self.weights = {name: float(w) for name, w in weights.items() if w}

    def fit(self, data: InteractionMatrix, gram: Optional[np.ndarray] = None) -> "Hybrid":
        for name in self.weights:
            self.components[name].fit(data, gram)
        return self

    def component_scores(self, rows: sparse.csr_matrix) -> Dict[str, np.ndarray]:
        return {name: standardise_rows(self.components[name].score(rows)) for name in self.weights}

    @staticmethod
    def combine(standardised: Mapping[str, np.ndarray], weights: Mapping[str, float]) -> np.ndarray:
        total: Optional[np.ndarray] = None
        for name, w in weights.items():
            if not w:
                continue
            part = w * standardised[name]
            total = part if total is None else total + part
        if total is None:
            raise ValueError("all weights are zero")
        return total

    def score(self, rows: sparse.csr_matrix) -> np.ndarray:
        return self.combine(self.component_scores(rows), self.weights)


def top_k(scores: np.ndarray, k: int, exclude: Optional[sparse.csr_matrix] = None) -> np.ndarray:
    """Column indices of the k best items per row, best first; ``exclude`` (rows x items) masks seen items."""
    scores = np.array(scores, dtype=np.float32, copy=True)
    if exclude is not None and exclude.nnz:
        coo = exclude.tocoo()
        scores[coo.row, coo.col] = -np.inf
    k = min(k, scores.shape[1])
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, part, axis=1), axis=1, kind="stable")
    return np.take_along_axis(part, order, axis=1)


def weight_grid(names: Sequence[str], step: float) -> Iterable[Dict[str, float]]:
    """All weight vectors on the simplex with the given step (non-negative, summing to 1)."""
    units = int(round(1 / step))

    def rec(i: int, remaining: int) -> Iterable[List[int]]:
        if i == len(names) - 1:
            yield [remaining]
            return
        for v in range(remaining + 1):
            for rest in rec(i + 1, remaining - v):
                yield [v] + rest

    for combo in rec(0, units):
        yield {n: c / units for n, c in zip(names, combo, strict=True)}


@dataclass
class ModelSpec:
    """A named factory, so the benchmark can refit the same configuration on a different window."""

    name: str
    build: Callable[[], Recommender]

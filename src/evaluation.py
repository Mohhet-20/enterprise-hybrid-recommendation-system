from typing import Dict, List, Sequence

import numpy as np


def precision_at_k(recommended: Sequence[int], relevant: Sequence[int], k: int) -> float:
    if k <= 0:
        return 0.0
    recommended_set = set(recommended[:k])
    relevant_set = set(relevant)
    return float(len(recommended_set & relevant_set)) / float(k)


def recall_at_k(recommended: Sequence[int], relevant: Sequence[int], k: int) -> float:
    if not relevant or k <= 0:
        return 0.0
    recommended_set = set(recommended[:k])
    relevant_set = set(relevant)
    return float(len(recommended_set & relevant_set)) / float(len(relevant_set))


def average_precision_at_k(recommended: Sequence[int], relevant: Sequence[int], k: int) -> float:
    if k <= 0:
        return 0.0
    score = 0.0
    hits = 0
    relevant_set = set(relevant)
    for index, item in enumerate(recommended[:k], start=1):
        if item in relevant_set:
            hits += 1
            score += hits / index
    return score / min(len(relevant_set), k) if relevant_set else 0.0


def dcg_at_k(recommended: Sequence[int], relevant: Sequence[int], k: int) -> float:
    dcg = 0.0
    relevant_set = set(relevant)
    for index, item in enumerate(recommended[:k], start=1):
        if item in relevant_set:
            dcg += 1.0 / np.log2(index + 1)
    return dcg


def idcg_at_k(relevant: Sequence[int], k: int) -> float:
    ideal_hits = min(len(relevant), k)
    return sum(1.0 / np.log2(i + 1) for i in range(1, ideal_hits + 1))


def ndcg_at_k(recommended: Sequence[int], relevant: Sequence[int], k: int) -> float:
    ideal = idcg_at_k(relevant, k)
    if ideal == 0:
        return 0.0
    return dcg_at_k(recommended, relevant, k) / ideal


def evaluation_report(recommended: Sequence[int], relevant: Sequence[int], k_values: List[int]):
    report = {}
    for k in k_values:
        report[k] = {
            "precision": precision_at_k(recommended, relevant, k),
            "recall": recall_at_k(recommended, relevant, k),
            "map": average_precision_at_k(recommended, relevant, k),
            "ndcg": ndcg_at_k(recommended, relevant, k),
        }
    return report


def hit_rate_at_k(recommended: Sequence[int], relevant: Sequence[int], k: int) -> float:
    if k <= 0 or not relevant:
        return 0.0
    return 1.0 if set(recommended[:k]) & set(relevant) else 0.0


RANKING_METRICS = {
    "precision": precision_at_k,
    "recall": recall_at_k,
    "map": average_precision_at_k,
    "ndcg": ndcg_at_k,
    "hit_rate": hit_rate_at_k,
}


def per_user_metrics(
    recommendations: Dict[int, Sequence[int]], relevant: Dict[int, Sequence[int]], k_values: Sequence[int]
) -> Dict[str, np.ndarray]:
    """metric@k -> array over users (users ordered as in ``recommendations``). Every user must have at least one
    relevant held-out item; relevant items outside the model's catalog stay in the denominator, so a model is
    charged for what it cannot recommend."""
    users = list(recommendations)
    out: Dict[str, np.ndarray] = {}
    for k in k_values:
        for name, fn in RANKING_METRICS.items():
            out[f"{name}@{k}"] = np.array(
                [fn(list(recommendations[u]), list(relevant[u]), k) for u in users], dtype=np.float64
            )
    return out


def beyond_accuracy(
    recommendations: Dict[int, Sequence[int]],
    k: int,
    catalog_size: int,
    item_popularity: Dict[int, float],
    item_genres: Dict[int, frozenset],
) -> Dict[str, float]:
    """Catalog coverage, novelty (mean self-information -log2 p(i) of recommended items, p from training
    popularity) and intra-list diversity (1 - mean pairwise genre Jaccard similarity)."""
    lists = [list(items)[:k] for items in recommendations.values()]
    distinct = {item for items in lists for item in items}
    total = float(sum(item_popularity.values())) or 1.0
    floor = 1.0 / total
    novelty = [
        float(np.mean([-np.log2(max(item_popularity.get(i, 0.0) / total, floor)) for i in items]))
        for items in lists
        if items
    ]
    diversity = []
    for items in lists:
        sims = []
        for a in range(len(items)):
            for b in range(a + 1, len(items)):
                ga, gb = item_genres.get(items[a], frozenset()), item_genres.get(items[b], frozenset())
                union = ga | gb
                sims.append(len(ga & gb) / len(union) if union else 0.0)
        if sims:
            diversity.append(1.0 - float(np.mean(sims)))
    return {
        f"coverage@{k}": len(distinct) / float(catalog_size) if catalog_size else 0.0,
        f"novelty@{k}": float(np.mean(novelty)) if novelty else 0.0,
        f"diversity@{k}": float(np.mean(diversity)) if diversity else 0.0,
    }


def bootstrap_ci(values: np.ndarray, n_resamples: int = 1000, alpha: float = 0.05, seed: int = 0) -> Dict[str, float]:
    """Percentile bootstrap CI of the mean over users."""
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {"mean": 0.0, "low": 0.0, "high": 0.0}
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, values.size, size=(n_resamples, values.size))].mean(axis=1)
    return {
        "mean": float(values.mean()),
        "low": float(np.quantile(means, alpha / 2)),
        "high": float(np.quantile(means, 1 - alpha / 2)),
    }


def paired_bootstrap_difference(
    a: np.ndarray, b: np.ndarray, n_resamples: int = 1000, alpha: float = 0.05, seed: int = 0
) -> Dict[str, float]:
    """CI of mean(a - b) resampling users jointly, and the share of resamples where the difference is <= 0."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("paired arrays must have the same shape")
    diff = a - b
    ci = bootstrap_ci(diff, n_resamples=n_resamples, alpha=alpha, seed=seed)
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, diff.size, size=(n_resamples, diff.size))].mean(axis=1)
    ci["p_not_better"] = float((means <= 0).mean())
    return ci

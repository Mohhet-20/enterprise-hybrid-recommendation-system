from typing import List, Sequence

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

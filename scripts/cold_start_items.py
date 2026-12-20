"""Item cold-start benchmark on MovieLens 25M: ranking titles outside the collaborative catalog.

Uses the same folds as scripts/benchmark.py (global temporal split, warm users, tags before the cutoff only).
For each warm user with at least one positive on a non-catalog item in the evaluation window, the pool of
non-catalog items rated by anyone in that window is ranked by content, newest-first, random and a blend of
content and newest. The blend weight is chosen on the validation fold; the test fold is evaluated once.
See src/cold_start.py for the methods and docs/evaluation.md ("Item cold start") for the results.

Usage: python scripts/cold_start_items.py [--output reports/cold_start_items.json] [--end-offset-days N]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.cold_start import (  # noqa: E402
    ColdStartTask,
    blend_scores,
    build_task,
    content_scores,
    newest_scores,
    random_scores,
    rank,
)
from src.data import load_movies, load_ratings, load_tags, protocol_cutoffs  # noqa: E402
from src.evaluation import bootstrap_ci, paired_bootstrap_difference, per_user_metrics  # noqa: E402
from src.experiment import ProtocolConfig, prepare_fold, user_rows  # noqa: E402

TARGET = "ndcg@10"
K_VALUES = (10, 20)
RANDOM_SEEDS = (0, 1, 2, 3, 4)
WEIGHTS = [round(w, 1) for w in np.arange(0.0, 1.01, 0.1)]


def evaluate(task: ColdStartTask, fold, content_weight: float | None) -> Dict[str, Dict[str, np.ndarray]]:
    users = task.users
    liked, _ = user_rows(fold, users)
    content = content_scores(task, liked)
    newest = newest_scores(task, len(users))
    relevant = {u: task.relevant[u] for u in users}
    k = max(K_VALUES)

    def metrics(scores: np.ndarray) -> Dict[str, np.ndarray]:
        return per_user_metrics(rank(task, users, scores, k), relevant, K_VALUES)

    out = {"content": metrics(content), "newest": metrics(newest)}
    runs = [metrics(random_scores(task, len(users), seed)) for seed in RANDOM_SEEDS]
    out["random"] = {name: np.mean([r[name] for r in runs], axis=0) for name in runs[0]}
    if content_weight is None:
        out["blend_trials"] = {w: metrics(blend_scores(content, newest, w))[TARGET].mean() for w in WEIGHTS}
    else:
        out["blend"] = metrics(blend_scores(content, newest, content_weight))
    return out


def describe(task: ColdStartTask, fold) -> dict:
    relevant_total = sum(len(v) for v in fold.relevant.values())
    in_pool = sum(len(v) for v in task.relevant.values())
    return {
        "pool_items": int(len(task.pool)),
        "pool_items_with_year": int(np.isfinite(task.years).sum()),
        "pool_items_with_any_feature": int((task.pool_features.getnnz(axis=1) > 0).sum()),
        "warm_users_evaluated": len(task.users),
        "relevant_pool_items_per_user_mean": in_pool / max(1, len(task.users)),
        "heldout_positives_total_all_users": relevant_total,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default=os.path.join(ROOT, "reports", "cold_start_items.json"))
    parser.add_argument("--end-offset-days", type=int, default=0)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    started = time.perf_counter()

    def log(msg: str) -> None:
        print(f"[{time.perf_counter() - started:7.1f}s] {msg}", flush=True)

    config = ProtocolConfig()
    ratings, movies, tags = load_ratings(), load_movies(), load_tags()
    if args.end_offset_days:
        last = int(ratings["timestamp"].max())
        ratings = ratings[ratings["timestamp"] < last - args.end_offset_days * 86_400]
    validation_cutoff, test_cutoff, end = protocol_cutoffs(ratings, config.test_days, config.validation_days)

    log("validation fold")
    val_fold = prepare_fold(ratings, movies, tags, validation_cutoff, test_cutoff, config, with_gram=False)
    val_task = build_task(val_fold, movies, tags, config.positive_threshold)
    val = evaluate(val_task, val_fold, None)
    trials = val["blend_trials"]
    weight = max(trials, key=lambda w: (trials[w], -abs(w - 0.5)))
    log(
        f"  {describe(val_task, val_fold)}; content {val['content'][TARGET].mean():.4f}, "
        f"newest {val['newest'][TARGET].mean():.4f}, blend trials {trials} -> content weight {weight}"
    )

    log("test fold")
    test_fold = prepare_fold(ratings, movies, tags, test_cutoff, end, config, with_gram=False)
    test_task = build_task(test_fold, movies, tags, config.positive_threshold)
    test = evaluate(test_task, test_fold, weight)

    results = {}
    for name in ("blend", "content", "newest", "random"):
        per_user = test[name]
        results[name] = {
            "summary": {m: float(v.mean()) for m, v in per_user.items()},
            TARGET + "_ci95": bootstrap_ci(per_user[TARGET], n_resamples=args.bootstrap),
        }
        log(f"  {name:8s} {TARGET} {per_user[TARGET].mean():.4f}  recall@20 {per_user['recall@20'].mean():.4f}")
    comparisons = {
        f"{a}_minus_{b}": paired_bootstrap_difference(test[a][TARGET], test[b][TARGET], n_resamples=args.bootstrap)
        for a, b in (("content", "random"), ("content", "newest"), ("blend", "newest"), ("blend", "content"))
    }
    for key, value in comparisons.items():
        log(f"  {key}: {value}")

    report = {
        "protocol": {**config.as_dict(), "end_offset_days": args.end_offset_days, "random_seeds": list(RANDOM_SEEDS)},
        "validation": {
            **describe(val_task, val_fold),
            "content_" + TARGET: float(val["content"][TARGET].mean()),
            "newest_" + TARGET: float(val["newest"][TARGET].mean()),
            "random_" + TARGET: float(val["random"][TARGET].mean()),
            "blend_trials": {str(w): float(s) for w, s in trials.items()},
            "chosen_content_weight": weight,
        },
        "test": {**describe(test_task, test_fold), "results": results, "comparisons": comparisons},
        "elapsed_seconds": round(time.perf_counter() - started, 1),
    }
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    log(f"wrote {args.output}")


if __name__ == "__main__":
    main()

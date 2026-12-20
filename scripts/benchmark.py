"""Offline benchmark on MovieLens 25M with a global temporal split.

Protocol (see docs/evaluation.md):
1. Validation fold: train on the ``train_days`` before the validation cutoff, evaluate on the next
   ``validation_days``. Every hyperparameter and the hybrid weights are chosen here, by NDCG@10.
2. Test fold: the same-length training window moved forward to the test cutoff (so it now includes the validation
   period); models are refit with the chosen settings and evaluated once on the final ``test_days``.

Usage: python scripts/benchmark.py [--output reports/benchmark_ml25m.json] [--weight-step 0.1]
       python scripts/benchmark.py --end-offset-days 365 --output reports/benchmark_ml25m_minus365d.json

``--end-offset-days`` discards every rating in the last N days of the dataset first, so the whole protocol
(tuning included) is repeated on an earlier period. Comparing periods shows whether the chosen settings and the
model ranking are stable over time rather than an accident of one window.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from typing import Callable, Dict, List

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.data import load_movies, load_ratings, load_tags, protocol_cutoffs  # noqa: E402
from src.evaluation import (  # noqa: E402
    bootstrap_ci,
    ndcg_at_k,  # noqa: E402
    paired_bootstrap_difference,
)
from src.experiment import (  # noqa: E402
    Fold,
    ProtocolConfig,
    evaluate_recommendations,
    prepare_fold,
    recommend_users,
    user_rows,
)
from src.models import (  # noqa: E402
    EASE,
    ContentProfile,
    Hybrid,
    ItemKNN,
    Popularity,
    PureSVD,
    Recommender,
    standardise_rows,
    top_k,
    weight_grid,
)

TARGET = "ndcg@10"

GRIDS: Dict[str, List[dict]] = {
    "popularity": [{"half_life_days": h} for h in (None, 7, 30, 90, 365)],
    "item_knn": [{"neighbours": n, "shrinkage": s} for n in (50, 200, 1000) for s in (0.0, 50.0)],
    "ease": [{"l2": v} for v in (50.0, 200.0, 500.0, 2000.0, 8000.0)],
    "pure_svd": [{"factors": f} for f in (32, 64, 128, 256, 512)],
    "content": [{}],
}


def builder(family: str, params: dict, fold: Fold) -> Recommender:
    if family == "popularity":
        return Popularity(**params)
    if family == "item_knn":
        return ItemKNN(**params)
    if family == "ease":
        return EASE(**params)
    if family == "pure_svd":
        return PureSVD(**params)
    if family == "content":
        return ContentProfile(fold.item_features, fold.feature_names)
    raise ValueError(family)


def run_model(model: Recommender, fold: Fold, users, k_values) -> dict:
    t = time.perf_counter()
    model.fit(fold.data, fold.gram)
    fit_s = time.perf_counter() - t
    t = time.perf_counter()
    recs = recommend_users(model, fold, users, max(k_values))
    score_s = time.perf_counter() - t
    summary, per_user = evaluate_recommendations(recs, fold, k_values)
    return {
        "summary": summary,
        "per_user": per_user,
        "fit_seconds": round(fit_s, 3),
        "score_ms_per_user": round(1000 * score_s / max(1, len(users)), 4),
    }


def tune(fold: Fold, k_values, log: Callable[[str], None]) -> Dict[str, dict]:
    chosen: Dict[str, dict] = {}
    for family, grid in GRIDS.items():
        trials = []
        for params in grid:
            result = run_model(builder(family, params, fold), fold, fold.warm_users, k_values)
            trials.append({"params": params, TARGET: result["summary"][TARGET]})
            log(f"  {family} {params}: {TARGET}={result['summary'][TARGET]:.4f}")
        best = max(trials, key=lambda t: t[TARGET])
        chosen[family] = {"params": best["params"], "validation_" + TARGET: best[TARGET], "trials": trials}
    return chosen


def tune_weights(fold: Fold, chosen: Dict[str, dict], step: float, log) -> dict:
    """Grid search over the simplex of component weights on the validation fold. Standardised component scores
    are computed once; each weight vector only re-combines and re-ranks."""
    names = list(GRIDS)
    users = fold.warm_users
    rows, seen = user_rows(fold, users)
    standardised = {}
    for name in names:
        model = builder(name, chosen[name]["params"], fold).fit(fold.data, fold.gram)
        standardised[name] = standardise_rows(model.score(rows))
    relevant = [list(fold.relevant[u]) for u in users]
    trials = []
    for weights in weight_grid(names, step):
        if not any(weights.values()):
            continue
        cols = top_k(Hybrid.combine(standardised, weights), 10, exclude=seen)
        items = fold.data.item_ids[cols]
        score = float(np.mean([ndcg_at_k(list(items[i]), relevant[i], 10) for i in range(len(users))]))
        trials.append((score, weights))
    trials.sort(key=lambda t: -t[0])
    best_score, best = trials[0]
    log(f"  best weights {best} -> {TARGET}={best_score:.4f} ({len(trials)} weight vectors)")
    return {
        "weights": best,
        "validation_" + TARGET: best_score,
        "grid_step": step,
        "evaluated": len(trials),
        "top5": [{"weights": w, TARGET: s} for s, w in trials[:5]],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", default=os.path.join(ROOT, "reports", "benchmark_ml25m.json"))
    parser.add_argument("--weight-step", type=float, default=0.1)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--end-offset-days", type=int, default=0, help="drop the last N days of ratings first")
    args = parser.parse_args()

    def log(msg: str) -> None:
        print(msg, flush=True)

    started = time.perf_counter()
    config = ProtocolConfig()
    ratings, movies, tags = load_ratings(), load_movies(), load_tags()
    if args.end_offset_days:
        last = int(ratings["timestamp"].max()) + 1
        ratings = ratings[ratings["timestamp"] < last - args.end_offset_days * 86_400].reset_index(drop=True)
    validation_cutoff, test_cutoff, end = protocol_cutoffs(ratings, config.test_days, config.validation_days)
    k_values = list(config.k_values)

    log("validation fold")
    val = prepare_fold(ratings, movies, tags, validation_cutoff, test_cutoff, config)
    log(f"  {val.describe()}")
    chosen = tune(val, k_values, log)
    hybrid_choice = tune_weights(val, chosen, args.weight_step, log)
    del val

    log("test fold")
    test = prepare_fold(ratings, movies, tags, test_cutoff, end, config)
    log(f"  {test.describe()}")
    results: Dict[str, dict] = {}
    for family in GRIDS:
        results[family] = run_model(builder(family, chosen[family]["params"], test), test, test.warm_users, k_values)
        log(f"  {family}: {TARGET}={results[family]['summary'][TARGET]:.4f}")
    components = {f: builder(f, chosen[f]["params"], test) for f in GRIDS}
    results["hybrid"] = run_model(Hybrid(components, hybrid_choice["weights"]), test, test.warm_users, k_values)
    log(f"  hybrid: {TARGET}={results['hybrid']['summary'][TARGET]:.4f}")

    # Which single model won on *validation*; the hybrid is compared with it on test (no peeking at test).
    best_single = max(GRIDS, key=lambda f: chosen[f]["validation_" + TARGET])
    comparison = paired_bootstrap_difference(
        results["hybrid"]["per_user"][TARGET], results[best_single]["per_user"][TARGET], n_resamples=args.bootstrap
    )

    # Cold users (no training history): only non-personalised popularity can serve them.
    cold = {}
    for params in ({"half_life_days": None}, chosen["popularity"]["params"]):
        model = Popularity(**params).fit(test.data)
        top = test.data.item_ids[np.argsort(-model.item_scores, kind="stable")[: max(k_values)]]
        recs = {u: top for u in test.cold_users}
        summary, per_user = evaluate_recommendations(recs, test, k_values)
        cold[model.name] = {
            TARGET: bootstrap_ci(per_user[TARGET], n_resamples=args.bootstrap),
            "recall@20": summary["recall@20"],
            "hit_rate@10": summary["hit_rate@10"],
        }

    report = {
        "dataset": "MovieLens 25M (ratings.csv, movies.csv, tags.csv)",
        "protocol": {**config.as_dict(), "end_offset_days": args.end_offset_days},
        "relevance": f"held-out rating >= {config.positive_threshold}",
        "selection_metric": TARGET,
        "validation": {"chosen": chosen, "hybrid": hybrid_choice, "best_single_model": best_single},
        "test": {
            "fold": test.describe(),
            "models": {
                name: {
                    "metrics": {k: round(v, 5) for k, v in r["summary"].items()},
                    TARGET + "_ci95": bootstrap_ci(r["per_user"][TARGET], n_resamples=args.bootstrap),
                    "fit_seconds": r["fit_seconds"],
                    "score_ms_per_user": r["score_ms_per_user"],
                }
                for name, r in results.items()
            },
            f"hybrid_minus_{best_single}_{TARGET}": comparison,
            "cold_users": cold,
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "cpu_count": os.cpu_count(),
            "total_seconds": round(time.perf_counter() - started, 1),
        },
    }
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    log(f"wrote {os.path.relpath(args.output, ROOT)} in {report['environment']['total_seconds']} s")


if __name__ == "__main__":
    main()

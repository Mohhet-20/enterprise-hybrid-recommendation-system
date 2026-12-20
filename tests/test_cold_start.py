"""Item cold start on synthetic data (clearly not MovieLens): the shared two-cluster set plus new titles that only
appear after the cutoff."""

import numpy as np
import pandas as pd
from conftest import CUTOFF, DAY, make_synthetic

from src.cold_start import (
    blend_scores,
    build_task,
    cold_item_pool,
    content_scores,
    newest_scores,
    random_scores,
    rank,
    release_years,
)
from src.experiment import ProtocolConfig, prepare_fold, user_rows

CONFIG = ProtocolConfig(train_days=365, min_item_positives=1, min_train_positives=1, k_values=(5,))


def with_new_titles():
    """Adds item 30 (Action, 2019) liked by action fans, item 31 (Drama, 2018) liked by drama fans, and item 32
    (Action, 1990) rated after the cutoff by one user who had already rated it before (low, so not in catalog)."""
    ratings, movies, tags = make_synthetic()
    rows = [(u, 30, 5.0, CUTOFF + 40 * DAY) for u in range(1, 21)]
    rows += [(u, 31, 5.0, CUTOFF + 40 * DAY) for u in range(21, 41)]
    rows += [(1, 32, 2.0, CUTOFF - 10 * DAY), (2, 32, 5.0, CUTOFF + 50 * DAY)]
    extra = pd.DataFrame(rows, columns=ratings.columns).astype(ratings.dtypes.to_dict())
    movies = pd.concat(
        [
            movies,
            pd.DataFrame(
                {
                    "movieId": np.array([30, 31, 32], dtype="int32"),
                    "title": ["New Action (2019)", "New Drama (2018)", "Old Action (1990)"],
                    "genres": ["Action|Thriller", "Drama|Romance", "Action"],
                }
            ),
        ],
        ignore_index=True,
    )
    return pd.concat([ratings, extra], ignore_index=True), movies, tags


def task_for():
    ratings, movies, tags = with_new_titles()
    fold = prepare_fold(ratings, movies, tags, CUTOFF, CUTOFF + 365 * DAY, CONFIG, with_gram=False)
    return fold, build_task(fold, movies, tags)


def test_release_years_parse_titles():
    movies = pd.DataFrame({"movieId": [1, 2, 3, 4], "title": ["A (1995)", "B (2007-2009)", "C", "Babylon 5 "]})
    years = release_years(movies, [1, 2, 3, 4])
    assert years[0] == 1995 and years[1] == 2007
    assert np.isnan(years[2]) and np.isnan(years[3])


def test_pool_is_non_catalog_items_rated_in_window():
    fold, task = task_for()
    assert set(fold.data.item_ids.tolist()).isdisjoint(task.pool.tolist())
    assert task.pool.tolist() == [30, 31, 32]
    assert cold_item_pool(fold.split.test, fold.data.item_ids).tolist() == [30, 31, 32]


def test_relevance_and_exclusions():
    _, task = task_for()
    assert task.relevant[3].tolist() == [30]
    assert task.relevant[25].tolist() == [31]
    assert sorted(task.relevant[2].tolist()) == [30, 32]
    col_32 = task.pool.tolist().index(32)
    assert task.excluded[1].tolist() == [col_32]  # user 1 rated item 32 before the cutoff


def test_content_ranks_the_users_genre_first():
    fold, task = task_for()
    users = [3, 25]
    liked, _ = user_rows(fold, users)
    recs = rank(task, users, content_scores(task, liked), k=3)
    assert recs[3][0] in (30, 32)  # action titles first for an action fan
    assert recs[25][0] == 31


def test_newest_is_the_same_order_for_everyone():
    _, task = task_for()
    scores = newest_scores(task, 2)
    recs = rank(task, [3, 25], scores, k=3)
    assert recs[3].tolist() == recs[25].tolist() == [30, 31, 32]


def test_rank_never_returns_already_rated_items():
    fold, task = task_for()
    scores = np.zeros((1, len(task.pool)))
    scores[0, task.pool.tolist().index(32)] = 10.0  # would be first
    assert 32 not in rank(task, [1], scores, k=2)[1].tolist()


def test_blend_weights_select_the_components():
    fold, task = task_for()
    liked, _ = user_rows(fold, [25])
    content, newest = content_scores(task, liked), newest_scores(task, 1)
    assert rank(task, [25], blend_scores(content, newest, 1.0), 1)[25][0] == 31
    assert rank(task, [25], blend_scores(content, newest, 0.0), 1)[25][0] == 30
    assert random_scores(task, 2, seed=1).shape == (2, 3)

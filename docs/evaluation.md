# Offline evaluation

All numbers on this page come from one run of `python scripts/benchmark.py` (raw output:
[`reports/benchmark_ml25m.json`](../reports/benchmark_ml25m.json); 471 s on a 22-thread laptop CPU, Python 3.14,
NumPy 2.4). Every step is deterministic (PureSVD's randomized SVD uses a fixed seed), so a rerun on the same data
should reproduce them up to floating-point differences between BLAS builds. The run has not yet been repeated.

## Protocol

**Data.** MovieLens 25M (25,000,095 ratings, 1995 to 2019-11-21). A rating of 4.0 or more is a *positive*; that is
both the training signal and the definition of a relevant held-out item.

**Global temporal split.** Every model is fitted only on ratings made before a cutoff and evaluated on ratings made
after it. A random or per-user split would let a model learn from ratings made later than the ones it is asked to
predict, and would overstate accuracy.

| Fold | Training window | Evaluation window | Used for |
|------|-----------------|-------------------|----------|
| Validation | 2015-11-23 to 2018-11-22 | 2018-11-22 to 2019-05-23 | every hyperparameter and the hybrid weights |
| Test | 2016-05-23 to 2019-05-23 | 2019-05-23 to 2019-11-21 | reported once, with the settings chosen on validation |

The test fold's training window has the same length (3 years) but ends at the test cutoff, so it includes the
validation period.

**Catalog.** Items with at least 20 positives in the training window (6,244 items on validation, 6,207 on test),
chosen from training data only. Held-out positives on items outside the catalog stay in the recall denominator, so
models are charged for what they cannot recommend (on test, 91.9% of held-out positives are on catalog items).

**Users.** *Warm* users have at least 5 positives in the training window and at least one held-out positive: 3,688 on
validation and 3,464 on test (all of them; the 5,000-user sampling cap was not reached). Items a user rated in the
training window, whatever the rating, are never recommended to them. *Cold* users have held-out positives but no
training history (3,849 on validation, 3,047 on test). They are reported separately because only non-personalised
methods can serve them.

**Metrics.** Precision, recall, MAP, NDCG and hit rate at 10 and 20, with binary relevance. Also catalog coverage
(the share of catalog items that appear in anyone's top 10), novelty (mean self-information, −log2 of the item's
training popularity share, in bits) and intra-list diversity (1 − mean pairwise genre Jaccard similarity). The 95%
intervals come from a user-level percentile bootstrap with 2,000 resamples.

## Models

| Model | Idea | Validation grid (selected value in bold) |
|-------|------|----------------------------------------|
| Popularity | count of positives in the window, optionally decayed with a half-life back from the cutoff | half-life none, **7**, 30, 90, 365 days |
| Item-kNN | cosine between item columns with shrinkage, top-k neighbours per item | k 50/200/1000 × shrinkage 0/50: **k=50, shrinkage 0** |
| EASE^R | closed-form item-item ridge regression with a zero diagonal (Steck, 2019) | λ 50, 200, **500**, 2000, 8000 |
| PureSVD | truncated SVD of the binary matrix, scored by fold-in x·V·Vᵀ (Cremonesi et al., 2010) | factors **32**, 64, 128, 256, 512 |
| Content | TF-IDF over genres and user tags (tags applied before the cutoff only), cosine to the user's summed profile | none |
| Hybrid | weighted sum of per-user standardised scores of all five | weight simplex with step 0.1 (1,001 vectors): **EASE 0.8, item-kNN 0.2** |

EASE's validation NDCG@10 peaks inside the grid (0.0877, 0.0923, **0.0938**, 0.0926, 0.0876), so the grid brackets
the optimum. PureSVD gets worse as factors grow (0.0825 at 32 down to 0.0572 at 512).

## Results on the test fold (3,464 warm users)

| Model | NDCG@10 (95% CI) | P@10 | Recall@20 | MAP@10 | HitRate@10 | Coverage@10 | Novelty@10 (bits) | Diversity@10 |
|-------|------------------|------|-----------|--------|------------|-------------|-------------------|--------------|
| **Hybrid** (EASE 0.8 + item-kNN 0.2) | **0.0935** (0.0878 to 0.0994) | 0.0708 | 0.1036 | 0.0496 | 0.374 | 0.218 | 9.52 | 0.772 |
| EASE (λ = 500) | 0.0931 (0.0874 to 0.0992) | 0.0707 | 0.1033 | 0.0496 | 0.369 | 0.215 | 9.55 | 0.778 |
| Popularity (7-day half-life) | 0.0851 (0.0796 to 0.0905) | 0.0511 | 0.0839 | 0.0472 | 0.309 | 0.028 | 8.54 | 0.747 |
| PureSVD (32 factors) | 0.0829 (0.0778 to 0.0881) | 0.0644 | 0.0876 | 0.0430 | 0.340 | 0.111 | 9.25 | 0.767 |
| Item-kNN (k = 50) | 0.0753 (0.0704 to 0.0803) | 0.0591 | 0.0847 | 0.0379 | 0.323 | 0.256 | 9.51 | 0.731 |
| Content (genres + tags) | 0.0547 (0.0507 to 0.0590) | 0.0429 | 0.0595 | 0.0266 | 0.248 | 0.265 | 10.14 | 0.693 |

Fit time on the test fold's 2.1M positives: popularity 0.04 s, PureSVD 0.5 s, item-kNN 1.3 s, EASE 4.5 s, hybrid
5.6 s. Scoring and ranking all 6,207 items costs 0.04 to 0.5 ms per user, in batches of 1,000.

### What the results say

* **The hybrid is not measurably better than EASE alone.** The paired bootstrap of hybrid minus EASE on NDCG@10 gives
  +0.0003 (95% CI −0.0008 to +0.0014), and the hybrid is not ahead in 26% of resamples. The validation optimum is flat:
  the five best weight vectors all score between 0.0945 and 0.0946 and differ only in small item-kNN or content
  shares. For returning users, EASE does almost all the work. The hybrid layer earns its place through what it
  makes possible (cold-start fallback, history fold-in, additive explanations), not through accuracy.
* **Recent popularity is a strong baseline on a temporal split.** A 7-day half-life beats plain counts and comes close
  to the personalised models on NDCG (0.085). Its coverage, however, is 2.8% of the catalog, against 21.5% for EASE.
  Accuracy alone would reward recommending the same few titles to everyone.
* **Weight-tuning ignored popularity** (weight 0), even though popularity scored 0.085 on test. On the validation
  fold it reached only 0.055, so the shift between the two windows is large. One validation window is a single
  sample of that shift; the rolling windows below show how much it moves.
* **Content-only is the weakest ranker**, but it has the highest coverage and novelty. Its practical value would be
  items with no ratings yet, which this evaluation does not measure (see below).

### Stability across periods

The whole protocol (training window, validation tuning, test fold) was rerun with the dataset cut off one and two
years earlier, so each row below is an independent tuning and test on a different period. Test NDCG@10 on warm users:

| Data ends | Warm users | Hybrid | EASE | Hybrid − EASE (95% CI) | Popularity, 7-day | PureSVD | Item-kNN | Content | Hybrid weights |
|-----------|-----------:|-------:|-----:|------------------------|------------------:|--------:|---------:|--------:|----------------|
| Nov 2019 (default) | 3,464 | 0.0935 | 0.0931 | +0.0003 (−0.0008 to +0.0014) | 0.0851 | 0.0829 | 0.0753 | 0.0547 | EASE 0.8, kNN 0.2 |
| Nov 2018 (`--end-offset-days 365`) | 3,714 | 0.0938 | 0.0939 | −0.0001 (−0.0010 to +0.0008) | **0.1095** | 0.0815 | 0.0804 | 0.0525 | EASE 0.8, SVD 0.1, content 0.1 |
| Nov 2017 (`--end-offset-days 730`) | 3,702 | 0.1173 | 0.1185 | −0.0011 (−0.0025 to +0.0002) | 0.0729 | 0.1060 | 0.0976 | 0.0742 | EASE 0.7, SVD 0.3 |

* **The hybrid never beats EASE by a significant margin.** Its difference from EASE is +0.0003, −0.0001 and −0.0011,
  and every interval contains zero. EASE was also the best single model on validation in all three periods.
* **The tuned hyperparameters do not move.** Every period chose EASE λ = 500, item-kNN with 50 neighbours and no
  shrinkage, 32 PureSVD factors and a 7-day popularity half-life.
* **The hybrid weights do move.** The secondary component changes from item-kNN to PureSVD plus content to PureSVD
  alone. Because the validation optimum is flat, these weights carry little information, and serving should not
  treat the exact mix as meaningful.
* **Recent popularity is the most volatile model.** In the 2018 period it beat every personalised model on test
  (0.1095, 95% CI 0.1039 to 0.1154), yet validation still gave it weight 0. In 2017 it was the weakest
  collaborative baseline. A single test fold would have produced opposite conclusions about it depending on the year.
* Absolute levels differ between periods (0.093 vs 0.118 for EASE), so numbers from different periods should not be
  compared with each other, only the rankings inside each period.

Reproduce with `python scripts/benchmark.py --end-offset-days 365` (or `730`). One run took about 41 minutes on a
laptop CPU; the reports are written to `reports/benchmark_ml25m_minus365d.json` and `..._minus730d.json`.

## Cold users (no training history)

| Method | NDCG@10 (95% CI) | Recall@20 | HitRate@10 |
|--------|------------------|-----------|------------|
| Popularity, all-time counts in the window | 0.444 (0.433 to 0.454) | 0.136 | 0.882 |
| Popularity, 7-day half-life | 0.407 (0.397 to 0.416) | 0.135 | 0.886 |

These numbers are much higher than the warm-user ones, but they do **not** show that popularity is a good cold-start
recommender. MovieLens asks new members to rate a set of movies during sign-up, and those movies lean towards
well-known titles. A new user's first ratings therefore largely reproduce the sign-up screen, and popularity
"predicts" that screen. The serving engine uses the validation-chosen popularity component (7-day half-life) for
cold users; the test fold was not used to pick between these two rows.

## Item cold start (titles outside the catalog)

The collaborative models only rank catalog items (at least 20 positives in the training window), so about 6–8% of
held-out positives can never be recommended by them. `scripts/cold_start_items.py` measures what can be done for
those titles. For each warm user with at least one positive on a non-catalog title in the evaluation window, it
ranks the pool of non-catalog titles that anyone rated in that window. On the test fold that is 28,727 titles, and
the 2,016 users have 5.2 relevant titles each on average. The pool is mostly rarely rated older films, not only new
releases. Already-rated titles are excluded.

| Method | NDCG@10 (95% CI) | Recall@20 | HitRate@10 |
|--------|------------------|-----------|------------|
| Blend: 0.1 content + 0.9 newest (z-scores) | 0.0050 (0.0033 to 0.0070) | 0.0091 | 0.023 |
| Content (genres + tags before the cutoff) | 0.0027 (0.0016 to 0.0041) | 0.0045 | 0.013 |
| Newest first (year in the title) | 0.0005 (0.0002 to 0.0009) | 0.0021 | 0.005 |
| Random (mean of 5 seeds) | 0.0002 (0.0001 to 0.0004) | 0.0006 | 0.002 |

* **Content does carry signal for unrated titles.** It beats random by +0.0025 NDCG@10 (paired 95% CI +0.0013 to
  +0.0039) and newest-first by +0.0022 (+0.0010 to +0.0036).
* **Combining content with release year beats both.** The blend weight was chosen on the validation fold (content
  weight 0.1 of 0.0 to 1.0 in steps of 0.1). On test the blend beats content by +0.0023 (+0.0009 to +0.0039).
* **The absolute numbers are very low.** About 2% of users get a relevant title in a top 10 drawn from almost 29,000
  candidates. This is a fallback for titles nothing else can rank, not a recommender in its own right.
* **Newest-first is unstable.** It scored 0.0052 on validation and 0.0005 on test.
* **The pool uses future information.** It contains only titles someone rated in the evaluation window, which no
  live system would know in advance. Every method gets the same pool, so the comparison is fair, but the absolute
  numbers are optimistic.
* **The blend is not used in serving.** Serving still recommends catalog items only.

Reproduce with `python scripts/cold_start_items.py` (under 3 minutes); the report is
`reports/cold_start_items.json`.

## Limitations

* The confidence intervals capture variation between users inside one test fold. Three periods (above) show the
  ranking of the top models is stable, but three periods are too few to put an interval on between-period variation.
* Item cold start is evaluated separately (above), and the serving engine still only recommends catalog items.
* Relevance is binary (rating ≥ 4). Ratings below 4 count as seen and are excluded from candidates, but they are
  not used as negative signals.
* MovieLens users rate films they watched long ago, so "held-out" means *rated later*, not *watched later*.
* No online metrics (clicks, watch time). Offline ranking accuracy on a public dataset is evidence about the
  algorithms, not about business impact.

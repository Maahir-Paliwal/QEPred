# News workstream 3: an article-return projection of the news embeddings

Branch `news-return-projection`, module [`return_projection.py`](../../src/qepred/return_projection.py),
tests [`test_return_projection.py`](../../tests/test_return_projection.py).

## Why

The existing news path asks 340 training surprise labels to learn which of 96 PCA
components of ChronoBERT pools matter. PCA keeps the directions with the most variance
(topic, firm identity, boilerplate), not the ones that carry value-relevant news. There
are, however, hundreds of thousands of articles with a market reaction. This workstream
uses those reactions as weak labels: it learns one direction in the 768-d ChronoBERT
space that predicts the stock's reaction to an article, then summarises each event's
news by that direction's mean score per window and fits a small model on a handful of
inputs.

## Research

- Jegadeesh and Wu (2013), "Word power: A new approach for content analysis", *Journal
  of Financial Economics* 110(3). Word weights estimated from filing-date returns beat
  fixed dictionaries at classifying tone. The market reaction is a usable label for text.
- Ke, Kelly and Xiu (2019), "Predicting Returns with Text Data", NBER working paper
  26186. Supervised sentiment (SESTM) trained on Dow Jones Newswires articles and the
  returns around them predicts returns out of sample and beats dictionary and
  off-the-shelf sentiment.
- Chen, Kelly and Xiu (2022), "Expected Returns and Large Language Models", SSRN working
  paper. Frozen LLM embeddings of news articles, mapped to next-period returns by ridge
  regression, beat word-based and pretrained financial sentiment models, and larger
  encoders do better. This is the template followed here: frozen vectors, a linear ridge
  head and returns as the target.
- He, Lv, Manela and Wu (2025), "Chronologically Consistent Large Language Models".
  ChronoBERT embeddings of news, with a ridge head trained on returns, predict returns
  about as well as non-point-in-time models, so the encoder used here is suitable.
- Tetlock, Saar-Tsechansky and Macskassy (2008), "More than words: quantifying language
  to measure firms' fundamentals", *Journal of Finance* 63(3). Negative words in
  firm-specific news predict earnings and earnings surprises, not only returns. This is
  the link that makes a return-trained direction a candidate earnings signal.
- Garcia, Hu and Rohrer (2023), "The colour of finance words", *Journal of Financial
  Economics* 147(3). Word lists learned from returns around earnings announcements
  carry information beyond dictionaries.

**Choice.** A ridge projection of frozen ChronoBERT vectors on one-session
market-adjusted returns (Chen, Kelly and Xiu), excluding earnings reactions so the
label is news rather than the release, and a linear second stage with few inputs. The
optional sign classifier (L2 logistic) was not built: the ridge head is fitted from
streamed sufficient statistics, which a logistic loss does not admit, and one direction
is the point of the design. FinBERT sentiment is reported alongside as the reference
predictor of the same returns.

## Design

### Stage 1: article-level projection

- **Articles.** Every archive article whose version available at `validation_start`
  (2024-01-01T05:00Z) was published before it. Each company's articles are de-duplicated
  with the pipeline's own clustering (`news.cluster`: normalized headline similarity,
  publisher and a 48-hour window). Only the canonical story is kept. The encoder has no
  calibrated embedding duplicate threshold. If one is ever set, stage 1 refuses to run
  rather than cluster differently from the event features.
- **Vectors.** ChronoBERT mean-pooled vectors from `article_vectors` in the embedding
  cache, under the encoder's own cache identity (`Encoder.identity`, for `encoder-v0`
  `5d1663be…`), the same rows the event pools average. FinBERT sentiment comes from the
  same rows. A missing vector raises an error.
- **Target.** The company's close-to-close return over one session minus the benchmark's
  (`SPY`, the archive's `benchmark`, as in `market_adjusted_return_20d`). The window runs
  from the last completed close at or before publication to the next close. Prices are
  the version available at `validation_start`, both closes must share a split basis, and
  returns exclude dividends (spec §14). The target is winsorized at the fitting sample's
  1st and 99th percentiles.
- **Earnings exclusion.** A window is dropped if it ends in the company's earnings
  reaction session (the first close after any release in `earnings_events`) or in the
  session after it.
- **Fitting sample.** Pairs whose window ends before `validation_start`.
- **Model.** Ridge regression with an intercept on centred vectors. The penalty is
  `alpha × trace(C)/768`, where C is the centred scatter matrix, so the grid is
  scale-free. Moments (`n, Σx, Σr, ΣxxT, Σxr, Σr², Σs, Σs², Σsr, Σxs`) are accumulated
  per calendar year by streaming 4,000 vectors at a time from SQLite in float64, after
  subtracting a fixed shift vector (the first block's mean) to keep the centred scatter
  accurate. No subsampling was needed; peak memory is the archive plus a few 768 × 768
  matrices per year.
- **Penalty.** Leave-one-calendar-year-out cross-validation over the fitting years,
  computed exactly from the moments, by pooled held-out MSE. Ties go to the larger
  penalty. Grid (fixed before the first run):
  `alpha ∈ {1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.3, 1, 3, 10}`.
- **Score.** `w · (vector − origin)`, where `origin` is the mean vector of all
  pre-validation fitting articles, for the full fit and every fold. The fit's intercept
  is left out: it is the average return over the fit's years, not news.

### Cross-fitting

An event's news interval runs from the previous release to its cutoff, so its articles
were published in the calendar years that interval touches (`news_years`). A training
event's scores use a projection fitted on every pre-validation year except those, with
the penalty chosen once by the cross-validation above. Validation and holdout events use
the projection fitted on all pre-validation pairs. `models.pkl` stores the full fit and
every training fold fit (weights, centring, penalty, years, row counts).
`tests/test_return_projection.py` checks that a training row spanning 2019–2020 is
scored by a fit on the other years only, and that rows sharing years share a fold.

### Stage 2: event models

For each window (early, middle, late) and over those windows, the inputs are the mean
projected score of the window's canonical stories and the story count. A window pool is
the mean of its canonical story vectors, so the projected pool equals the mean story
score. The overall score is the count-weighted mean of the window scores. Empty windows
have count 0 and a missing score, which the linear preprocessor imputes with a training
median and a missingness indicator.

| Model | Inputs |
|---|---|
| `proj_signals` | Firm four-quarter mean surprise for the target (previous surprise on fallback), scores and counts for early, middle, late and overall. |
| `proj_full` | The `linear_fundamentals` inputs plus the same scores and counts. |
| `proj_no_early` | The `linear_fundamentals` inputs plus scores and counts of the reclustered middle and late windows and over both. |

Each is the `linear_*` machinery: training-fitted imputation, clipping and scaling, L1
quantile regression for q10/q50/q90 with `alphas` chosen by validation MAE, and an L1
logistic beat classifier with `beat_alphas` chosen by validation log loss after Platt
scaling. No new design settings or grids.

Comparisons appended to `evaluate.COMPARISONS`: `proj_signals` vs `firm_bias`,
`proj_signals` vs `median_shift`, `proj_full` vs `linear_fundamentals`, `proj_full` vs
`proj_no_early`, and `full` vs `proj_full`.

### Point in time

- Stage 1 reads article versions, prices and release times as of `validation_start`,
  and every return window ends before it. Test-period articles never enter stage 1;
  their vectors are only scored at prediction time.
- Event scores use only the event's own window pools, built by `news.py` from articles
  published between the previous release and the cutoff.
- Encoders are unchanged: ChronoBERT (training data to 2017-12-31) and FinBERT (to about
  2018-10), under the existing availability gate. No events are removed.
- Stage 1 is fitted inside the run, before `freeze` pickles any model and before any
  holdout feature is built.

## Changes after the first development run

The grids were not changed. One scoring rule was:

- **First run:** scores were each fit's predicted return, `mean_r + w · (x − mean_x)`
  with the fit's own intercept and centring. The fold summaries (training-side
  quantities) showed fold intercepts from 0.00017 to 0.00092, the average return of the
  years each fold kept. That is a year-dependent offset in the cross-fitted training
  scores (a range of 0.00075, against an article-level score standard deviation of
  about 0.00095, and window means vary less than single articles), and it is not news.
- **Change:** every fit scores `w · (x − origin)` from the common full-sample mean
  vector, the same origin validation and holdout rows use. The first run's results are
  kept below for completeness.

## Results

All numbers are from the development run at commit `8bac697` (the code is unchanged
after it), on the `v0_final` design. Validation (2024, 78 events) has been used heavily and selected
every penalty here, so these are development diagnostics.

### Stage 1 (training period only)

| Quantity | Value |
|---|---|
| Canonical article–return pairs | 384,870 (2017: 142, 2018: 665, 2019: 35,646, 2020: 99,410, 2021: 82,161, 2022: 67,058, 2023: 99,788) |
| Dropped as syndicated or repeated copies | 108,964 articles |
| Dropped for an earnings reaction window | 34,655 stories (8.3% of 419,977 canonical stories) |
| Dropped for a missing or split-incompatible price | 269 |
| Dropped because the window ends at or after validation start | 183 |
| Return winsorizing bounds (1st, 99th percentile) | −0.0444, +0.0559 (raw std 0.0180) |
| Chosen penalty | alpha = 1.0 (interior of the grid); λ = 16,874 for the full fit |
| Leave-one-year-out R² | 0.0015 at alpha = 1; negative below alpha = 0.1 |

Out-of-fold article-level correlation with the winsorized return, against FinBERT
sentiment (headline + summary) as a predictor of the same return:

| Year | Pairs | Projection | FinBERT sentiment | Projection vs sentiment |
|---|---:|---:|---:|---:|
| 2019 | 35,646 | 0.080 | 0.066 | 0.35 |
| 2020 | 99,410 | 0.054 | 0.070 | 0.36 |
| 2021 | 82,161 | 0.030 | 0.070 | 0.34 |
| 2022 | 67,058 | 0.024 | 0.088 | 0.30 |
| 2023 | 99,788 | 0.053 | 0.063 | 0.35 |
| Pooled | 384,870 | 0.034 | 0.071 | 0.33 |

The pooled projection correlation is below every large year's because each held-out
year has its own fold intercept. The 768-d ridge direction learned from 385k pairs
predicts the next-session reaction less well than the single FinBERT score in four of
five years, and it is only moderately correlated with FinBERT.

### Stage 2 (validation, 78 events)

| Model | EPS MAE | Revenue MAE | EPS Brier | EPS AUC | Revenue Brier | Revenue AUC |
|---|---:|---:|---:|---:|---:|---:|
| `median_shift` | 0.14487 | 0.02206 | 0.1147 | 0.500 | 0.2025 | 0.500 |
| `firm_bias` | 0.13396 | 0.02206 | 0.1178 | 0.521 | 0.1983 | 0.617 |
| `linear_fundamentals` | 0.14133 | 0.02165 | 0.1105 | 0.665 | 0.1794 | 0.724 |
| `full` | 0.14398 | 0.02230 | 0.1095 | 0.650 | 0.2025 | 0.498 |
| `sentiment_all` | 0.13415 | 0.02383 | 0.1116 | 0.544 | 0.2011 | 0.575 |
| `proj_signals` | 0.13792 | 0.02209 | 0.1110 | 0.596 | 0.1964 | 0.643 |
| `proj_full` | 0.14133 | 0.02165 | 0.1108 | 0.631 | 0.1849 | 0.702 |
| `proj_no_early` | 0.14133 | 0.02165 | 0.1109 | 0.622 | 0.1804 | 0.726 |

Paired MAE gains (positive favours the first model) with company-clustered 95%
bootstrap intervals. Rows marked * are in `evaluate.COMPARISONS`; the others were
computed the same way (`evaluate.clustered`, seed 42) from the run's predictions.

| Comparison | EPS gain [95% CI] | Revenue gain [95% CI] |
|---|---|---|
| `proj_signals` vs `median_shift` * | +0.0070 [−0.0141, +0.0276] | −0.00003 [−0.00004, −0.00001] |
| `proj_signals` vs `firm_bias` * | −0.0040 [−0.0241, +0.0152] | −0.00003 [−0.00004, −0.00001] |
| `proj_signals` vs `full` | +0.0061 [−0.0173, +0.0394] | +0.00022 [−0.00240, +0.00258] |
| `proj_full` vs `linear_fundamentals` * | 0 (identical points) | 0 (identical points) |
| `proj_full` vs `proj_no_early` * | 0 (identical points) | 0 (identical points) |
| `full` vs `proj_full` * | −0.0026 [−0.0358, +0.0230] | −0.00065 [−0.00293, +0.00164] |
| `proj_full` vs `median_shift` | +0.0035 [+0.0001, +0.0073] | +0.00041 [−0.00032, +0.00113] |
| `proj_full` vs `firm_bias` | −0.0074 [−0.0372, +0.0232] | +0.00041 [−0.00032, +0.00113] |

- **Medians.** For `proj_full` and `proj_no_early` the validation-selected L1 penalty
  (alpha = 0.1 for both targets) zeroes every news input in the q50 regression, so
  their point forecasts equal `linear_fundamentals`. Their gain over `median_shift` is
  `linear_fundamentals`'s. In `proj_signals` the EPS median keeps the firm mean
  surprise and small weights on the late score and early count; the revenue median is
  constant (alpha = 0.3, the top of the grid), a training median just off
  `median_shift`'s.
- **Beat probabilities.** The classifiers do use the scores, but their Brier scores and
  AUCs are no better than `linear_fundamentals` (EPS 0.1108 vs 0.1105, revenue 0.1849
  vs 0.1794). Calibration is Platt on validation, as for every learned classifier.
- **First run** (fold intercepts, before the change above): `proj_signals` EPS MAE
  0.13780 and revenue 0.02209; `proj_full` and `proj_no_early` again equal to
  `linear_fundamentals`. The change did not alter any conclusion.

**Conclusion.** On validation the return projection adds nothing detectable to firm
surprise history or fundamentals for either target, and it is a weaker article-level
predictor of returns than FinBERT. The weak link is stage 1: a linear direction in
mean-pooled ChronoBERT space explains 0.15% of next-session return variance out of
fold. The recency question (early vs no early) cannot be answered by these models,
because no median uses any window score.

### Compute

Stage 1 runs inside every run, before `freeze`: it clusters about 530k pre-validation
articles, streams 385k vectors (about 2.4 GB) from SQLite, and solves seven
eigendecompositions and ten ridge systems of size 768. A full development run used
167 s user and 53 s system CPU; its stage-1 share was not timed separately. Wall time
was 21–28 minutes only because the machine was shared and swapping. No new
dependencies, downloads or caches.

## Limitations

- The penalty for training folds is chosen once with all pre-validation years, including
  each training event's own years. This is one scalar per run.
- Training folds include later years (a 2020 event is scored by a fit that includes
  2021–2023). Fitting only on earlier years would leave the 2019–2020 events with almost
  no data.
- Validation events in early 2024 have news from late 2023, whose returns are in the
  full projection's fitting sample. Those returns were public before the cutoff, so this
  is not leakage, but it is in-sample for those articles, unlike training rows.
- GDELT record times can lag publication, so some reactions fall in the session before
  the window. Returns exclude dividends.
- The winsorizing bounds use the whole fitting sample, not each fold.

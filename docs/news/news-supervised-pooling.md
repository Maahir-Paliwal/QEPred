# Supervised news components (PLS) and relevance-weighted pools

Workstream 4 of 5 on the news representation. Branch `news-supervised-pooling`.
Everything below the "Validation results" heading was written after the first
development run; everything above it was fixed and committed before it.

## Question

The `full` model turns each window's mean ChronoBERT vector into 32 (or 16, 64) training
PCA components. PCA keeps the directions of largest variance in headline embeddings, and
those mostly encode which company and which topic a story is about. With 340 training
events, the stage-two learner may never find the few directions that matter for the
surprise. This workstream asks two narrower questions:

1. **Part A.** Do a handful of directions chosen for their covariance with the training
   surprise (partial least squares) carry more than the PCA components?
2. **Part B.** Does weighting each story by a fixed relevance score, instead of a plain
   mean, keep decisive stories from being diluted?

## Research summary

Citations are from the author's reading; they were not re-fetched in this session.

- **Supervised versus unsupervised factor extraction.** When the predictors share
  strong factors that are irrelevant to the target, principal components spend their
  first directions on those factors. PLS and the three-pass regression filter choose
  directions by covariance with the target and forecast better in that setting
  (Kelly and Pruitt 2015, *J. Econometrics* 186(2); Kelly and Pruitt 2013, *J. Finance*
  68(5)). Finance applications: aligned investor sentiment by PLS predicts returns where
  the PCA index does not (Huang, Jiang, Tu and Zhou 2015, *RFS* 28(3)); Light, Maslov and
  Rytchkov 2017 (*RFS* 30(4)) aggregate firm characteristics by PLS. Gu, Kelly and Xiu
  2020 (*RFS* 33(5)) compare PCR and PLS and find PLS usually ahead in small-signal
  return prediction, both far behind trees and nets on large samples. The PLS algorithm
  is NIPALS (Wold, Sjöström and Eriksson 2001, *Chemometr. Intell. Lab. Syst.* 58).
- **Supervised text selection.** Text signals for returns and fundamentals are small and
  sparse; screening words or directions on the target before projection beats
  unsupervised topic or embedding summaries (Ke, Kelly and Xiu 2019, NBER WP 26186,
  "Predicting returns with text data"; Kelly, Manela and Moreira 2021, *JBES* 39(2),
  "Text selection").
- **Cross-fitting.** A projection fitted with the training labels and then fed to a
  second learner on the same rows leaks the labels into the features, so the second
  stage sees overfitted components. Out-of-fold first-stage outputs are the standard
  remedy (Wolpert 1992, "Stacked generalization", *Neural Networks* 5(2); Chernozhukov
  et al. 2018, *Econometrics J.* 21(1)). Folds here are calendar years.
- **Standardizing transformer embeddings.** A few "rogue" dimensions of transformer
  embeddings have very large variance and dominate dot products without carrying
  meaning (Timkey and van Schijndel 2021, EMNLP). A covariance criterion on raw vectors
  would be dominated by them, so inputs are standardized on the fitting rows.
- **Relevance of individual stories.** Negative-word tone in firm-specific news predicts
  earnings (Tetlock, Saar-Tsechansky and Macskassy 2008, *J. Finance* 63(3)), and
  identified, firm-relevant news moves prices far more than unidentified stories
  (Boudoukh, Feldman, Kogan and Richardson 2019, *RFS* 32(3)). This motivates
  up-weighting strongly toned stories and the company's own releases.
- **Learned attention pooling** (Ilse, Tomczak and Welling 2018, ICML, attention-based
  multiple-instance learning) is the natural learned version of Part B. It is Part C,
  an optional stretch.

**Choice.** Replace PCA by a cross-fitted univariate PLS projection with at most six
components (Part A), and add fixed relevance-weighted pools as an alternative input to
the same projection (Part B). Part C is not run (see Limitations).

## Design (fixed before the first development run)

### Inputs and windows

- Pools: the existing window mean vectors `Observation.news[subset].pools[w]` (768-d
  ChronoBERT, `w` in early/middle/late), unchanged. Part B adds `pools["<w>_weighted"]`
  for the `all` subset only.
- **How windows combine: one shared projection per model and target, applied to each
  window**, as the shared training PCA is applied to each window. The projection is
  fitted on the stacked (event, window) pairs of nonempty pools, each labelled with its
  event's surprise. Each window then gets its own k scores (`<w>_news_pls_01` …), so
  importance can still be read by window and `pls_full` differs from `full` only in the
  projection.
- **Empty windows** have no pool, contribute no pair to the fit and get missing scores,
  never zeros. The stage-two learners handle them exactly as they handle missing PCA
  components: XGBoost natively, the linear model through its training-fitted
  missingness indicator and training-median fill. Every event also carries its window
  article counts (0 for an empty window) as features.

### Projection (fitted per model and target, training rows only)

- Inputs standardized by the fitting rows' per-dimension mean and SD (SD below 1e-12
  set to 1).
- Target: the surprise clipped to the fitting rows' 1st and 99th percentiles, then
  centred over the fitting pairs, so a few extreme surprises cannot set the directions.
- Univariate PLS by NIPALS, implemented in `supervised.py` (about 20 lines) rather than
  scikit-learn, because scikit-learn flips component signs by the largest weight, which
  could flip signs between folds. Here every component covaries positively with the
  target it was fitted on, so out-of-fold and full fits share a sign convention. Scores
  are nested, so one six-component fit serves every k.
- **Cross-fitting.** Folds are calendar years of the prediction timestamp (UTC). A
  training row's scores come from a projection fitted, with its own clip bounds and
  standardization, on the training rows of the other years. Validation rows (and any
  later rows) use the projection fitted on every training row. With a single training
  year no out-of-fold fit exists; those scores are left missing and counted
  (`out_of_fold_missing` in `selection.json`). The V0 design has 2019–2023 training
  rows, so this happens only in fixtures.

### Relevance weights (Part B)

Fixed and never fitted. For each canonical (de-duplicated) story in a window:
`weight = factor × (|FinBERT sentiment| + 0.05)`, with `factor = 3` for company-published
sources (`prnewswire`, `sec-8k`) and 1 otherwise (GDELT). The 0.05 floor keeps a window
of neutral stories from having zero total weight. The weighted pool is
`Σ weight × vector / Σ weight` over the window's stories, with the same stories, windows
and point-in-time selection as the plain mean (`news.news_features`).

### Models

| Name | Inputs | Learner |
|---|---|---|
| `pls_full` | `full`'s non-semantic inputs plus PLS scores of the early, middle and late mean pools | `full`'s XGBoost: q10/q50/q90 quantile trees and a beat classifier, depth grid, 80 rounds, Platt calibration on validation (`models.select`, unchanged) |
| `linear_pls_full` | Same inputs and the same projection as `pls_full` | `linear_full`'s L1 quantile regressions and L1 logistic classifier (`baselines.select_linear`, unchanged) |
| `pls_no_early` | `no_early`'s non-semantic inputs plus PLS scores of the reclustered middle and late pools (`news["no_early"]`), with its own projection | As `pls_full` |
| `pls_weighted` | As `pls_full` with the relevance-weighted pools | As `pls_full` |

### Grids (fixed now; never widened after seeing validation)

| Setting | Grid | Selection |
|---|---|---|
| `pls_components` (new design setting) | 1, 2, 3, 4, 6 | Jointly with depth by validation MAE of q50, as `full` selects its PCA size; ties go to fewer components |
| depth | `depths` [2, 4] (unchanged) | As `full` |
| linear α, beat α | unchanged | As `linear_full` |

So each XGBoost PLS model has 10 candidates against `full`'s 6, and `linear_pls_full`
25 against `linear_full`'s 15.

### Comparisons appended to `evaluate.COMPARISONS`

`pls_full` vs `fundamentals`, vs `full`, vs `pls_no_early`, vs `median_shift` and vs
`firm_bias`; `linear_pls_full` vs `linear_fundamentals`; `pls_weighted` vs `pls_full`.

### Point-in-time argument

- PLS sees only window pools that `news.py` already builds from articles inside the
  event's own windows (previous release to cutoff, metadata as of the cutoff). The
  weighted pools use the same stories and sentiment. A test adds a company release one
  microsecond after the cutoff and checks every pool is unchanged. An article stamped
  exactly at the cutoff is included, as it is for the existing pools
  (`articles_as_of` keeps `published <= cutoff`).
- No new text model: ChronoBERT vectors and FinBERT sentiment from the existing cache,
  already gated by `encoding.py` (training data ends 2018-10-11 at the latest). The gate
  removes no further events.
- All learned quantities (standardization, clip bounds, PLS directions, trees, linear
  coefficients, imputation) use training rows; validation selects k, depth and
  penalties and fits the Platt calibrators, as for the existing models. Training-row
  features are out-of-fold. Tests check that a row's own label cannot reach its
  scores, that validation pools never change the fitted projection, and that empty
  windows stay missing.
- All models are fitted and pickled in `runner.freeze` with the other baselines, before
  any holdout feature is built.

## Validation results (2024, 78 events, 25 companies)

Development run `artifacts/news-supervised-pooling-dev` on archive `v0-2026-12-22d` with
`data/designs/v0_final.json`, unchanged. Validation selected k and depth and fitted the
calibrators, so these are development diagnostics, not evidence. Gains are base minus
candidate, so positive favours the candidate. Intervals are 95% company-clustered
bootstrap intervals from `comparisons.json` (2,000 draws).

### Point accuracy and beat probabilities

| Model | EPS MAE | EPS Brier | EPS AUC | Revenue MAE | Revenue Brier | Revenue AUC |
|---|---:|---:|---:|---:|---:|---:|
| `median_shift` | 0.14487 | 0.1147 | 0.500 | 0.02206 | 0.2025 | 0.500 |
| `firm_bias` | 0.13396 | 0.1178 | 0.521 | 0.02206 | 0.1983 | 0.617 |
| `fundamentals` | 0.15810 | 0.1044 | 0.726 | 0.02269 | 0.1981 | 0.610 |
| `full` | 0.14398 | 0.1095 | 0.650 | 0.02230 | 0.2025 | 0.498 |
| `linear_full` | 0.14144 | 0.1091 | 0.676 | 0.02184 | 0.1854 | 0.700 |
| `pls_full` | 0.15484 | 0.0993 | 0.706 | 0.02184 | 0.1988 | 0.609 |
| `pls_no_early` | 0.15684 | 0.1011 | 0.701 | 0.02173 | 0.1894 | 0.656 |
| `pls_weighted` | 0.15671 | 0.1004 | 0.728 | 0.02145 | 0.1984 | 0.594 |
| `linear_pls_full` | 0.14133 | 0.1096 | 0.628 | 0.02151 | 0.1766 | 0.741 |

Brier scores of the learned models are flattered by validation calibration; the naive
baselines' probabilities use training data only.

### Paired MAE gains

| Comparison | EPS gain [company 95%] | Companies improved | Revenue gain [company 95%] | Companies improved |
|---|---|---:|---|---:|
| `pls_full` vs `fundamentals` | +0.0033 [−0.0130, +0.0209] | 14/25 | +0.00085 [−0.00138, +0.00281] | 16/25 |
| `pls_full` vs `full` | −0.0109 [−0.0249, +0.0029] | 7/25 | +0.00046 [−0.00210, +0.00287] | 12/25 |
| `pls_full` vs `pls_no_early` | +0.0020 [−0.0087, +0.0110] | 15/25 | −0.00011 [−0.00206, +0.00175] | 13/25 |
| `linear_pls_full` vs `linear_fundamentals` | 0 (identical forecasts) | 0/25 | +0.00014 [−0.00007, +0.00033] | 17/25 |
| `pls_full` vs `median_shift` | −0.0100 [−0.0519, +0.0220] | 11/25 | +0.00022 [−0.00214, +0.00276] | 13/25 |
| `pls_full` vs `firm_bias` | −0.0209 [−0.0671, +0.0160] | 10/25 | +0.00022 [−0.00214, +0.00276] | 13/25 |
| `pls_weighted` vs `pls_full` | −0.0019 [−0.0057, +0.0019] | 12/25 | +0.00040 [−0.00029, +0.00109] | 15/25 |

Every interval includes zero. On EPS, `pls_full` is worse than `full` by about a cent
(7 of 25 companies improve) and loses to `firm_bias`; `linear_pls_full`'s L1 penalty
zeroed every PLS score, so its EPS forecasts equal `linear_fundamentals`'. On revenue all
PLS models are marginally ahead of their references, within noise. Relevance weighting
(Part B) changes nothing detectable. By the decision rules in
[baselines §8](../baselines.md), there is **no evidence on validation** that PLS
components add to fundamentals, to PCA components or to a constant bias correction.

### Selected settings

| Model | EPS | Revenue |
|---|---|---|
| `pls_full` | k = 6 (grid edge), depth 2 | k = 1 (grid edge), depth 4 |
| `pls_no_early` | k = 2, depth 2 | k = 3, depth 4 |
| `pls_weighted` | k = 2, depth 2 | k = 1 (grid edge), depth 4 |
| `linear_pls_full` | k = 1 (edge), α = 0.1, all PLS coefficients zero | k = 2, α = 0.1 |

The grid was not widened. Validation MAE varies little across k (EPS 0.155–0.166 at
depth 2), so the choice of k is mostly noise.

### What the projections learn

Correlation of each component with the clipped training surprise, pooled over
windows (`selection.json`, training rows only):

| | Component 1 | 2 | 3 |
|---|---:|---:|---:|
| EPS, in-sample (full fit) | 0.43 | 0.35 | 0.20 |
| EPS, out-of-fold | 0.33 | 0.11 | 0.28 |
| Revenue, in-sample | 0.35 | 0.22 | 0.14 |
| Revenue, out-of-fold | 0.08 | 0.19 | −0.11 |

Cross-fitting matters: in-sample correlations overstate the out-of-fold ones, badly
for revenue. The EPS component 1 keeps a real out-of-fold correlation of 0.33 across
years, but the headline loadings show why it does not help:

Scoring all 392,387 distinct training-period (2019-09-22 to 2023-12-31) article texts
with the full-training `pls_full` component 1:

- **EPS, highest:** Google product and search headlines ("Google brings contextual
  search suggestions… to Chrome", "Google Photos gets new search, map view"), Amazon
  search. **Lowest:** Boeing 737 MAX and airline-fleet headlines. Highest company means:
  GOOGL, AMZN, MSFT, AAPL; lowest: HON, XOM, PEP, MRK, UNP.
- **Revenue, highest:** Apple devices, Nvidia and semiconductor analyst pieces.
  **Lowest:** Boeing 737 MAX groundings and Union Pacific rail headlines. Highest company
  means: NVDA, PEP, KO, INTC, AAPL; lowest: BA, XOM, UNP, VZ, UNH.
- Company identity explains 20% (EPS) and 34% (revenue) of the variance of
  article-level component-1 scores, and more of window pools, which average out
  within-company noise. The relevance-weighted projection loads on the same headlines.

So the most surprise-covariant direction is still **firm and sector identity**: big
tech had large positive USD EPS surprises in 2020–2023 and Boeing negative ones. PLS
rediscovers the firm-level bias that `firm_bias` and the prior-surprise features already
encode, which is why it adds nothing to them. It does not find event-specific news
content.

## Limitations and next steps

- Validation has 78 events and has been used many times; the PLS grid adds four
  candidates per XGBoost model. Nothing here is test evidence.
- **Part C (learned attention pooling) was not run.** It needs article-level vectors in
  every `Observation` (the pipeline keeps only window means), which means changes to the
  shared `news.py`/`dataset.py` data contract and a large memory increase. It would also add
  another learned layer on 340 events after fixed relevance weighting showed no effect.
- The supervised signal is dominated by between-firm differences. A natural follow-up,
  not run here, is to fit the projection on the surprise **after removing the firm's
  prior-surprise level** (for example the training `firm_bias` residual, or within-firm
  demeaned surprises), so the directions must explain within-firm, event-to-event
  variation. EPS surprises in USD per share also scale with the share price; a
  price-scaled EPS target would stop high-EPS firms dominating the covariance.
- The weighted pools use a single fixed weighting (×3 company sources, |sentiment| +
  0.05). Other fixed weightings were not tried, so that validation is not mined further.
- `articles_as_of` includes an article stamped exactly at the cutoff
  (`published <= cutoff`). The shared spec asks for "at or after the cutoff is
  excluded"; this branch keeps the existing inclusive rule so existing models stay
  byte-identical, and tests the strictly-after case. The PM should decide whether the
  boundary should be strict.

## Reproducibility checks

- A repeat run (`artifacts/news-supervised-pooling-dev-repeat`) gave byte-identical
  `model_predictions.jsonl` rows for every model, an identical `metrics.json` and the
  same `models_sha256`.
- Every existing model's rows in `validation/model_predictions.jsonl` are byte-identical
  to the reference run `artifacts/v0-freeze-2026-12-23`, and so are their
  `selection.json` entries. Only `models_sha256` changes, because `models.pkl` gains the
  PLS models.

## Feedback round: firm-demeaned PLS (`pls_residual`)

**Designed after seeing validation diagnostics.** The PM requested this variant after the
results above showed PLS component 1 encoding firm identity. Its design responds to
what validation showed, so its validation numbers are even weaker evidence than those
above. The design below was committed before its first development run.

- **Target:** the training surprise minus the firm's own point-in-time level,
  `mean_{t}_surprise_last_4q` with fallback to `previous_{t}_surprise` (the inputs
  `firm_bias` reads), then clipped to training 1st/99th percentiles and centred as for
  `pls_full`.
- **Inputs:** each window pool (mean pools, `all` subset) minus the mean of the same
  firm's pools for that window at strictly earlier cutoffs, drawn from rows available to
  the run: training rows for training rows; training plus earlier validation rows for
  validation rows (the frozen model stores training and validation pools, inputs only,
  so the same rule extends to the test). At least two earlier nonempty pools for that
  window are required; otherwise the input is missing, never zero. Standardized as now.
- **Projection:** PLS cross-fitted by calendar year exactly as `pls_full`; k grid
  [1, 2, 3, 4, 6]. A fit whose clipped target is constant over its pools is not made
  and its scores stay missing (this happens only in fixtures; recorded in
  `selection.json` as a fold with `pairs: null` or `fitted: false`).
- **Stage two:** point = `firm_bias` point + an L1 linear median regression of the
  residual (surprise − `firm_bias` point) on the 3k window scores (k per window), after
  the existing training preprocessor (missingness indicator, median fill, clipping,
  scaling). q10 and q90 the same way at the chosen α. k and α (the existing `alphas`
  grid) are chosen jointly by validation MAE of the point; ties go to larger α, then
  fewer components. **Beat probability: `firm_bias`'s training-only beta-binomial firm
  rate**, so Brier and AUC equal `firm_bias`'s by construction; only the point and
  interval test the news.
- **Comparisons appended:** `pls_residual` vs `firm_bias` (key), vs `median_shift`, vs
  `pls_full`.

### `pls_residual` validation results (written after its first run)

Run `artifacts/news-supervised-pooling-dev2`; the repeat run
`artifacts/news-supervised-pooling-dev2-repeat` is byte-identical (all models' rows,
`metrics.json`, `models_sha256`). All 20 existing models and the four earlier PLS
models have byte-identical validation rows to the reference and to the first
development run.

| Model | EPS MAE | Revenue MAE | EPS 80% coverage / width | Revenue 80% coverage / width |
|---|---:|---:|---|---|
| `median_shift` | 0.14487 | 0.02206 | 0.910 / 0.700 | 0.897 / 0.0895 |
| `firm_bias` | 0.13396 | 0.02206 | 0.923 / 0.714 | 0.897 / 0.0895 |
| `pls_full` | 0.15484 | 0.02184 | 0.897 / 0.658 | 0.859 / 0.0869 |
| `pls_residual` | 0.13199 | 0.02106 | 0.910 / 0.720 | 0.885 / 0.1063 |

Brier and AUC equal `firm_bias`'s by construction (EPS 0.1178 / 0.521, revenue
0.1983 / 0.617).

| Comparison | EPS gain [company 95%] | Improved | Revenue gain [company 95%] | Improved |
|---|---|---:|---|---:|
| `pls_residual` vs `firm_bias` | +0.0020 [−0.0001, +0.0043] | 16/25 | +0.00100 [−0.00064, +0.00261] | 15/25 |
| `pls_residual` vs `median_shift` | +0.0129 [−0.0186, +0.0432] | 16/25 | +0.00100 [−0.00064, +0.00261] | 15/25 |
| `pls_residual` vs `pls_full` | +0.0228 [−0.0146, +0.0687] | 14/25 | +0.00078 [−0.00230, +0.00385] | 13/25 |

(Revenue `firm_bias` chose κ = 0, so it equals `median_shift` there.)

**Read this as noise, not signal.** Every interval includes zero, and the small
gains over `firm_bias` are what selecting the best of 25 (k, α) candidates on the same
78 events would produce:

- Both targets chose the **smallest penalty** in the grid (α = 0.003, grid edge). EPS
  chose k = 1 with three nonzero coefficients, one of them the missingness indicator
  for the early window (firm has fewer than two earlier early-window pools), which is not
  news content. Most other candidates lose to `firm_bias` (EPS k = 3, α = 0.003:
  0.1408 against 0.1340); at α ≥ 0.1 every coefficient is zero and the model equals
  `firm_bias`.
- **No out-of-fold signal in training.** The residual components' correlations with
  the residual target are 0.17–0.23 in-sample but about zero out of fold (EPS
  0.03, 0.06, −0.09, 0.02, 0.03, 0.02; revenue −0.05, 0.06, −0.01, −0.09, −0.04, −0.11).
  Firm-demeaning removed the firm-identity covariance, as intended, and nothing that
  transfers across years remains.
- Revenue intervals widen (0.106 against 0.090) without better coverage.

**What residual component 1 loads on.** All 392,387 distinct training-period article
texts were scored after subtracting each firm's mean training-period article vector (an
approximation to the model's earlier-pool mean). Because of that subtraction the
company share of variance is zero by construction, so it carries no information here.

- **EPS, highest:** Benzinga multi-ticker market wraps and listicles from 2023
  ("10 Information Technology Stocks Whale Activity In Today's Session…", "Benzinga's
  Top Ratings Upgrades, Downgrades For August 31, 2023…"). **Lowest:** single-company
  negative big-tech stories ("Google Employee Says She Was Laid Off Hours After Giving
  Birth", "Alphabet Shares Fall After Quarterly Earnings Reveal Slowing Revenue Growth",
  tax and capex pieces on Amazon, Apple, Microsoft).
- **Revenue, highest:** the same 2023 Benzinga market-wrap format. **Lowest:** 2020
  COVID-era company headlines ("Apple revenue to take coronavirus hit", "Amazon drops
  COVID-19 paid sick leave", "Costco gets coronavirus profit boost").

Once firm identity is removed, the most surprise-covariant direction in training is
**period and source format** (2020 pandemic coverage versus the 2023 Benzinga wrap
style), not event-specific content. That kind of direction cannot transfer to a
held-out year, which is why its out-of-fold correlation is about zero. It also points
at a data issue for every news model: the GDELT mix changes over time (Benzinga
multi-ticker wraps mention many firms and dominate 2023), so text features partly
encode the calendar.

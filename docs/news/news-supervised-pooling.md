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

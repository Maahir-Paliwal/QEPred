# V0 experiment protocol

Use [the specification](../specs/v0_spec.md) for the research questions. For each
target, the null is that adding news does not reduce expected absolute surprise
error. The alternative is a reduction on later, unseen releases. The early-news
comparison asks the same question conditional on later windows. Both targets use
the same event cohort. Ties are retained and count as non-beats.

## News scope: company disclosures

The [specification](../specs/v0_spec.md) asks whether *news* improves forecasts. The
free sources collected so far contain only what companies published themselves, so on
2026-12-20 the project owner approved studying company disclosures for now.

- The question becomes whether company disclosures help predict surprises. Do not report
  a result, positive or null, as evidence about independent news coverage.
- Companies choose what to announce and which wire to use, so counts reflect company
  practice as well as events. Compare companies with care.
- 8-K records carry item titles only. The spec defers 8-K text embeddings to V1.
- Keep `preliminary: true`. Independent news can restore the original question later.

## Text models

On 2026-12-20 the project owner approved these models and the availability rule.

| Role | Model | Training data ends | Licence |
|---|---|---|---|
| Financial sentiment | `ProsusAI/finbert`, pinned commit `0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031` | About 2018-10 (financial data 2013) | CC BY-NC-SA 4.0, non-commercial |
| Embedding encoder | `manelalab/chrono-bert-v1-20171231`, pinned commit `02bde7f9d3d8c55c1e44d7e3ee071f374a1b9bb4` | 2017-12-31 | MIT |

- **Availability rule:** a frozen model is available for an event when its training data
  ends before the prediction cutoff. Release dates are recorded but do not gate events,
  because what a model can know is bounded by its training text. The gate is the latest
  training-data end across all models used. With these two it is about 2018-10-11, so
  earlier events stay excluded unless an exception is approved.
- Use one ChronoBERT vintage for every event, so training and test share one embedding
  space and PCA fitted on training data stays valid.
- ChronoBERT cosine similarities are not calibrated: unrelated headlines score about
  0.97. Duplicate detection therefore uses headlines, timing and publisher only until
  a `duplicate_threshold` is calibrated on training-period pairs
  ([duplicate detection](archive.md#duplicate-detection)).
- `encoder.json` records each model's revision, licence, training-data end and release
  date. Only the training-data end gates events
  ([embeddings](archive.md#embeddings-and-financial-sentiment)).
- Never commit model weights. Record each model's commit, licence and training-data end
  in the run manifest. FinBERT's licence rules out commercial use.
- **Optional scoring model, not yet approved by the owner:** `openai-community/gpt2-xl`,
  pinned commit `15ea56dee5df4983c59b2538573817e1667135e2`, Modified MIT licence. Its card
  says the training data cut off at the end of 2017 (WebText links through Dec 2017); the
  gate uses the model date, 2019-02-28, as a conservative end. It is used only with
  `--forecast-cache`, joins the availability gate then, and removes no event from the
  2019-09-22 design ([method](news/news-llm-forecast.md)).

## Design file

The runner accepts a JSON object like [the fixture design](../tests/fixtures/demo.json).
Supply four offset-aware timestamps. Assign events by prediction time to
`[train_start, validation_start)`, `[validation_start, test_start)` and
`[test_start, end)`. Purge any label first available at or after the next boundary.
Supply earlier records for financial and previous-surprise history.
Use 5–10 training years when available, one validation year and the last two years
for evaluation. Use `preliminary: false` for a research run. The minimum checks
require 100–300 companies including non-megacaps, three training years, one
validation year and one test year. Short feasibility studies and the fictional
fixture require `preliminary: true`. Report any previous use of the holdout in
`prior_test_exposure`, including any earlier runs on the same period.

Optional settings and implementation choices follow.

| Setting | Default | Use |
|---|---|---|
| `buffer_minutes` | 5 | Before the XNYS close on AMC day or the previous trading day for BMO. Uses actual holiday and shortened sessions. Increase for uncertain timestamps. |
| `max_consensus_age_days` | 7 | Calendar-day age limit for current and each prior event's own consensus. Document any change before testing. |
| `seed` | 42 | PCA, XGBoost, permutation and bootstrap sampling. |
| `depths` | [2, 4] | Candidate tree depths. |
| `rounds` | 80 | Boosting rounds at learning rate 0.06. |
| `shrinkage` | [0, 0.25, 0.5, 0.75, 1] | `firm_bias` shrinkage κ toward the training median. |
| `persistence_weights` | [0, 0.5, 1] | `firm_bias` weight w on the previous surprise against the four-quarter mean. |
| `beat_strengths` | [0.5, 1, 2, 4, 8, 16, 64] | `firm_bias` beta-binomial strength μ, chosen by training log loss. |
| `alphas` | [0.003, 0.01, 0.03, 0.1, 0.3] | L1 penalty for the `linear_*` quantile models. |
| `beat_alphas` | [0.0003, 0.001, 0.003, 0.01, 0.03] | Per-observation L1 penalty for the `linear_*` beat classifiers. |
| `recency_lambdas` | [0, 0.5, 1, 2] | `sentiment_decay` window weights (λ², λ, 1) for early, middle and late. |
| `pls_components` | [1, 2, 3, 4, 6] | Supervised (PLS) news component counts for the `pls_*` models ([supervised pooling](news/news-supervised-pooling.md)). |
| `analog_dimensions` | [16, 32] | Whitened PCA components for the `analog_*` models, capped at the fitted size. |
| `analog_neighbours` | [5, 10, 20, 40] | Number of neighbours k for the `analog_*` models. |
| `analog_temperatures` | [0.05, 0.1] | Softmax temperatures on cosine similarity for the `analog_*` models; uniform weights are always a candidate. |

Baseline grids must be strictly increasing. Fix them before any run and never widen
them after seeing validation results.

The importer validates and hashes all input tables. Development builds omit
holdout observations from feature engineering, target statistics, training and
evaluation. The optional final run freezes choices before constructing holdout
features. Historical information that becomes public during the holdout can
enter a later event's features. No model updates use holdout labels. Each run
requires a new directory. A separate directory cannot guarantee an untouched
test if a person has already inspected that period.

## Feature and quality rules

- Use the latest eligible matching consensus. Reject unknown or inconsistent
  timing, nonpositive revenue denominators, missing actuals, zero analyst counts
  and unverified news coverage. Require four contiguous matching reported quarters
  and the immediately previous surprise. Store the first exclusion reason for each
  ineligible event. Structural archive errors fail the import.
- EPS surprise is actual minus consensus. Revenue surprise divides that difference
  by consensus. Reconstruct EPS by addition and revenue by multiplying consensus
  by one plus surprise. For growth use absolute prior revenue as denominator,
  leaving zero denominators missing. Acceleration is the difference between two
  successive QoQ growth rates. YoY compares quarter −1 with −5. Four-quarter
  surprise summaries require complete histories and use population dispersion.
- Market returns use exact completed-session endpoints, including the last close
  at or before the prior release. Daily volatility is the unannualized population
  standard deviation of 20 simple returns. Relative volume divides latest volume
  by its trailing 20-session average, including the current session for
  `current_relative_volume` and excluding it for `relative_volume_20d`.
  Missing or split-incompatible prices leave affected features missing.
- Split elapsed UTC time from previous release to cutoff into thirds. Exact
  internal boundaries belong to the later window. Cluster within 48 hours of
  the earliest canonical story by normalized headline, publisher and embedding
  cosine similarity. Count canonical articles once and record raw syndication
  counts. Average their vectors per window. Empty windows have zero counts,
  missing sentiment and missing components. Keep missing values for XGBoost.
  Recluster restricted windows independently and remove the all-quarter count.
- Use the reviewable source IDs and effective timestamps in event features to
  trace input vintages. Ensure the archive's schedule knowledge, accounting
  adjustments, universe and model training history are independently verifiable.

## Models and validation

| Name | Inputs |
|---|---|
| `consensus` | Zero correction. Training beat rates and empirical quantiles serve as separate probability and distribution references. |
| `fundamentals` | Consensus, analyst counts, historical financials and prior errors. |
| `news` | Consensus, analyst counts, news components, sentiment and counts. |
| `full` | All of the above and market features. |
| `market_control` | Fundamentals and market features. |
| `sentiment_volume` | Full model without semantic components. |
| `pooled` | Full model with a single pooled semantic vector and the same window metadata. |
| `early`, `late`, `no_early` | Full model restricted to early, late or middle plus late news respectively. |
| `median_shift` | Consensus plus the training-median surprise. Quantiles and beat rate as `consensus`. |
| `mean_shift` | As `median_shift` with the training-mean surprise. Diagnostic only, never a primary comparison. |
| `firm_bias` | Training median plus κ times the departure of a recency-weighted firm surprise history from it. Training residual quantiles and a beta-binomial firm beat rate. |
| `linear_fundamentals`, `linear_full`, `linear_market_control`, `linear_no_early` | The XGBoost model's inputs and training PCA, with L1 linear quantile regression and an L1 logistic beat classifier. |
| `sentiment_all`, `sentiment_no_early`, `sentiment_decay` | Linear quantile and logistic regressions on the firm four-quarter mean surprise and a count-weighted mean sentiment over all windows, the reclustered middle and late windows, or recency weights chosen on validation. |
| `pls_full`, `pls_no_early`, `pls_weighted` | `full` (or `no_early`) with PLS scores of the window pools in place of PCA components: one projection per target fitted on stacked training pools, cross-fitted by calendar year for training rows. `pls_weighted` uses fixed relevance-weighted pools ([supervised pooling](news/news-supervised-pooling.md)). |
| `linear_pls_full` | `linear_full`'s learner on `pls_full`'s inputs and projection. |
| `proj_signals`, `proj_full`, `proj_no_early` | L1 linear quantile and logistic models on news scored by a ridge projection learned from article-level next-session market-adjusted returns: the firm four-quarter mean surprise, or the `linear_fundamentals` inputs, plus the mean projected score and story count per window and overall. `proj_no_early` uses the reclustered middle and late windows only. Training rows use a projection fitted without their own news years ([return projection](news/news-return-projection.md)). |
| `analog_news`, `analog_no_early`, `analog_fundamentals` | `firm_bias` plus the mean residual of the k most similar training events of other firms, by firm-demeaned, whitened news pools (all windows, or the reclustered middle and late windows) or by fundamentals and surprise history ([analogues](news/news-analogues.md)). |
| `llm_zero_shot` | Only with `--forecast-cache`. A zero-shot GPT-2 XL score, log P(beat) − log P(miss) given consensus, last quarter's surprise and the event's headlines, mapped to the surprise by unpenalized q10/q50/q90 regression on training rows; Platt-scaled score as beat probability ([method](news/news-llm-forecast.md)). |
| `llm_firm`, `llm_no_news`, `llm_no_early` | As `llm_zero_shot` with the firm four-quarter mean surprise as a second input and a logistic beat classifier, using the full prompt, the prompt without headlines, or middle and late headlines only. |
| `extract_signals`, `extract_full`, `extract_no_early` | Optional, with `--extract-cache`. L1 linear quantile and logistic regressions (the `linear_*` machinery) on language-model signal shares per window: the firm four-quarter mean surprise plus all-window signals, the `linear_fundamentals` inputs plus all-window signals, or the same with reclustered middle and late signals ([news-llm-extract](news/news-llm-extract.md)). |

For each semantic model, fit PCA to nonempty **training** pools from its allowed
windows. Evaluate 32, 16 and 64 components by validation median MAE for each
target, together with the depth grid. Preliminary mode skips sizes exceeding
the encoder dimension or the number of training pools minus one. At least 17
nonempty pools and 16 dimensions are needed for each semantic experiment.
The selected depth and representation also apply to the lower and upper quantiles
and a distinct beat classifier. The point estimate remains the median when
bounds cross. Clamp crossed bounds to that median and report the count.

### Reference baselines

The [baseline recommendation](baselines.md) specifies these models (§6); the
[specification](../specs/v0_spec.md) §9 lists them. They use only existing
point-in-time fields and fit every learned quantity on training rows.

- `firm_bias` reads only prior-release fields: `previous_{t}_surprise`,
  `mean_{t}_surprise_last_4q` and `{t}_beat_rate_last_4q`. A missing four-quarter
  mean falls back to the previous surprise. The row's `missing mean_{t}_surprise_last_4q`
  flag marks it, and `selection.json` counts fallbacks. κ = 0 is one candidate, so the
  default grid has 13.
- `linear_*` models add a 0/1 indicator for each column missing in training (one per
  distinct training missingness pattern), impute training medians, clip to training 1st
  and 99th percentiles, standardize and drop constant columns. Stored features stay
  missing. Values missing only outside training are imputed without an indicator and
  counted in `baseline_imputation.json`. The q50 grid is the PCA size by α; q10 and q90
  reuse the chosen setting. The L1 logistic beat classifier, at the chosen PCA size,
  has its own per-observation penalty grid `beat_alphas` (sklearn `alpha` is that times
  the training count). It is chosen by validation log loss after Platt scaling, the
  validation use XGBoost calibration already makes, with ties going to the larger
  penalty. It uses seeded SAGA for bit-reproducible fits.
- `sentiment_*` models clip and standardize the two inputs on training rows and fit
  unpenalized quantile regressions and a default logistic classifier.
- Selection uses validation MAE of the point forecast. Ties go to the simpler candidate:
  larger α, then fewer PCA components; smaller κ, then smaller w; λ nearest 1 (equal
  weighting), then smaller λ. The beta-binomial strength uses training log loss, with
  ties going to the larger strength.
- Learned classifiers (`linear_*`, `sentiment_*`) are calibrated on validation like
  XGBoost. Naive probabilities use training data only. Validation calibration therefore
  flatters learned models on validation Brier score and log loss.
- All baselines are fitted and pickled in `models.pkl` before any holdout feature is
  built.

Calibrate classifier margins on validation observations with Platt scaling.
Use isotonic regression with at least 1,000 validation observations and at least
100 in each class. Both training and validation need both classes for each
target. Validation scores reflect selection and calibration on those observations.

## Reading a run

- `manifest.json` records the command, snapshot hashes, source versions, fixed
  universe, experiment settings, code and dependency identities. `selection.json`
  records the candidate scores, feature order and chosen settings. Its `baselines`
  entry holds every baseline's grid scores, chosen settings, grid-edge flags, linear
  coefficients by feature and group with nonzero counts, the `sentiment_decay` λ
  profile and the `firm_bias` (w, κ, μ). `models.pkl` stores all trees, PCA,
  calibration, baselines and training references. Only load trusted
  artifacts with the matching environment.
- `audit.json` reports coverage, missingness, class balance, source use and
  exclusions. `exclusion_audit.jsonl` lists affected events. Check year and firm
  counts, sector mix, unusual target ranges and missing features before drawing
  conclusions. Firm-quarters may share shocks. Treat distinct dates and firms
  as coverage measures, not independent sample sizes.
- `train/` and `validation/` contain keyed features and labels. The exported
  feature table includes the full available training PCA basis. Selected models
  consume their recorded subset. With `--final`, holdout audits are in
  `holdout/` and results are in `holdout/test/`.
- Open `report.md` for an overview. `model_predictions.jsonl` includes both
  targets, consensus, surprise point and quantiles, reconstructed actual forecasts,
  beat probabilities and flags. `metrics.json` includes overall, megacap, year,
  sector and volatility groups. The training median defines volatility regimes.
  Empty groups report zero observations. ROC-AUC is null for single-class groups.
  Inspect `reliability.png` and bin counts alongside Brier score, log loss,
  pinball loss, 80% coverage and width.
- `comparisons.json` reports paired MAE reductions. Positive values favor the
  candidate. Inspect year, firm and quarter breakdowns, equal-weighted means
  and sensitivity after removing the largest 1% of absolute paired differences.
  The 95% percentile intervals use 2,000 paired cluster resamples separately
  for each grouping. They are exploratory with few clusters and do not jointly
  correct for time and firm dependence or multiple comparisons.
- `probabilistic_comparisons.json` reports the same paired, clustered gains in Brier
  score and in mean pinball loss over q10, q50 and q90 for the primary baseline
  comparisons. `report.md` also lists every model's MAE gain over `consensus` and over
  `median_shift`. A gain over consensus that does not survive against the median shift
  is a bias correction, not evidence of signal.
- `importance.json` covers XGBoost models only. It sums mean absolute TreeSHAP contributions within groups for
  each raw tree output, including log odds for beat classifiers. Five joint
  permutations per group measure increased pinball loss or calibrated Brier
  score. Associations alone cannot establish causation.

Prioritize consistent holdout MAE reductions for `full` over `fundamentals`
across periods and many companies. Inspect `market_control` to distinguish added
news from added prices. Compare `full` with `no_early` for the recency question.
A concentrated or fragile gain is insufficient to justify V1. Compare the
reconstructed forecasts with consensus in USD as well. Synthetic evidence
cannot establish predictive value or psychological mechanisms.

A successful run ends with `completed.json` containing artifact checksums.
To reproduce it, use the recorded Git revision, lockfile, unchanged input
hashes and the command in the manifest. Preserve the original run. Compare
keyed predictions and metrics exactly on the same environment and investigate
any differences before treating a rerun as equivalent.

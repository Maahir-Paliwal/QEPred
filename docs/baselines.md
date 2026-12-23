# Naive and off-the-shelf baselines: recommendation

Status: **approved subset implemented** (2026-12-22). The project manager's decisions on
the [§11](#11-open-questions-for-the-project-manager) questions are binding:

1. **Scope.** Ten model outputs: N2 `median_shift`; `mean_shift` (N2 with the training
   *mean*, a diagnostic model output, never a primary comparison); N3 `firm_bias`; O1
   `linear_fundamentals`, `linear_full`, `linear_no_early` and `linear_market_control`
   only; O2 `sentiment_all`, `sentiment_no_early` and `sentiment_decay`. Comparisons
   that need the other five O1 feature sets (S7, S8 and RQ3's `linear_pooled`) are out
   of scope.
2. **Missing values.** §4.6 approved.
3. **Evaluation.** `comparisons()` gains an optional per-event `loss`; its default
   output is unchanged.
4. **Selection.** Validation MAE with the fixed grids below. Grids are never widened
   after seeing results.
5. **EPS scale** unchanged; **seasonal random walk** left out.
6. **Spec.** §10, edited to this subset, is in the [specification](../specs/v0_spec.md)
   §9 and §12.
7. **Review round 2.** The linear beat classifiers get their own penalty grid, chosen
   by calibrated validation log loss (§6.4), because reusing the quantile α left them
   with no slopes.

## 1. Why add baselines

The 2024 validation run (`artifacts/v0-dev-2026-12-22/validation/`, n = 96, preliminary)
shows that no model beats consensus distinguishably. The EPS gains look like a constant
"consensus + training-median surprise" shift. Revenue is null, and `full` vs
`fundamentals` is +$0.014 with an interval spanning 0. Two questions follow, and the
current model list cannot answer them:

1. **Is the XGBoost gain more than a constant or a firm-level bias correction?** The
   current `consensus` reference scores MAE with a zero point forecast. Its q50 already
   equals the training median, but no model uses that median as its *point* forecast.
2. **Is a news result, or its absence, specific to XGBoost?** With about 400 training
   events, a tree model with up to 257 inputs may fail to find a signal that a
   regularized linear model would find, or the reverse.

Training-set facts that drive the design. They come from the dev artifact's `train/`
labels; no test-period data was read.

| Fact (training, 2019-09 to 2023, 403 events, 30 firms) | Implication |
|---|---|
| EPS surprise has mean $0.194, median $0.090 and SD $2.14. Dropping the 4 largest \|y\| leaves SD $1.20. The largest are AMZN 2021 Q4 (+$24.13) and 2022 Q1 (−$15.96) on the pre-split basis, and BA 2020 Q4 (−$13.45). | Squared-loss fits and the training *mean* are driven by a handful of events. MAE is the primary metric, and the median is the MAE-consistent point forecast ([Gneiting 2011](https://arxiv.org/abs/0912.0902)). Prefer median and quantile regression. |
| EPS beat rate is 0.80; revenue beat rate is 0.73. | The base-rate classifier is strong. Beat-probability gains must beat it on Brier and log loss, not only AUC. |
| One revenue surprise is −0.90 (PFE, FY2022 Q3). | Probably a corrupt consensus. Main has since added outcome-free exclusions (`quality.py`, commits `9ccd346` and `b61f41f`) that this branch lacks. **Merge main before implementing**, so baselines and XGBoost share one cohort. |
| Missing in training: gross margin 60%, operating margin 27%, four-quarter surprise summaries 13%. Sentiment and components are almost never missing. | Linear models need an explicit, training-fitted missing-value treatment (§5). |
| 30 firms with 6–16 training events each; 28 firms in validation. | Firm-level shrinkage is sensible. Company-clustered intervals have about 28 clusters. Year clustering is degenerate in a one-year validation split. |

## 2. Literature and practice review

Each source below was checked against its abstract, publisher listing or official
documentation during this review. Where only an abstract or index record could be
reached, the claim is limited to what the abstract says.

### 2.1 Forecast benchmarks in general

- **Simple benchmarks first.** Hyndman & Athanasopoulos list the mean, naïve, seasonal
  naïve and drift methods. They "will serve as benchmarks rather than the method of
  choice", and a new method that cannot beat them is not worth considering
  ([FPP3 §5.2](https://otexts.com/fpp3/simple-methods.html)).
- **Match the loss to the functional.** A scoring function must be consistent for the
  functional requested. Absolute error is consistent for the median, and the
  piecewise-linear (pinball) loss for quantiles
  ([Gneiting 2011, JASA](https://arxiv.org/abs/0912.0902)). Proper scoring rules for
  quantile and interval forecasts are covered in
  [Gneiting & Raftery 2007, JASA](https://apps.dtic.mil/sti/html/tr/ADA459827/index.html).
  So a MAE-scored point forecast should be a median, not a mean.
- **Paired loss differences.** Diebold & Mariano test the mean of the loss differential
  between two forecasts and allow non-quadratic loss and correlated errors
  ([JBES 1995](https://econpapers.repec.org/RePEc:bes:jnlbes:v:13:y:1995:i:3:p:253-63)).
  The existing `comparisons()` function is this idea with a cluster bootstrap.
- **Few clusters.** Cluster-robust inference over-rejects with 5–30 clusters
  ([Cameron, Gelbach & Miller 2008, REStat](https://www.nber.org/papers/t0344)). Our
  company (28) and quarter (4) bootstraps are in that range, so their intervals are
  exploratory, as `docs/experiment.md` already says.
- **Estimated weights versus fixed weights.** Simple combinations often beat estimated
  combinations because of finite-sample error in the weights
  ([Smith & Wallis 2009](https://econpapers.repec.org/RePEc:bla:obuest:v:71:y:2009:i:3:p:331-355)).
  This supports heavily shrunk or fixed-weight baselines at n ≈ 400.

### 2.2 Analyst bias, beats and surprise persistence

- **Predictable meet-or-beat.** Firms manage earnings upward or guide forecasts down to
  avoid negative surprises, and proxies for these incentives predict the probability
  of meeting or beating
  ([Matsumoto 2002, The Accounting Review](https://scilit.com/publications/be5a3a00d842c78c6fad8811c02c4ca9)).
  Forecasts "walk down" to beatable levels before announcements
  ([Richardson, Teoh & Wysocki 2004, CAR](https://ideas.repec.org/a/wly/coacre/v21y2004i4p885-924.html)).
  Meeting or beating is rewarded in returns
  ([Bartov, Givoly & Hayn 2002, JAE](https://ideas.repec.org/a/eee/jaecon/v33y2002i2p173-204.html)).
  Together these motivate the **training median shift** and the **base-rate beat
  probability** as the strongest naive references. Our training beat rate is 0.80.
- **Firm-specific, predictable forecast errors.** So (2013) maps firm characteristics to
  earnings forecasts, finds analyst forecast errors predictable, and finds that
  investors overweight analyst forecasts
  ([JFE](https://econpapers.repec.org/RePEc:eee:jfinec:v:108:y:2013:i:3:p:615-640)).
  Van Binsbergen, Han & Lopez-Lira build a machine-learning benchmark and find analyst
  expectations conditionally biased upward. They also report that common *linear*
  earnings models do poorly out of sample
  ([RFS 2023](https://www.nber.org/papers/w27843)). This motivates a **company-specific
  bias correction** and warns that linear models are not a strawman, but also no sure win.
- **Surprise persistence and drift.** Stock prices do not fully reflect what current
  earnings imply for future earnings. Seasonally differenced quarterly earnings are
  positively autocorrelated at short lags
  ([Bernard & Thomas 1990, JAE 13(4)](https://econpapers.repec.org/RePEc:eee:jaecon:v:13:y:1990:i:4:p:305-340)).
  Drift is larger for analyst-based surprises than for time-series surprises
  ([Livnat & Mendenhall 2006, JAR](https://econpapers.repec.org/RePEc:bla:joares:v:44:y:2006:i:1:p:177-205)).
  Analysts only partly explain the price underreaction
  ([Abarbanell & Bernard 1992, JF](https://econbiz.de/Record/tests-of-analysts-overreaction-underreaction-to-earnings-information-as-an-explanation-for-anomalous-stock-price-behavior-abarbanell-jeffrey/10005691401)).
  This motivates **last-quarter surprise** and **recency-weighted past surprises**.
- **Time-series models versus analysts.** A random walk beats analysts' annual forecasts
  only at long horizons, for small or young firms, or for large forecast changes
  ([Bradshaw, Drake, Myers & Myers 2012, RAST](https://ideas.repec.org/a/spr/reaccs/v17y2012i4d10.1007_s11142-012-9185-8.html)).
  Combining a mixed-frequency (MIDAS) model with analysts beats analysts alone at short
  horizons ([Ball & Ghysels 2018, Management Science](https://econpapers.repec.org/RePEc:inm:ormnsc:v:64:y:2018:i:10:p:4936-4952)).
  Our firms are large and heavily covered, and the horizon is one quarter. A seasonal
  random walk that ignores consensus is therefore expected to be weak. It is not
  recommended (§7).
- **Machine learning on detailed financials.** Gradient-boosted models on more than
  13,000 XBRL items beat logistic regressions on small accounting sets and analysts in
  predicting the direction of earnings changes, attributed to nonlinear interactions
  ([Chen, Cho, Dou & Lev 2022, JAR](https://econpapers.repec.org/RePEc:bla:joares:v:60:y:2022:i:2:p:467-515)).
  That sample is orders of magnitude larger than ours. At n ≈ 400, a regularized linear
  model is the appropriate check on whether XGBoost's flexibility is buying anything.

### 2.3 News, text and earnings

- **News tone forecasts earnings.** The fraction of negative words in firm-specific news
  forecasts low earnings, beyond analysts' forecasts and historical accounting data.
  Prices briefly underreact
  ([Tetlock, Saar-Tsechansky & Macskassy 2008, JF](https://econpapers.repec.org/RePEc:bla:jfinan:v:63:y:2008:i:3:p:1437-1467)).
  Views in Seeking Alpha articles and comments predict earnings surprises relative to
  analyst forecasts
  ([Chen, De, Hu & Hwang 2014, RFS](https://ideas.repec.org/a/oup/rfinst/v27y2014i5p1367-1403..html)).
  This is the basis for a **simple sentiment-on-surprise regression**.
- **The aggregation horizon matters.** Heston & Sinha find that daily news predicts
  returns briefly, while weekly aggregated news predicts for a quarter, and much of the
  delayed response occurs around the next earnings announcement
  ([FAJ 2017](https://www.federalreserve.gov/econres/feds/news-versus-sentiment-predicting-stock-returns-from-news-stories.htm)).
  Firms with good news tend to have higher subsequent earnings surprises ("news
  momentum")
  ([Wang, Zhang & Zhu, AEA 2017 working paper](https://aeaweb.org/conference/2017/preliminary/paper/G46EGhsb)).
- **Older and gradual information.** Investors underreact more to information that
  arrives continuously in small amounts
  ([Da, Gurun & Warachka 2014, RFS](https://ideas.repec.org/a/oup/rfinst/v27y2014i7p2171-2218..html)).
  Returns respond less to stale, repeated news
  ([Tetlock 2011, RFS](https://ideas.repec.org/a/oup/rfinst/v24y2011i5p1481-1512.html)).
  Both are relevant to the early-versus-late question, but neither is about analyst
  consensus.
- **Gap, stated honestly.** I found no standard, peer-reviewed specification of an
  exponentially *time-decayed* firm-news-sentiment aggregate for predicting analyst
  earnings surprises. The recency-weighted sentiment baseline in §6.5 is therefore a
  transparent design choice motivated by the papers above. It is not a replication of
  a published method.

### 2.4 Tools

- Linear quantile regression ([Koenker & Bassett 1978, Econometrica](https://www.econometricsociety.org/publications/econometrica/1978/01/01/regression-quantiles)),
  implemented as scikit-learn
  [`QuantileRegressor`](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.QuantileRegressor.html).
  It minimizes \(\frac1n\sum_i PB_q(y_i-x_i^\top w)+\alpha\lVert w\rVert_1\)
  ([user guide](https://scikit-learn.org/stable/modules/linear_model.html#quantile-regression)).
  The guide notes it is "much more robust to outliers than squared error". In the locked
  version (1.10.0), `_quantile.py` does not penalize the intercept.
- L1 shrinkage and selection, as in the lasso and elastic net
  ([Zou & Hastie 2005, JRSS-B](https://econpapers.repec.org/RePEc:bla:jorssb:v:67:y:2005:i:2:p:301-320)).
- Platt scaling ([Platt 1999](https://www.csie.ntu.edu.tw/~cjlin/papers/plattprob.pdf),
  as described by Lin, Lin & Weng). Calibration of supervised learners is compared in
  [Niculescu-Mizil & Caruana 2005](https://mlanthology.org/icml/2005/niculescumizil2005icml-predicting).
  scikit-learn's guidance prefers sigmoid calibration when calibration data are limited
  ([calibration guide](https://scikit-learn.org/stable/modules/calibration.html)). This
  matches the existing Platt choice.
- In scikit-learn 1.10, `LogisticRegression` minimizes
  \(\frac1n\sum\text{logloss}+\frac{\alpha\,\ell_1}{n}\lVert w\rVert_1+\frac{\alpha(1-\ell_1)}{2n}\lVert w\rVert_2^2\).
  `C` and `liblinear` are deprecated (read from the installed docstring). Note that the
  penalty is divided by \(n\).

## 3. Recommendation

Three naive methods (one already exists) and two off-the-shelf families. Everything
uses existing point-in-time features and scikit-learn, which is already a dependency.

| ID | Name in outputs | Kind | What it is | What it tests |
|---|---|---|---|---|
| N1 | `consensus` (exists, unchanged) | Naive | Zero surprise. Training empirical quantiles; training beat rate | Does anything beat consensus? |
| N2 | `median_shift` | Naive | Point = consensus + training-median surprise. Same quantiles and beat rate as N1 | Is a model's gain just the average analyst bias, as the validation run suggests? |
| N3 | `firm_bias` | Naive | Point = training median plus a shrunk, recency-weighted firm surprise history (nests "last quarter's surprise" and "4-quarter mean"). Residual quantiles; beta-binomial firm beat rate | Is a gain just persistent firm-specific bias or surprise persistence? |
| O1 | `linear_<model>` for each of the 9 existing feature sets | Off-the-shelf | L1-penalized linear quantile regression (q10/q50/q90) plus L1 logistic beat classifier with Platt calibration. Same PCA, feature sets and validation selection as XGBoost | RQ1–RQ4 with a simple, regularized learner: `linear_full` vs `linear_fundamentals`, vs `linear_no_early`, vs `linear_market_control`, vs `linear_sentiment_volume`; and XGBoost vs linear on identical inputs |
| O2 | `sentiment_all`, `sentiment_no_early`, `sentiment_decay` | Off-the-shelf, interpretable | Three-parameter median and quantile regression on firm surprise history plus a count-weighted (or recency-weighted) mean FinBERT sentiment; logistic beat classifier | Does simple tone add beyond firm bias? Does early-window tone add beyond middle and late? Which recency weighting does validation prefer? |

New models: 2 + 9 + 3 = 14. Primary comparisons are pre-registered in §8.

## 4. Rules shared by every method

1. **Inputs.** Only fields already in `Observation`: the `consensus`, `fundamentals`,
   `surprises` and `market` groups; `news[...]` values and pools; and `y` labels for
   training and validation rows. No new data, providers or text models.
2. **Fitting.** Every learned quantity is fitted on **training rows only**. That covers
   medians, quantiles, imputation values, clipping bounds, scaling, PCA, regression
   coefficients, residual quantiles and the beta-binomial strength.
3. **Selection.** Each hyperparameter grid below is fixed in advance. Choose by
   **validation MAE of the point forecast**, as `models.select` chooses depth and PCA
   size. Break ties by the simpler candidate (larger penalty, smaller κ, fewer PCA
   components). If the chosen value sits at a grid edge, report it. Do not widen the
   grid after seeing validation results.
4. **Calibration.** *Learned* classifiers (O1, O2) use the existing
   `models.calibrate` (Platt on validation, isotonic only with ≥ 1,000 observations), so
   they are treated like XGBoost. *Naive* methods (N1–N3) use no validation calibration;
   their probabilities come from training only, like the current `consensus` base rate.
   State this asymmetry in the report: validation calibration flatters the learned
   models on validation Brier and log loss.
5. **Quantiles and crossings.** Point = q50 for every learned method. As in
   `Model.forecast`, clamp crossed bounds to the median and count crossings
   (`quantile_crossings.json`).
6. **Missing values (linear models only).** Stored features stay missing; nothing is
   written back. Inside each linear model, fitted on training rows:
   (a) add a 0/1 missingness indicator for each column with any training missing values;
   (b) impute missing values with the training median;
   (c) clip each continuous column to its training 1st and 99th percentiles;
   (d) standardize with training mean and SD, and drop zero-variance columns (record them).
   A column missing in validation or holdout but never in training is imputed without an
   indicator, and the count is recorded. This interprets spec §4 ("preserve missing
   values … optional missing indicators") for models with no native missing handling.
   It needs PM sign-off (§11, Q3).
7. **Holdout.** All baselines are fitted and pickled in `runner.freeze` *before* any
   holdout feature is built, exactly like XGBoost. Do not run `--final` until the
   baseline set is approved and frozen. `prior_test_exposure` must stay accurate.
8. **Outputs.** Every method returns a `models.Forecast`
   (`point, low, median, high, probability, crossings`). The existing
   `model_predictions.jsonl`, `metrics.json`, `report.md` and `comparisons.json` then
   include it without format changes.

## 5. Point-in-time and leakage summary

| Risk | Control |
|---|---|
| Firm history including the predicted quarter | N3 and O2 use only `previous_{t}_surprise`, `mean_{t}_surprise_last_4q` and `{t}_beat_rate_last_4q`. `financials.history` builds these from prior releases whose availability passed `Evidence.add` before the cutoff. |
| Training statistics using validation or test labels | Medians, quantiles and the beta-binomial prior come from training `y` only. `dataset.build` already purges labels first available after the split boundary. |
| Preprocessing fitted on all data | Imputer, clip bounds, scaler and PCA (`matrix.fit_pca`) are fitted on training rows. Add a test that changing validation features leaves fitted parameters unchanged. |
| Hyperparameters tuned on test | Grids are tuned on validation only. The holdout path in `runner.run` stays unchanged. |
| Validation optimism | Grid sizes: N3 13 distinct candidates, O1 15 (semantic) or 5, O2-decay 4, against XGBoost's 6. Validation scores of all selected models are optimistic. Only the untouched test is evidence. |
| Sentiment from future articles | O2 uses window aggregates already computed from articles available by the cutoff (`news.articles_as_of`). The `no_early` variant uses the reclustered `news["no_early"]` values, as the XGBoost ablation does. |

No method changes feature construction. The `leakage-tester` skill should still be run
on the implementation diff, because `runner.freeze` and `evaluate` change.

## 6. Method specifications

Notation: \(t\in\{\text{eps},\text{revenue}\}\); \(y\) is the surprise from spec §3;
\(\mathcal T\) is training rows; \(Q_\tau(\cdot)\) is the empirical quantile
(`numpy.quantile`, default linear method, as in `models.baseline`); \(p_0\) is the
training beat rate \(\text{mean}_{\mathcal T}(y>0)\). Ties count as non-beats.

### 6.1 N1 `consensus` (keep as is)

Point 0; quantiles \(Q_{.1},Q_{.5},Q_{.9}\) of training \(y\); probability \(p_0\).
No change. Already in `models.baseline` and `runner.evaluate`.

### 6.2 N2 `median_shift`

- **Definition.** \(\hat y = m_0 = Q_{.5}(y_{\mathcal T})\) for every event. The
  quantiles and probability are N1's. N2 differs from N1 only in its point forecast,
  so its pinball, coverage and Brier equal N1's by construction. Only MAE, RMSE and
  actual-unit MAE change.
- **Why the median, not the mean.** MAE is the primary metric and is consistent for the
  median. The training mean ($0.194 for EPS) is about twice the median ($0.090) and is
  driven by the few events in §1. Report the mean-shift MAE only as a one-line
  sensitivity in `selection.json`, not as a model.
- **Hyperparameters.** None.
- **Tests.** The constant analyst bias, i.e. the meet-or-beat literature (§2.2). Every
  learned model should now be compared with N2, not only N1.
- **Integration.** In `src/qepred/baselines.py`, add `ConstantShift(quantiles, beat_rate)`
  with `forecast(count) -> Forecast`, built by `median_shift(y)`. Do not change
  `models.Baseline`.

### 6.3 N3 `firm_bias`

- **Firm signal.** For target \(t\), let \(p_i\) = `previous_{t}_surprise` and
  \(a_i\) = `mean_{t}_surprise_last_4q`. If \(a_i\) is missing (13% of training), set
  \(a_i=p_i\) and flag `firm_bias: 1q fallback`. Then
  \[
  s_i(w)=w\,p_i+(1-w)\,a_i,\qquad w\in\{0,\tfrac12,1\}.
  \]
  \(w=0\) weights the last four quarters equally. \(w=1\) is last quarter's surprise
  (pure persistence). \(w=\tfrac12\) gives lag weights (0.625, 0.125, 0.125, 0.125), a
  recency-weighted average over the four available lags.
- **Point.** Shrink toward the pooled training median:
  \[
  \hat y_i = m_0 + \kappa\,\bigl(s_i(w)-m_0\bigr),\qquad \kappa\in\{0,0.25,0.5,0.75,1\}.
  \]
  \(\kappa=0\) reproduces N2. \(\kappa=1, w=1\) is the raw last-quarter surprise, and
  \(\kappa=1, w=0\) the raw firm 4-quarter mean. That gives 13 distinct candidates.
  Choose \((w,\kappa)\) by validation MAE.
- **Quantiles.** Training residuals \(r=y-\hat y\) at the chosen \((w,\kappa)\).
  \(\text{low}=\hat y+Q_{.1}(r_{\mathcal T})\), \(\text{median}=\text{point}=\hat y\),
  \(\text{high}=\hat y+Q_{.9}(r_{\mathcal T})\). Clamp if needed.
- **Beat probability (beta-binomial, training only).** Let \(k_i\) be the beats among the
  firm's last \(h_i\) surprises. Use \(k_i = 4\cdot\)`{t}_beat_rate_last_4q` with
  \(h_i=4\), or \(k_i=1(p_i>0)\) with \(h_i=1\) on fallback. Then
  \[
  \hat p_i = \frac{k_i + \mu\,p_0}{h_i+\mu},\quad
  \mu = \arg\min_{\mu\in\{0.5,1,2,4,8,16,64\}} \text{LogLoss}_{\mathcal T}.
  \]
  This is a pre-set grid fitted on *training*, so it uses no validation labels. Large
  \(\mu\) tends to the base rate, small \(\mu\) to the firm's own rate. Clip to
  \([10^{-3},1-10^{-3}]\) before log loss.
- **Tests.** The analyst-bias, walk-down and surprise-persistence hypotheses (§2.2).
  If XGBoost `fundamentals` or `full` does not beat N3, the tree model adds nothing
  beyond a firm-level bias correction that uses one or two of its own inputs.
- **Integration.** Add `FirmBias` dataclass (`target, w, kappa, center, residual_quantiles,
  prior, strength, trials`) with `forecast(rows) -> Forecast`, and
  `fit_firm_bias(train, valid, target, config) -> FirmBias`, in `baselines.py`.
- **On validation, firm bias is mostly last-quarter persistence (archive
  `v0-2026-12-22d`).** `mean_{t}_surprise_last_4q` needs all four prior surprises,
  and `financials.history` stops at the first prior quarter that fails. It is missing
  for 72 of 340 training events (21%) but **40 of 78 validation events (51%)**, which
  then use the previous surprise alone. Validation has 25 firms, 16 of them affected.
  The archive's quality rules cause every validation case:
  - 28 events: rule A (consensus self-consistency) withheld a prior quarter's
    consensus. Rule A excluded eight FY2023 Q2 snapshots, and FY2023 Q2 is the failing
    quarter for 18 events. Each withheld quarter removes the four-quarter mean from up
    to three later events. Affected: CSCO, DIS, HD, KO, LLY, MCD, MRK, NKE, NVDA, PEP,
    VZ.
  - 9 events: the prior release was excluded for its timing. GOOGL, HON and PFE (6)
    were flagged `earlier_item_202_filing`; MSFT (3) had an unverified release time.
  - 3 events: C-switch removed PG's prior EPS labels.

  C-switch also removes WMT's four 2024 labels and two of SBUX's, so neither firm is in
  the validation cohort at all. That shrinks the cohort but adds no fallbacks. The
  feature construction is unchanged, because changing it would change every existing
  model's inputs. Read the `firm_bias` validation results as a test of last-quarter
  persistence for about half the events.

### 6.4 O1 `linear_<model>`: penalized linear quantile regression plus logistic

- **Inputs.** Identical to XGBoost for the same model name. Call
  `matrix.fit_pca(train, name, seed)`, `matrix.transform(rows, name, pca)` and
  `Matrix.select(dimension)` with \(d\in\{32,16,64\}\) for semantic models. Run for all
  nine `matrix.MODELS`, which is the same code path. The required ones are
  `fundamentals`, `full`, `market_control`, `sentiment_volume`, `no_early`, `early` and
  `late`. `news` and `pooled` come free.
- **Preprocessing.** The training-fitted indicator, impute, clip and standardize steps
  from §4.6. Implement them as a small `Preprocessor` dataclass with `fit` and `apply`
  in numpy. scikit-learn has no clipping transformer, and a few explicit lines are
  easier to audit.
- **Quantiles.** For \(\tau\in\{0.1,0.5,0.9\}\), use
  `QuantileRegressor(quantile=τ, alpha=α, fit_intercept=True, solver="highs")`, i.e.
  \[
  \min_{b,w}\ \tfrac1n\textstyle\sum_{i\in\mathcal T} PB_\tau\!\bigl(y_i-b-\tilde x_i^\top w\bigr)+\alpha\lVert w\rVert_1 ,
  \]
  where \(\tilde x\) is the preprocessed input. Because \(\tilde x\) is standardized
  and the pinball subgradient is bounded by \(\max(\tau,1-\tau)\), \(\alpha\) is
  unit-free. The same grid serves EPS (USD) and revenue (fractions).
- **Grid.** \(\alpha\in\{0.003,0.01,0.03,0.1,0.3\}\) × \(d\) (semantic models) gives 15
  candidates, or 5 for non-semantic ones. Choose \((d,\alpha)\) by validation MAE of the
  q50 fit. Fit q10 and q90 at the chosen \((d,\alpha)\), as XGBoost reuses depth. Near
  the top of the grid all slopes are zero and q50 becomes the training median, so O1
  nests N2. Record the number of nonzero coefficients in each trial.
- **Beat classifier (revised in review round 2).** Use
  `LogisticRegression(l1_ratio=1.0, alpha=β·n_train, solver="saga", tol=1e-6,
  max_iter=100_000, random_state=seed)` on the same \(\tilde x\) at the chosen
  \(d\). Because scikit-learn 1.10 divides the penalty by \(n\), `alpha=β·n` gives
  the per-observation objective mean log loss \(+\,\beta\lVert w\rVert_1\).
  The classifier has its own grid, \(\beta\in\{0.0003,0.001,0.003,0.01,0.03\}\)
  (`beat_alphas`), chosen per model and target by validation log loss of the
  Platt-calibrated probability, with ties going to the larger β. That is the same
  validation data XGBoost already uses for calibration. Record the nonzero
  coefficients and SAGA iterations of every candidate. Do not widen the grid if every
  candidate has zero slopes; report it.
  - *Why not reuse the quantile α, as first proposed.* The logistic loss gradient is
    small next to α ≥ 0.003 per observation. On the 2024 validation run, the selected
    α = 0.1 zeroed every logistic slope, leaving a constant classifier.
  - *Why SAGA.* The default Newton coordinate-descent solvers gave last-digit
    differences between identical fits on the development machine. Seeded SAGA is
    sequential and gave identical results. At tol 1e-6 it matches the Newton optimum
    to about six digits on the fixture. With all slopes zero, SAGA stops after one
    epoch with an unconverged intercept; the margin is then constant, so the
    calibrated probability is unaffected.
- **Why L1 quantile regression rather than OLS, ridge or elastic net.** It produces
  q10/q50/q90 directly and is consistent with MAE and pinball. It is robust to the
  heavy-tailed EPS target. L1 handles up to 257 inputs at n = 403 and can shrink to the
  constant. Elastic net would add a second hyperparameter for little gain at this n.
  OLS and ridge are discussed in §7.
- **Tests.** Same contrasts as the XGBoost ablations, with a learner that cannot exploit
  interactions:
  - RQ1: `linear_fundamentals` vs `median_shift`;
  - RQ2: `linear_full` vs `linear_fundamentals`, and vs `linear_market_control`;
  - RQ3: `linear_full` vs `linear_sentiment_volume`, and vs `linear_pooled`;
  - RQ4: `linear_full` vs `linear_no_early`, `linear_early` and `linear_late`;
  - learner effect: `full` vs `linear_full`.
- **Interpretability.** Write standardized coefficients by feature and their \(|w|\)-sums
  by group (consensus, fundamentals, surprises, market, early, middle, late, sentiment,
  volume) to `selection.json`. TreeSHAP does not apply.
- **Integration.** Add a `LinearModel` dataclass (`name, target, pca, dimension, alpha,
  features, groups, preprocessor, quantiles: dict[str, QuantileRegressor], classifier,
  calibration, trials`). It gets `inputs(rows)`, with the same feature-order check as
  `Model.inputs`, and `forecast(x) -> Forecast`. `fit_linear(name, train, valid, config)
  -> dict[Target, LinearModel]` mirrors `models.fit` and `models.select`. Do not modify
  the XGBoost path in `models.py`.

### 6.5 O2 `sentiment_*`: firm bias plus simple, recency-weighted tone

- **Sentiment aggregate.** Per window \(w\in\{\text{early},\text{middle},\text{late}\}\),
  let \(n_w\) = `{w}_article_count` (canonical, deduplicated stories) and
  \(\bar s_w\) = `{w}_mean_sentiment` (FinBERT \(P(\text{pos})-P(\text{neg})\in[-1,1]\)).
  For weights \(\varphi\),
  \[
  S_\varphi=\frac{\sum_w \varphi_w\, n_w\, \bar s_w}{\sum_w \varphi_w\, n_w}.
  \]
  Windows with \(n_w=0\) drop out. If the denominator is 0, \(S\) is missing: impute the
  training median, add an indicator, and flag it. \(S_\varphi\) equals the
  article-level mean tone weighted by a step-function kernel over event-relative thirds.
  It needs no new feature code.
- **Variants.**
  - `sentiment_all`: \(\varphi=(1,1,1)\) on `news["all"]`, the quarter mean tone. Fixed,
    no search.
  - `sentiment_no_early`: \(\varphi=(0,1,1)\) on the reclustered `news["no_early"]`.
    Fixed, no search. Mirrors the existing `no_early` ablation.
  - `sentiment_decay`: \(\varphi=(\lambda^2,\lambda,1)\) on `news["all"]`, with
    \(\lambda\in\{0,0.5,1,2\}\) chosen by validation MAE. \(\lambda=0\) is late-only;
    \(\lambda=0.5\) halves the weight each third back (about a one-month half-life);
    \(\lambda=1\) is equal weighting; \(\lambda=2\) overweights early news. Report the
    validation MAE for every \(\lambda\) as a recency profile. Selection makes it
    validation-optimistic.
- **Model.** Regressors \(z_i=[a_i,\ S_{\varphi,i}]\) (plus the indicator if needed),
  where \(a_i\) is N3's firm 4-quarter mean with the previous-surprise fallback. Clip
  both to training 1st and 99th percentiles to limit leverage from pre-split AMZN-type
  events, then standardize on training. For \(\tau\in\{.1,.5,.9\}\), use
  `QuantileRegressor(quantile=τ, alpha=0.0)`: three unpenalized parameters per quantile
  at n = 403. Point = q50. Beat: `LogisticRegression()` on \(z\) (default `alpha=1`,
  i.e. a \(\tfrac{1}{2n}\lVert w\rVert^2\) penalty, negligible here). Calibrate with
  `models.calibrate` on validation.
- **Tests.** Whether one interpretable tone number adds to firm bias
  (`sentiment_all` vs `firm_bias`). Whether early tone adds beyond later tone in the
  simplest possible model (`sentiment_all` vs `sentiment_no_early`, the analogue of the
  spec's key RQ4 comparison). Which recency weighting validation prefers
  (`sentiment_decay`'s \(\lambda\) profile). It also checks whether semantic embeddings
  beat a three-parameter tone model (`full` vs `sentiment_all`, RQ3). Write the
  coefficients on \(a\) and \(S\) to `selection.json`.
- **Integration.** Add `recency_sentiment(values: Features, weights: dict[str, float])
  -> float | None`, a `SentimentModel` dataclass, and `fit_sentiment(variant, train,
  valid, config) -> dict[Target, SentimentModel]` in `baselines.py`.
- **Optional later extension (not recommended now).** A true exponential decay over
  article timestamps, \(\sum_j e^{-(T-t_j)/h}s_j/\sum_j e^{-(T-t_j)/h}\), would need a new
  field from `news.news_features`. That is a time-sensitive feature change requiring
  `leakage-tester`, and it changes the feature schema. The window version already
  answers the coarse recency question the spec asks.

## 7. Considered and not recommended

| Method | Reason |
|---|---|
| Training **mean** shift | Not consistent for MAE; driven by about four training events (§1). Logged as a sensitivity only. |
| **Last-quarter surprise** and **firm historical mean** as separate models | Nested in N3's grid as \((w,\kappa)=(1,1)\) and \((0,1)\). The validation MAE of each is in `trials`. |
| **Seasonal random walk** on EPS, \(\hat A=\)`eps_q_minus_4`, \(\hat y=\hat A-C\) | Ignores consensus. Analysts beat random-walk models at short horizons for large, covered firms (Bradshaw et al. 2012), so it answers no V0 question. It can be added as a zero-parameter diagnostic if the PM wants it, but it is not part of the set. |
| **OLS / ridge** on the same features | Squared loss estimates the conditional mean. With EPS SD $2.14 (training) from a few events, coefficients would be driven by outliers. It gives no quantiles without a Gaussian or homoskedastic assumption, which the spec rejects (§9). |
| **Huber + L2** (`HuberRegressor`) | Robust and reasonable, but it duplicates O1's point forecast and still needs residual quantiles and a separate classifier. Low priority; possible sensitivity check. |
| **Random forest, LightGBM, `HistGradientBoostingRegressor(loss="quantile")`** | XGBoost is already the tree model. Another tree ensemble tests no new hypothesis at n ≈ 400. LightGBM would add a dependency. |
| Rolling-origin cross-validation inside training for α | Arguably better at this n, but the spec requires selection on validation. Kept identical to XGBoost for comparability (§11, Q5). |

## 8. Comparisons, metrics and decision rules

**Metrics.** Unchanged and automatic, through `evaluate.score` and `evaluate.metrics`:
MAE, median absolute error, RMSE, actual-unit MAE vs consensus, Brier, log loss, ROC-AUC,
reliability bins, pinball at 0.1/0.5/0.9, 80% coverage and width. They are reported
overall and for megacap, year, sector and volatility groups.

**Paired comparisons.** Append to `evaluate.COMPARISONS` as `(base, candidate)`, so that
a positive gain favors the candidate. `comparisons()` then reports the mean and trimmed
gain plus year, company and quarter cluster bootstraps (2,000 draws, seed from the design).

| # | Base → candidate | Question | Priority |
|---|---|---|---|
| P1 | `median_shift` → `full` | Does the primary XGBoost model beat a constant shift? | **Primary** |
| P2 | `linear_fundamentals` → `linear_full` | RQ2 with a simple learner | **Primary** |
| P3 | `linear_no_early` → `linear_full` | RQ4 with a simple learner | **Primary** |
| P4 | `sentiment_no_early` → `sentiment_all` | RQ4 in a three-parameter tone model | **Primary** |
| S1 | `consensus` → `median_shift` | Value of the constant bias | Secondary |
| S2 | `median_shift` → `firm_bias` | Value of firm-specific bias and persistence | Secondary |
| S3 | `median_shift` → `fundamentals` | RQ1 against the right naive reference | Secondary |
| S4 | `firm_bias` → `fundamentals`, `firm_bias` → `full` | XGBoost beyond firm bias | Secondary |
| S5 | `median_shift` → `linear_fundamentals` | RQ1, linear | Secondary |
| S6 | `linear_market_control` → `linear_full` | News beyond prices, linear | Secondary |
| S7 | `linear_sentiment_volume` → `linear_full` | RQ3, linear | Secondary |
| S8 | `linear_early` → `linear_full`, `linear_late` → `linear_full` | Window ablations, linear | Secondary |
| S9 | `linear_full` → `full` | Does nonlinearity help on identical inputs? | Secondary |
| S10 | `firm_bias` → `sentiment_all` | Tone beyond firm bias | Secondary |
| S11 | `sentiment_all` → `full` | Embeddings beyond simple tone (RQ3) | Secondary |

**Probabilistic comparisons (recommended small extension).** `comparisons()` pairs
absolute errors only. Add an optional per-event `loss` argument and report paired
**Brier** (beat) and **mean pinball over q10/q50/q90** differences, with the same
clustered bootstrap, for P1–P4 and S2. This changes `evaluate.py`, so it needs PM
approval (§11, Q4). Without it, report the unpaired Brier, log loss, coverage and width
from `metrics.json`.

**Decision rules (fixed before running).**

- **Validation is selection data.** No conclusion about predictive value is drawn from
  validation alone. Validation results decide only which baselines to keep and whether
  the test run is worth spending.
- **P1:** if the company-clustered 95% interval for `full` over `median_shift` includes 0,
  or fewer than half of the companies improve, report "no evidence on validation that
  `full` adds beyond a constant bias correction." Apply the same rule to S3 and S4.
- **P2 and P3:** use the spec's standard: consistent gains across firms and quarters,
  not driven by the largest 1% of paired differences (`trimmed_gain`), with an interval
  excluding 0. If the linear and XGBoost conclusions disagree, report both. Prefer the
  simpler model when performance is indistinguishable (spec §1 priorities; skill
  `financial-experiment-designer`).
- **P4:** a positive `sentiment_all` over `sentiment_no_early` gain is compatible with
  early-news value, without implying a psychological cause (spec §1).
- **Multiplicity.** 17 new plus 8 existing comparisons per target, with 28 company clusters and 4
  quarter clusters. Treat secondary results as exploratory. No multiplicity correction
  is applied; say so in the report.
- **Revenue.** Apply the same rules. N2 or N3 beating XGBoost on revenue is itself a
  finding worth reporting.

**Report changes.** `summary()` already loops over all results and `COMPARISONS`.
Reduce clutter in `plot_reliability`: keep the primary set (`consensus`, `median_shift`,
`firm_bias`, `fundamentals`, `full`, `no_early`, `linear_fundamentals`, `linear_full`,
`sentiment_all`) highlighted and draw the rest at low alpha. Alternatively write a
second `reliability_baselines.png`.

## 9. Implementation plan

Do this on branch `baselines`, after merging current `main` (§1), with one commit per section.

| Step | Files and functions | Content |
|---|---|---|
| 1 | `src/qepred/dataset.py` `Design` | Optional fields with defaults, so existing design files stay valid: `alphas=[0.003,0.01,0.03,0.1,0.3]`, `shrinkage=[0,0.25,0.5,0.75,1]`, `persistence_weights=[0,0.5,1]`, `recency_lambdas=[0,0.5,1,2]`. Validate as nonnegative, nonempty and sorted. They are recorded in `manifest.json` through `config`. |
| 2 | `src/qepred/baselines.py` (new) | `ConstantShift`/`median_shift`; `FirmBias`/`fit_firm_bias`; `Preprocessor`; `LinearModel`/`fit_linear`; `recency_sentiment`, `SentimentModel`/`fit_sentiment`. Reuse `models.Forecast`, `models.calibrate`, `models.outcomes`, `matrix.fit_pca/transform`. Types: `Array`, `Target`, `Observation`. |
| 3 | `src/qepred/runner.py` `Experiment`, `freeze`, `evaluate` | Add `baselines: dict[str, dict[Target, ConstantShift \| FirmBias \| LinearModel \| SentimentModel]]`, fitted in `freeze` before pickling. `selection.json` gains `baselines` with chosen hyperparameters, `trials` and coefficients. In `evaluate`, add their forecasts to `results`; skip `importance()` for non-XGBoost models. |
| 4 | `src/qepred/evaluate.py` | Extend `COMPARISONS` (§8). Restrict `plot_reliability` highlighting. Optionally add the `loss` argument to `comparisons()`. |
| 5 | `tests/test_baselines.py` (new), using `tests.fixtures.synthetic.generate` and `tests.test_dataset.design` as `tests/test_models.py` does | See below. |
| 6 | `docs/experiment.md` models table; spec §9 and §12 once approved | Document the new models and comparisons. |

**Tests to write (offline, synthetic):**

- N2's point equals the training median. N2's quantiles and probability equal N1's.
- N3 with κ = 0 equals N2. With (w, κ) = (1, 1), point = `previous_{t}_surprise`. The
  fallback is used and flagged when the 4-quarter mean is missing. The beta-binomial
  \(\mu\) is chosen with training data only: permuting validation labels leaves \(\mu\)
  unchanged.
- `Preprocessor`: medians, bounds and scale come from training only (changing validation
  features does not change them). Indicators appear exactly for training-missing columns.
  Stored `Observation` features are not mutated.
- O1: with a very large α, every q50 coefficient is 0 and predictions equal the training
  median, which confirms the intercept is unpenalized. The same holds for q10 and q90
  with training quantiles. With a very large α, the logistic margin is constant and the
  pre-calibration probability equals the training base rate. Feature order is checked
  as in `Model.inputs`. Bounds are ordered after clamping. Probabilities lie in [0, 1].
  Pickles round-trip.
- O1 selection: the trial grid has the expected size, and the chosen candidate minimizes
  validation MAE with the documented tie-break.
- `recency_sentiment`: a hand-computed example; zero-count windows drop out; all-empty
  windows return `None`; λ = 0 equals the late mean; `no_early` reads the reclustered
  subset.
- Runner: `models.pkl` and `selection.json` contain the baselines. `metrics.json` and
  `comparisons.json` contain the new names. The holdout path still builds holdout
  features only after `freeze` (extend `tests/test_runner.py`).

Checks after implementation: `uv lock --check`, `uv run --locked ruff check .`,
`uv run --locked ruff format --check .`, `uv run --locked mypy src/qepred`,
`uv run --locked pytest`. No new dependency is needed. scikit-learn 1.10.0 and SciPy
1.18.1 (HiGHS) are already locked.

## 10. Draft spec addition

Proposed new subsection at the end of §9, for PM approval:

> ### Reference baselines
>
> To show whether a model's gains exceed simple corrections and whether conclusions
> depend on the learner, also fit these baselines on the same cohort, splits and
> point-in-time features. They add no data. Every learned quantity is fitted on training
> data. Hyperparameters are chosen on validation by point-forecast MAE from grids fixed
> in the design file. Learned classifiers are calibrated on validation as in this
> section; naive probabilities use training data only.
>
> | Model | Definition |
> |---|---|
> | Median shift | Consensus plus the training-median surprise; training quantiles and beat rate. |
> | Firm bias | Training median plus a shrunk, recency-weighted average of the firm's previous and last-four-quarter surprises; training residual quantiles; beta-binomial firm beat rate. |
> | Linear | For each Model 1–3 and ablation feature set: L1-penalized linear quantile regression for \(Q_{0.10},Q_{0.50},Q_{0.90}\) and an L1 logistic beat classifier, with the same training-fitted PCA. Missing inputs are imputed with training medians plus missingness indicators inside the model; stored features stay missing. |
> | Sentiment | Linear quantile and logistic regressions on firm surprise history and a count-weighted mean article sentiment over all windows, over middle and late windows, or with recency weights chosen on validation. |
>
> Compare Model 3 against the median shift, and compare linear full against linear
> fundamentals and linear no-early-news, using the paired clustered comparisons in §12.
> Baselines are frozen with the other models before any holdout evaluation.

Proposed addition to §12, after the "Also compare corrected absolute forecasts" sentence:

> Report every model's paired MAE gain over the median-shift baseline as well as over
> consensus. A gain over consensus that does not survive against the median shift is a
> bias correction, not evidence of signal.

## 11. Open questions for the project manager

1. **Scope approval.** Approve the §10 wording and the 14 new models, or a subset. The
   minimal set is N2, N3, O1 on `fundamentals`/`full`/`no_early`/`market_control`, and
   O2 `sentiment_all`/`sentiment_no_early`.
2. **Merge main first.** This branch predates the consensus and EPS-label exclusions on
   main. Baselines must be evaluated on the same cohort as the XGBoost rerun. Approve
   merging `main` into `baselines` before implementation.
3. **Missing values for linear models.** Is training-median imputation with indicators,
   inside the model only, an acceptable reading of spec §4? The alternative is to
   restrict linear models to complete cases, which would drop about 60% of training rows
   for the gross-margin columns alone, or to drop the margin columns.
4. **Evaluation extension.** Approve the optional `loss` argument in `comparisons()` for
   paired Brier and pinball differences (§8).
5. **Selection design.** Keep validation-MAE selection for comparability (recommended), or
   allow rolling-origin selection within training for the linear α?
6. **EPS scale.** EPS surprises are in USD per share, so firms with high EPS (pre-split
   AMZN, GOOGL) dominate pooled loss for every learner. A scale-free sensitivity check,
   for example surprise divided by \(|C_{eps}|\) or by price, would change the target in
   spec §3. It is flagged here, not proposed.
7. **Seasonal random walk.** Include it as a zero-parameter diagnostic despite §7, or leave
   it out?

## 12. References

- Abarbanell, J. S., & Bernard, V. L. (1992). Tests of analysts' overreaction/underreaction to earnings information as an explanation for anomalous stock price behavior. *Journal of Finance* 47(3), 1181–1207. <https://econbiz.de/Record/tests-of-analysts-overreaction-underreaction-to-earnings-information-as-an-explanation-for-anomalous-stock-price-behavior-abarbanell-jeffrey/10005691401>
- Ball, R. T., & Ghysels, E. (2018). Automated earnings forecasts: Beat analysts or combine and conquer? *Management Science* 64(10), 4936–4952. <https://econpapers.repec.org/RePEc:inm:ormnsc:v:64:y:2018:i:10:p:4936-4952>
- Bartov, E., Givoly, D., & Hayn, C. (2002). The rewards to meeting or beating earnings expectations. *Journal of Accounting and Economics* 33(2), 173–204. <https://ideas.repec.org/a/eee/jaecon/v33y2002i2p173-204.html>
- Bernard, V. L., & Thomas, J. K. (1990). Evidence that stock prices do not fully reflect the implications of current earnings for future earnings. *Journal of Accounting and Economics* 13(4), 305–340. <https://econpapers.repec.org/RePEc:eee:jaecon:v:13:y:1990:i:4:p:305-340>
- Bradshaw, M. T., Drake, M. S., Myers, J. N., & Myers, L. A. (2012). A re-examination of analysts' superiority over time-series forecasts of annual earnings. *Review of Accounting Studies* 17(4). <https://ideas.repec.org/a/spr/reaccs/v17y2012i4d10.1007_s11142-012-9185-8.html>
- Cameron, A. C., Gelbach, J. B., & Miller, D. L. (2008). Bootstrap-based improvements for inference with clustered errors. *Review of Economics and Statistics* 90(3), 414–427. <https://www.nber.org/papers/t0344>
- Chen, H., De, P., Hu, Y., & Hwang, B.-H. (2014). Wisdom of crowds: The value of stock opinions transmitted through social media. *Review of Financial Studies* 27(5), 1367–1403. <https://ideas.repec.org/a/oup/rfinst/v27y2014i5p1367-1403..html>
- Chen, X., Cho, Y. H., Dou, Y., & Lev, B. (2022). Predicting future earnings changes using machine learning and detailed financial data. *Journal of Accounting Research* 60(2), 467–515. <https://econpapers.repec.org/RePEc:bla:joares:v:60:y:2022:i:2:p:467-515>
- Da, Z., Gurun, U. G., & Warachka, M. (2014). Frog in the pan: Continuous information and momentum. *Review of Financial Studies* 27(7), 2171–2218. <https://ideas.repec.org/a/oup/rfinst/v27y2014i7p2171-2218..html>
- Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics* 13(3), 253–263. <https://econpapers.repec.org/RePEc:bes:jnlbes:v:13:y:1995:i:3:p:253-63>
- Gneiting, T. (2011). Making and evaluating point forecasts. *Journal of the American Statistical Association*. <https://arxiv.org/abs/0912.0902>
- Gneiting, T., & Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *Journal of the American Statistical Association*. Technical-report version: <https://apps.dtic.mil/sti/html/tr/ADA459827/index.html>
- Heston, S. L., & Sinha, N. R. (2017). News vs. sentiment: Predicting stock returns from news stories. *Financial Analysts Journal* 73(3), 67–83. Working-paper version (FEDS 2016-048): <https://www.federalreserve.gov/econres/feds/news-versus-sentiment-predicting-stock-returns-from-news-stories.htm>
- Hyndman, R. J., & Athanasopoulos, G. *Forecasting: Principles and Practice* (3rd ed.), §5.2. <https://otexts.com/fpp3/simple-methods.html>
- Koenker, R., & Bassett, G. (1978). Regression quantiles. *Econometrica* 46(1), 33–50. <https://www.econometricsociety.org/publications/econometrica/1978/01/01/regression-quantiles>
- Livnat, J., & Mendenhall, R. R. (2006). Comparing the post-earnings announcement drift for surprises calculated from analyst and time series forecasts. *Journal of Accounting Research* 44(1), 177–205. <https://econpapers.repec.org/RePEc:bla:joares:v:44:y:2006:i:1:p:177-205>
- Matsumoto, D. A. (2002). Management's incentives to avoid negative earnings surprises. *The Accounting Review* 77(3), 483–514. <https://scilit.com/publications/be5a3a00d842c78c6fad8811c02c4ca9>
- Niculescu-Mizil, A., & Caruana, R. (2005). Predicting good probabilities with supervised learning. *ICML*. <https://mlanthology.org/icml/2005/niculescumizil2005icml-predicting>
- Platt, J. (1999/2000). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. In *Advances in Large Margin Classifiers*. Note by Lin, Lin & Weng: <https://www.csie.ntu.edu.tw/~cjlin/papers/plattprob.pdf>
- Richardson, S., Teoh, S. H., & Wysocki, P. D. (2004). The walk-down to beatable analyst forecasts: The role of equity issuance and insider trading incentives. *Contemporary Accounting Research* 21(4), 885–924. <https://ideas.repec.org/a/wly/coacre/v21y2004i4p885-924.html>
- scikit-learn. `QuantileRegressor`: <https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.QuantileRegressor.html>; linear models user guide: <https://scikit-learn.org/stable/modules/linear_model.html>; probability calibration: <https://scikit-learn.org/stable/modules/calibration.html>
- Smith, J., & Wallis, K. F. (2009). A simple explanation of the forecast combination puzzle. *Oxford Bulletin of Economics and Statistics* 71(3), 331–355. <https://econpapers.repec.org/RePEc:bla:obuest:v:71:y:2009:i:3:p:331-355>
- So, E. C. (2013). A new approach to predicting analyst forecast errors: Do investors overweight analyst forecasts? *Journal of Financial Economics* 108(3), 615–640. <https://econpapers.repec.org/RePEc:eee:jfinec:v:108:y:2013:i:3:p:615-640>
- Tetlock, P. C. (2011). All the news that's fit to reprint: Do investors react to stale information? *Review of Financial Studies* 24(5), 1481–1512. <https://ideas.repec.org/a/oup/rfinst/v24y2011i5p1481-1512.html>
- Tetlock, P. C., Saar-Tsechansky, M., & Macskassy, S. (2008). More than words: Quantifying language to measure firms' fundamentals. *Journal of Finance* 63(3), 1437–1467. <https://econpapers.repec.org/RePEc:bla:jfinan:v:63:y:2008:i:3:p:1437-1467>
- van Binsbergen, J. H., Han, X., & Lopez-Lira, A. (2023). Man versus machine learning: The term structure of earnings expectations and conditional biases. *Review of Financial Studies* 36(6), 2361–2396. <https://www.nber.org/papers/w27843>
- Wang, Y., Zhang, B., & Zhu, X. The momentum of news. Working paper, AEA 2017 meetings. <https://aeaweb.org/conference/2017/preliminary/paper/G46EGhsb>
- Zou, H., & Hastie, T. (2005). Regularization and variable selection via the elastic net. *JRSS-B* 67(2), 301–320. <https://econpapers.repec.org/RePEc:bla:jorssb:v:67:y:2005:i:2:p:301-320>

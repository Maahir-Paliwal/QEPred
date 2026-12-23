# V0 Specification: Probabilistic Earnings Surprise Forecasting

## 1. Objective and research questions

Build a leakage-free probabilistic model of analyst consensus errors for quarterly EPS and revenue, conceptually \(p(\epsilon_{EPS},\epsilon_{Revenue}\mid X)\). V0 may model the two targets separately; a joint multivariate model is not required.

The experiment asks whether readily obtainable public information provides statistically meaningful predictive signal beyond point-in-time analyst consensus on a genuinely out-of-sample temporal test set. Prioritize, in order: point-in-time correctness, obtainable historical data, economic relevance, low engineering complexity, interpretability, and probabilistic calibration. Do not add complexity merely because data exists.

Answer five questions:

1. Can structured historical fundamentals improve consensus?
2. Does quarter-to-date news improve forecasts beyond fundamentals?
3. Do semantic embeddings outperform simple sentiment and news volume?
4. Does early-quarter news add information beyond middle- and late-quarter news?
5. Are beat probabilities and prediction intervals reasonably calibrated?

The recency-bias hypothesis is that analysts and market participants overweight recent information, leaving earlier news under-incorporated. Preserve coarse news timing to test this. Incremental value from older news is compatible with this hypothesis, but does not prove a psychological cause.

## 2. Observation, universe, and history

One observation is `(company, earnings_event)`, with exactly one feature vector containing only information available before its prediction cutoff. Inputs are current consensus, historical financials/surprises, quarter-to-date news, and simple market features. Labels include actual EPS/revenue and their surprises.

Example: `company=NVDA`, `earnings_event=FY2026 Q2`, `prediction_cutoff=2026-08-26 15:55 ET`.

Start with **100–300 large, highly covered US-listed companies**, selected for sufficient analyst/news coverage, consistent quarterly reporting, liquid common equity, and usable historical EPS/revenue estimates. Do not restrict training to megacaps. Fix the universe before final-test evaluation; report megacaps separately.

| Split | Preferred history |
|---|---|
| Training | 5–10 years, if obtainable |
| Validation | 1 year following training |
| Final untouched backtest | Final two years |

The minimum proof of concept is several years of training plus 1–2 untouched test years. Two years total is acceptable only as an explicitly preliminary feasibility study.

The first run uses a smaller free-data universe and is labelled preliminary; Section 14 lists this and every other approved deviation.

## 3. Targets and forecast reconstruction

For each event, let \(C\) denote consensus at the prediction cutoff and \(A\) the actual result:

\[
y_{eps}=A_{eps}-C_{eps},\qquad
y_{rev}=\frac{A_{rev}-C_{rev}}{C_{rev}}.
\]

The baseline predicts actuals equal to consensus (zero surprise). Corrected forecasts are:

\[
\widehat A_{eps}=C_{eps}+\widehat y_{eps},\qquad
\widehat A_{rev}=C_{rev}(1+\widehat y_{rev}).
\]

Define `BeatEPS = 1(y_eps > 0)` and `BeatRevenue = 1(y_rev > 0)`. Retain and explicitly handle events exactly at consensus.

Consensus is simultaneously an input, the baseline prediction, and the residual-label reference. Always supply current consensus explicitly; never ask the model to infer it. Use the same surprise definitions for historical earnings errors.

## 4. Point-in-time and data-quality rules

For every feature, explicitly verify \(timestamp(x)\le predictionCutoff\); unverifiable features cannot enter V0. Prohibited leakage includes post-earnings news, later consensus revisions, results from the quarter being predicted, future-adjusted article metadata, and future stock prices.

Set the cutoff by release timing:

- **After market close:** shortly before that day's market close.
- **Before market open:** shortly before the prior trading day's close.

Use a conservative buffer when timestamps are imperfect. All historical financial inputs must already have been reported by the cutoff.

Never randomly split observations. Use chronological train/validation/test splits for all preprocessing and selection, including PCA, normalization, hyperparameters, and probability calibration. Fit PCA and normalization on training data only; select hyperparameters and calibrate probabilities on validation data. Keep the final test untouched.

Preserve missing values; do not silently replace them with zeros. Use model-native missing handling where appropriate and optional missing indicators. Distinguish genuine news absence (`article_count = 0`) from a failed news API request, which is a data-quality failure.

Exclude an event from primary evaluation if any of these is missing or unreliable:

- Current consensus EPS or revenue.
- Actual EPS or revenue.
- Earnings timestamp.
- Successful news retrieval.
- Required historical financial context.

Maintain a separate exclusion audit table with reasons.

## 5. Canonical feature schema

The primary input is \(X=[C,F,S,N_E,N_M,N_L,M]\): consensus, historical fundamentals, historical surprises, early/middle/late news representations (including sentiment/volume), and simple market features. Together these capture forecaster expectations, company trajectory, new public information, and a proxy for market incorporation.

The tables below are the single canonical feature inventory. “Recommended” features remain conditional on availability and reliable extraction.

### Analyst consensus — critical; medium acquisition difficulty

Historical acquisition difficulty is justified because consensus defines the hypothesis.

| Status | Features |
|---|---|
| Required | `consensus_eps`, `consensus_revenue` |
| Strongly recommended if readily available | `analyst_count_eps`, `analyst_count_revenue` |

### Historical financials — critical; low acquisition difficulty

Use structured numeric data only. Collect revenue, reported EPS, net income, gross profit, operating income, and diluted shares for the previous four reported quarters wherever consistently available. At minimum, require four quarters of revenue and EPS. Drop gross-profit/operating-income features if inconsistent accounting tags undermine quality; do not embed full filings.

| Status | Features |
|---|---|
| Required | `revenue_q_minus_1` … `revenue_q_minus_4`, `eps_q_minus_1` … `eps_q_minus_4` |
| Required where history permits | `revenue_qoq_growth`, `revenue_yoy_growth`, `revenue_growth_acceleration` |
| Derived EPS features | `eps_qoq_change`, `eps_yoy_change` |
| Recommended where reliable | `gross_margin_q_minus_1`, `gross_margin_change`, `operating_margin_q_minus_1`, `operating_margin_change`, `net_margin_q_minus_1`, `net_margin_change` |

Use normalized growth/context rather than relying heavily on raw revenue scale across companies. With sufficient history:

\[
RevenueYoYGrowth=\frac{Revenue_{q-1}-Revenue_{q-5}}{|Revenue_{q-5}|},\qquad
GrowthAcceleration\approx Growth_{recent}-Growth_{previous}.
\]

For EPS near zero or negative, prefer differences or robust standardized changes to percentage growth. Gross, operating, and net margins are their respective profits/income divided by revenue; include latest-quarter levels and changes when reliable.

### Historical consensus errors — high priority; low–medium acquisition difficulty

Prior errors can capture conservative guidance, persistent beats, varying analyst coverage, and predictable forecast bias.

| Status | Features |
|---|---|
| Required | `previous_eps_surprise`, `previous_revenue_surprise` |
| Strongly recommended | `mean_eps_surprise_last_4q`, `mean_revenue_surprise_last_4q`, `std_eps_surprise_last_4q`, `std_revenue_surprise_last_4q`, `eps_beat_rate_last_4q`, `revenue_beat_rate_last_4q` |

### News — critical; medium acquisition difficulty

News is the central experimental variable. For each prefix `{early,middle,late}`, include:

| Status | Features |
|---|---|
| Required | `{prefix}_news_pc_01` … `{prefix}_news_pc_N` |
| Required | `{prefix}_article_count`, `total_article_count` (one total per event) |
| Include when deduplication clusters are available | `{prefix}_unique_event_count` |
| Required minimum sentiment | `{prefix}_mean_sentiment` |
| Recommended sentiment | `{prefix}_median_sentiment`, `{prefix}_sentiment_std`, `{prefix}_max_positive_sentiment`, `{prefix}_max_negative_sentiment` |

`total_article_count` is the total-quarter count (also described as `total_quarter_article_count`); use one field. If retaining one embedding per duplicate cluster, also retain `syndication_count`. Start with `N = 32`; compare 16/32/64 on validation data. Section 6 defines news processing.

### Market information — high priority; low acquisition difficulty

Use simple daily prices to represent how much public information may already be reflected in the market.

| Status | Features |
|---|---|
| Required | `return_1d`, `return_5d`, `return_20d`, `return_since_previous_earnings`, `realized_volatility_20d`, `market_adjusted_return_20d` |
| Include if cleanly available | `average_volume_20d`, `current_relative_volume` |
| Recommended | `relative_volume_20d` |
| Optional | `sector_adjusted_return_20d` |

Include at least one benchmark return, e.g. `market_adjusted_return_20d = stock_return_20d - SPY_return_20d`. Consider QQQ as an ablation for a technology-heavy universe. Do not invest heavily in factor-model residuals; options and high-frequency data are outside V0.

## 6. News acquisition and representation

Acquire headline, summary when available, publication timestamp, company/ticker association, and source. Prefer a finance-oriented API to Google News or arbitrary-site scraping. Full article text is optional if available, but full-text scraping is excluded because of access/copyright issues, blocking, parsing complexity, disappearing historical pages, storage, and uncertain incremental benefit.

1. **Text:** use `headline + summary`, falling back to headline alone.
2. **Deduplication:** remove duplicates using normalized-headline similarity, publication timing, source, and embedding similarity. Cluster near-duplicate syndicated articles; retain one canonical article or one embedding plus `syndication_count`. Syndicated copies must not count as independent events.
3. **Encoding:** compute \(z_j=Encoder(text_j)\) with a configurable pretrained encoder; do not train it. Financial sentence encoders, modern general embedding models, or suitable FinBERT-derived representations are reasonable. Avoid extensive encoder tuning and cache every article embedding.
4. **Windows:** divide the actual interval from the previous earnings release to the prediction cutoff into equal early/middle/late thirds, rather than assuming 90 days.
5. **Pooling and PCA:** initially mean-pool embeddings separately per window. For the tabular tree model, reduce dimensionality with PCA, e.g. 768 → 32/64. Fit only on training embeddings and choose 16/32/64 dimensions on validation data. Do not feed hundreds of unregularized dimensions into a small firm-quarter dataset.
6. **Separate representations:** retain each window's PCA components. A single quarter-wide pooled embedding is an ablation baseline only, never the primary representation.
7. **Metadata and sentiment:** calculate window counts and financial sentiment per article where practical; aggregate the statistics in the schema. Embeddings remain the primary semantic representation; sentiment does not replace them.

## 7. Data acquisition priorities

| Tier | Data and approach |
|---|---|
| 1 — Easy; use aggressively | SEC structured financials, historical prices, company metadata, earnings dates. SEC EDGAR JSON/XBRL APIs provide filing histories and structured 10-Q/10-K data without an API key; company-facts data and bulk XBRL archives are available. |
| 2 — Moderate but essential | Historical actuals, cutoff-time EPS/revenue consensus, historical company news. Acquire these even if a paid provider is necessary. |
| 3 — Valuable; defer to V1 | Full historical consensus revisions, individual analyst estimates, full transcripts, filing-text NLP, options surfaces. Historical estimate depth may require commercial data. |
| 4 — Expensive/unnecessary for V0 | Proprietary alternative data, high-frequency order books, credit-card datasets, satellite imagery, institutional positioning. Do not acquire for V0. |

Provider examples from the acquisition plan:

- Finnhub company news supplies timestamped headlines, source, summary, URL, and related tickers. Its documented free news history is one year; a longer backtest may require a paid archive or another source.
- Finnhub earnings-calendar data includes estimated/actual EPS and announcement timing; its enterprise offering advertises deeper EPS/revenue-estimate and news histories.
- Alpha Vantage's earnings-estimates API exposes quarterly EPS/revenue estimates, analyst counts, and revisions.

## 8. Explicit V0 exclusions

Defer added datasets until V0 establishes signal:

| Exclusion | Scope/reason |
|---|---|
| Consensus revision trajectories and individual analyst information | No 90/60-day-old consensus, daily revisions, or individual analyst revisions/identities. Point-in-time current consensus suffices for V0; histories add cost and complexity. |
| Filing-text embeddings | No full 10-Q/MD&A, 10-K, or 8-K embeddings. Structured financials provide initial context. |
| Earnings-call transcripts | Previous-quarter transcripts may help, but acquisition/timestamp handling waits until news signal is demonstrated. |
| Options | No implied volatility, skew, expected earnings move, or surfaces. Potentially useful for trading, but unnecessary for the core forecasting hypothesis. |
| Macro data/text | Defer rates, CPI, GDP, FX, commodities, industry indicators, and macro textual feeds; consider later for sector models. |
| Social media | No Reddit, X/Twitter, or StockTwits; noisy and operationally costly. |
| Alternative/supply-chain data | No credit-card data, web traffic, app downloads, satellites, job postings, or proprietary supply-chain databases. |
| Complex architectures | No large temporal neural networks in V0. |

If this economically relevant feature set cannot beat consensus, treat adding exotic datasets skeptically.

## 9. Models and experiments

Use gradient-boosted trees (LightGBM or XGBoost) before neural networks: they suit small tabular datasets, nonlinear interactions, modest compute, and SHAP interpretation. Initially train separate EPS- and revenue-surprise models:

\[
\widehat y_{eps}=f_{eps}(C,F,S,N_E,N_M,N_L,M),\qquad
\widehat y_{rev}=f_{rev}(C,F,S,N_E,N_M,N_L,M).
\]

Train this hierarchy sequentially:

| Model | Inputs/purpose |
|---|---|
| 0 — Consensus baseline | No ML correction; actual forecast equals consensus. |
| 1 — Fundamentals | Consensus + historical financials + historical surprises; tests conventional tabular improvements. |
| 2 — News | Consensus + news embeddings + sentiment + volume; directly tests news beyond consensus. |
| 3 — Primary V0 | All Model 1 and Model 2 features + market features. |

The key comparison is Model 1 versus Model 3: does the full model consistently improve out-of-sample performance beyond fundamentals? Also test semantic embeddings against sentiment/volume alone and the quarter-wide pooled-embedding baseline.

For recency ablations, compare late-only, early-only, early+middle+late, and middle+late news. The key comparison is **all windows versus no early news**. Consistent improvement supports incremental information in older news, with the causal limitation in Section 1.

### Probabilistic forecasts

Do not assume Gaussian residuals. For each target, use tree-based quantile regression for \(Q_{0.10},Q_{0.50},Q_{0.90}\), giving the median and an 80% interval \([Q_{0.10},Q_{0.90}]\).

Quantiles alone do not directly yield smooth, exact beat probabilities. Train separate binary classifiers for \(P(EPSBeat\mid X)\) and \(P(RevenueBeat\mid X)\) with the same features. Calibrate on validation data using isotonic regression or Platt scaling, according to sample size.

### Reference baselines

To show whether a model's gains exceed simple corrections and whether conclusions depend on the learner, also fit these baselines on the same cohort, splits and point-in-time features. They add no data. Every learned quantity is fitted on training data. Hyperparameters are chosen on validation by point-forecast MAE from grids fixed in the design file; the linear beat classifiers' penalty is chosen on validation by calibrated log loss. Learned classifiers are calibrated on validation as in this section; naive probabilities use training data only.

| Model | Definition |
|---|---|
| Median shift | Consensus plus the training-median surprise; training quantiles and beat rate. |
| Mean shift | As the median shift, with the training-mean surprise as the point forecast. A diagnostic only, never a primary comparison: MAE is consistent for the median, and a few extreme events drive the mean. |
| Firm bias | Training median plus a shrunk, recency-weighted average of the firm's previous and last-four-quarter surprises; training residual quantiles; beta-binomial firm beat rate. |
| Linear | For the Model 1, Model 3, market-control and no-early-news feature sets: L1-penalized linear quantile regression for \(Q_{0.10},Q_{0.50},Q_{0.90}\) and an L1 logistic beat classifier with its own penalty grid, with the same training-fitted PCA. Missing inputs are imputed with training medians plus missingness indicators inside the model; stored features stay missing. |
| Sentiment | Linear quantile and logistic regressions on firm surprise history and a count-weighted mean article sentiment over all windows, over the reclustered middle and late windows, or with recency weights chosen on validation. |

Compare Model 3 against the median shift, compare linear full against linear fundamentals and linear no-early-news, and compare the all-window sentiment model against its no-early variant, using the paired clustered comparisons in §12. Baselines are frozen with the other models before any holdout evaluation.

## 10. Required predictions

Output per event:

- Company, earnings timestamp, prediction timestamp.
- Consensus EPS and revenue.
- Predicted median EPS and revenue surprises.
- Predicted actual EPS and revenue, reconstructed using Section 3.
- 10th and 90th surprise percentiles for each target.
- EPS-beat and revenue-beat probabilities.
- Data completeness flags.

Example: consensus EPS `$0.89`, median surprise `+$0.04`, predicted EPS `$0.93`, 80% residual interval `[-$0.01, +$0.09]`, and EPS-beat probability `0.84`.

## 11. Storage and pipeline

Minimum tables: `companies`, `earnings_events`, `consensus_snapshots`, `quarterly_financials`, `news_articles`, `article_embeddings`, `market_prices`, `event_features`, `event_labels`, `model_predictions`. Retain `source`, `retrieval_timestamp`, and `effective_timestamp` on source records when available, plus the exclusion audit table.

Pipeline:

1. Define the universe; fetch earnings events and point-in-time consensus.
2. Fetch historical financials, market prices, and news from the previous earnings release through the cutoff.
3. Deduplicate news; generate/cache embeddings and sentiment; split into early/middle/late windows and pool embeddings.
4. Generate financial, prior-surprise, and market features; construct labels.
5. Run the leakage validator and apply event-quality rules.
6. Split chronologically; fit PCA on training news embeddings only and select preprocessing/model settings on validation data.
7. Train Models 0–3 sequentially, quantile models, and beat classifiers; calibrate probabilities on validation data.
8. Run recency and other specified ablations; evaluate the final untouched test set.

## 12. Evaluation and interpretation

| Task | Required metrics |
|---|---|
| EPS and revenue residual regression, separately | MAE, median absolute error, RMSE |
| Beat classifiers | Brier score, log loss, ROC-AUC, reliability plot |
| Quantile forecasts | Pinball loss, 80% interval coverage, mean interval width |

Also compare corrected absolute forecasts against consensus: \(MAE(\widehat A,A)\) versus \(MAE(C,A)\), using each target's reconstruction formula. Report every model's paired MAE gain over the median-shift baseline as well as over consensus. A gain over consensus that does not survive against the median shift is a bias correction, not evidence of signal. Nominal 80% intervals should cover approximately 80% of outcomes.

News signal must improve performance out of sample, across multiple periods and a meaningful number of firms, beyond fundamentals alone, without a few extreme events dominating results. Consistent `MAE(Model 3) < MAE(Model 1)` matters more than one favorable test period or absolute Model 3 accuracy.

After the full-universe evaluation, report the same metrics for megacaps. Higher news/analyst coverage and faster incorporation may reduce signal; information volume may also leave older news overlooked. Whether megacaps are easier to forecast is an empirical question.

Compute SHAP values and permutation importance for tree models. Aggregate by consensus, historical fundamentals, historical surprises, early/middle/late news, sentiment, news volume, and market features. News contributions, especially early/middle news, are desirable evidence; feature importance is not proof of causality.

## 13. Success and V1 gate

V0 succeeds if news + fundamentals + consensus improve genuinely out-of-sample EPS/revenue forecasts over consensus + fundamentals, ideally with early news adding information beyond recent news. Trading profitability is not required.

Proceed to V1 only after convincing news signal, particularly a positive answer to research question 2 and/or 4. Add full point-in-time analyst revision trajectories, filing-text embeddings, earnings-call transcript embeddings, daily temporal news representations, a TCN/temporal model, and an explicit under-incorporated-news representation.

Prioritize consensus revision history in V1: it allows the system to ask whether analysts already incorporated particular information, bringing the experiment closer to the proposed recency-bias mechanism.

## 14. Preliminary free-data run: approved deviations

The first V0 run uses free sources only. Its purpose is to backtest whether the signal exists, not to produce a definitive result. Its reports must be labelled preliminary. Each item below is an approved deviation from the sections cited, or a rule those sections leave open. Every affected record keeps a quality flag or exclusion reason.

| Topic | Rule for this run | Deviates from |
|---|---|---|
| Universe | 30 currently listed, non-financial large caps with heavy news and analyst coverage. The 8 pilot companies are AAPL, JNJ, KO, HD, CAT, NFLX, SBUX and LLY. The other 22 are MSFT, AMZN, GOOGL, NVDA, INTC, CSCO, XOM, CVX, PG, PEP, WMT, COST, MCD, NKE, PFE, MRK, UNH, HON, UNP, BA, VZ and DIS. Only listed firms have free consensus history, so the sample is survivorship-biased. | §2 (100–300 companies) |
| Consensus | Alpha Vantage estimates carry no as-of date. Each one is used as the consensus at the event cutoff and flagged `preliminary` and `undated`. Consensus EPS is on an adjusted basis, so actual EPS and EPS history also come from Alpha Vantage's adjusted reported EPS. Revenue actuals and revenue history come from SEC GAAP filings. | §4 (unverifiable features cannot enter) |
| News sources | SEC 8-K filings, PR Newswire releases and GDELT headlines from 2019-09-22 14:30 UTC, the first time GDELT records page titles. GDELT's record time is the availability timestamp, and only English headlines are kept. An event whose news windows start before that GDELT date is excluded. A PR Newswire release is available from its last-modified time, so bulk re-dated releases drop out of earlier windows rather than being trusted. | §6 (finance-oriented API preferred), §7 |
| GDELT publishers | GDELT rows are kept only from an allowlist of about 120 mainstream English news, business, finance and industry trade outlets, plus bot and spam filters. The other ~10 million matched rows (aggregators, gadget, entertainment and local sites) are counted but not used. The allowlist and company aliases are versioned in `configs/gdelt_universe_v0.json`. | §6 (all company news) |
| Text models | Embeddings come from ChronoBERT (`manelalab/chrono-bert-v1-20171231`, training data to 2017-12-31). Sentiment comes from FinBERT (`ProsusAI/finbert`, training data to about 2018-10-11). Each is pinned to a revision. An event is eligible only if every text model's training data ends before its cutoff. This replaces a model release date as the availability test. | §6.3 |
| Deduplication | Embedding similarity is used only when a duplicate threshold has been calibrated on training data. Until then, duplicates are found by headline similarity, publication timing and publisher. | §6.2 |
| Release schedule | No free source gives the time each release date was first announced. These companies announce dates weeks ahead, so the schedule is assumed known 7 calendar days before the release, and events are flagged `schedule_assumed`. | §4 (earnings timestamp must be reliable) |
| Release identification | The release is the 8-K item 2.02 filing matched to Alpha Vantage's reported date. An event is excluded if an earlier item 2.02 filing after quarter end disclosed results first, such as preliminary results. | §4 |
| Filer changes | A company keeps one permanent `company` id when its SEC filer changes; `cik` names the filer collected. Disney (`cik-1001039`) is collected from its successor filer, CIK 1744489, which files from March 2019. The earlier filer, now TWDC Enterprises 18, is not merged, so Disney's history before fiscal 2019 Q2 comes only from comparatives in later filings. Exxon Mobil (`cik-34088`) is collected from CIK 34088. Its successor ExxonMobil Holdings, CIK 2115436, files from July 2026 and is not merged, so Exxon releases from 2026 Q2 on are missing. Both losses fall outside the GDELT window or at the end of the sample. | §2 (consistent quarterly reporting) |
| Market prices | Alpaca SIP daily bars from the free plan, stored unadjusted, so returns exclude dividends. A trailing window that spans a split is left missing rather than adjusted with later knowledge. Zero-volume bars are rejected. Each close is compared with the last minute bar before the close; a difference over 1% is flagged, not corrected. | §5 market features |
| Consensus quality | Alpha Vantage estimates are corrupt for some quarters (Pfizer 2022 Q3 EPS 15.52 and revenue $231B; many 2023 averages about 10% below their own week-earlier value). Rule A excludes a snapshot, EPS and revenue together, whose average EPS departs from its own 7-days-ago value by more than 8% of max(\|7-day value\|, $0.25), after converting a 7-day value on the previous quarter's split basis. In events with a cutoff before 2025, 98% of normal-period weekly revisions are under 4.5%, while the corrupt cluster spans 4–12%; 8% keeps most of the data and fixes the 2023-06 periods. The 30-days-ago value is not used: legitimate monthly revisions (95th percentile 9% in normal periods, 31% in 2020, charge-driven moves such as Eli Lilly 2024 Q3) cannot be separated from corruption. A direction-aware variant was rejected because its direction came from an outcome diagnostic. Rule B excludes a snapshot whose revenue is outside 0.5–2 times the mean revenue of the last four events public at its cutoff, or whose \|EPS\| exceeds 3 times max(their largest \|EPS\| on its split basis, $0.50); before 2025 legitimate values span 0.57–1.84 and up to 1.81, the corrupt ones 9.8–12.6 and 3.9–7.6. Known and not caught: the 2023-09 and 2023-10 revenue consensus, whose median revenue surprise of about +6% (against 0–3% in other periods) survives both rules; and UnitedHealth 2023 Q2, whose average EPS of 5.33 is 4.3% below its 7-days-ago 5.57, under rule A's 8%. It is accepted as label noise. | §4 (rule left open: data-quality exclusions) |
| EPS label basis | A provider EPS label is excluded, not replaced, when it equals SEC diluted GAAP EPS (within $0.005, on the provider's split-restated basis) for a company whose provider EPS differed from GAAP in more than 85% of its comparable quarters before 2025 (rule C), or inside a run of four or more consecutive comparable quarters equal to GAAP that follows eight comparable quarters differing in more than 85% of cases (rule C-switch, `provider_basis_switch_gaap`, with any Q4 inside the run that has no SEC value). C-switch judges a label using later quarters' agreement with GAAP. That is acceptable for label cleaning because it never feeds a feature, and it is applied identically in every period. It catches Walmart from fiscal 2022 Q1, where Alpha Vantage switched to GAAP EPS, but also flags Procter & Gamble 2021 Q3–2024 Q1 and Starbucks 2024 Q1–2025 Q1, whose adjusted EPS genuinely equalled GAAP: agreement with GAAP alone cannot separate the two. The history window is the eight quarters before the run rather than all earlier quarters, because Walmart's adjusted EPS also equalled GAAP in several 2016–2020 quarters. The quarter's EPS in `quarterly_financials` stays as a feature input. Known and not caught: Apple fiscal 2024 Q4 and Amazon 2021 Q4, whose provider EPS usually equals GAAP and whose Q4s have no standalone SEC value; Nvidia fiscal 2021 Q4, already excluded by its split-basis mismatch, is also caught by rule B. | §3, §4 (rule left open: label quality) |

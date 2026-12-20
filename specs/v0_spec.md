# V0 Specification: Probabilistic Earnings Surprise Forecasting

## 1. Objective

Build a leakage-free probabilistic model that predicts the residual error in analyst consensus forecasts for quarterly EPS and revenue.

The model should estimate:

\[
p(\epsilon_{EPS},\epsilon_{Revenue}\mid X)
\]

where:

\[
\epsilon_{EPS}
=
ActualEPS-ConsensusEPS
\]

and:

\[
\epsilon_{Revenue}
=
\frac{ActualRevenue-ConsensusRevenue}
{ConsensusRevenue}
\]

The final forecast is:

\[
\widehat{Actual}
=
Consensus+\widehat{\epsilon}
\]

The purpose of V0 is to determine whether a tractable set of public-information features provides statistically meaningful incremental predictive signal over analyst consensus.

V0 should prioritize:

1. Point-in-time correctness
2. Easily obtainable historical data
3. Strong economic relevance
4. Low engineering complexity
5. Interpretability
6. Probabilistic calibration

Do not add complex features merely because they are available.

---

# 2. Core Research Question

The primary question is:

> Given the analyst consensus immediately before earnings, can historical company performance and quarter-to-date news improve the forecast of actual EPS and revenue?

The main benchmark is therefore:

\[
\widehat{Actual}_{baseline}
=
Consensus
\]

against:

\[
\widehat{Actual}_{V0}
=
Consensus+
f(X)
\]

V0 succeeds if:

\[
Error(V0)<Error(Consensus)
\]

on a genuinely out-of-sample temporal test set.

---

# 3. Secondary Hypothesis: Recency Bias

The proposed economic hypothesis is:

> Earlier information from the quarter may remain under-incorporated into analyst expectations because analysts and market participants overweight more recent information.

Therefore V0 must preserve at least coarse temporal information about news.

News should be divided into:

\[
Early,\ Middle,\ Late
\]

quarter windows.

At minimum:

- Early: first third of the earnings interval
- Middle: middle third
- Late: final third

The exact windows should be based on the period between the previous earnings announcement and the current prediction cutoff rather than blindly assuming exactly 90 calendar days.

---

# 4. Unit of Observation

One observation is:

\[
(company,\ earnings\ event)
\]

For each event, create exactly one feature vector using only information known before the prediction cutoff.

Example:

```text
company: NVDA
earnings_event: FY2026 Q2
prediction_cutoff: 2026-08-26 15:55 ET
```

Inputs:

```text
current analyst consensus
historical earnings/fundamentals
quarter-to-date news
simple market features
```

Labels:

```text
actual EPS
actual revenue
EPS surprise
revenue surprise
```

---

# 5. V0 Universe

Do not restrict training to megacaps.

Recommended initial universe:

\[
100-300
\]

large, highly covered US-listed companies.

Selection criteria:

- sufficient analyst coverage;
- frequent news coverage;
- consistent quarterly reporting;
- liquid common equity;
- usable historical EPS and revenue estimates.

Megacaps should be retained as a separately reported evaluation subset.

The company universe must be fixed before evaluating the final test period.

---

# 6. Historical Window

Preferred:

```text
Training:
5–10 years if obtainable

Validation:
1 year

Final backtest:
2 years
```

Minimum acceptable proof-of-concept:

```text
Several years of training
+
1–2 years untouched testing
```

Do not use only two years total unless explicitly treating the project as a preliminary feasibility study.

---

# 7. V0 Feature Philosophy

V0 should contain enough information to represent four things:

\[
\boxed{
BaselineExpectation
+
HistoricalCompanyState
+
QuarterNews
+
RecentMarketState
}
\]

Specifically:

\[
X_{V0}
=
[
Consensus,
HistoricalFundamentals,
HistoricalSurprises,
NewsFeatures,
MarketFeatures
]
\]

V0 should **not** initially include:

- full 10-Q text embeddings;
- earnings-call transcripts;
- options data;
- individual analyst identities;
- supply-chain databases;
- alternative data;
- social media;
- macroeconomic textual feeds;
- large temporal neural networks.

Those can be tested later only if V0 establishes signal.

---

# 8. REQUIRED V0 FEATURE GROUP 1: Current Analyst Consensus

## Priority

Critical.

## Acquisition difficulty

Medium.

This is the one feature group worth tolerating some acquisition difficulty for because the entire hypothesis is defined relative to analyst expectations.

Required variables:

```text
consensus_eps
consensus_revenue
```

Strongly recommended if easily available:

```text
analyst_count_eps
analyst_count_revenue
```

The consensus used must represent the estimate available at the actual prediction cutoff.

The model must receive current consensus as an input.

It must never be asked to infer the analyst consensus implicitly.

---

# 9. Current Consensus Features

Raw values:

\[
C_{EPS}
\]

\[
C_{Revenue}
\]

Derived values:

```text
consensus_eps
consensus_revenue
```

For cross-company models, raw revenue scale should not be relied upon heavily.

Therefore also generate normalized contextual quantities later described in the historical-financial section.

The current consensus is simultaneously:

1. An input feature
2. The baseline prediction
3. The reference point used to define the residual label

---

# 10. REQUIRED V0 FEATURE GROUP 2: Previous Quarterly Financial Performance

## Priority

Critical.

## Acquisition difficulty

Low.

Structured US-company financial data can be obtained directly through SEC EDGAR's JSON/XBRL APIs without an API key. SEC APIs expose company filing histories and structured data from forms including 10-Q and 10-K, and bulk XBRL archives are also available.

Use only structured numeric financial information in V0.

Do not initially embed the complete filing text.

---

# 11. Historical Financial Features

For the previous four reported quarters, collect wherever consistently available:

```text
revenue
reported EPS
net income
gross profit
operating income
diluted shares
```

If gross-profit or operating-income extraction is inconsistent across the universe, they may be dropped rather than allowing poor feature quality to compromise the dataset.

At minimum require:

```text
historical revenue
historical EPS
```

for the previous four quarters.

---

# 12. Derived Historical Revenue Features

For each event calculate:

```text
revenue_q_minus_1
revenue_q_minus_2
revenue_q_minus_3
revenue_q_minus_4
```

More importantly:

\[
RevenueYoYGrowth
=
\frac{Revenue_{q-1}-Revenue_{q-5}}
{|Revenue_{q-5}|}
\]

if sufficient history exists.

Also calculate:

```text
revenue_qoq_growth
revenue_yoy_growth
revenue_growth_acceleration
```

where approximately:

\[
GrowthAcceleration
=
Growth_{recent}
-
Growth_{previous}
\]

These normalized variables are preferable to making the model infer company scale from raw revenue.

---

# 13. Derived EPS Features

Collect:

```text
eps_q_minus_1
eps_q_minus_2
eps_q_minus_3
eps_q_minus_4
```

Derived:

```text
eps_qoq_change
eps_yoy_change
```

Be careful when calculating EPS percentage growth around zero or negative EPS.

Prefer differences or robust standardized changes in those cases.

---

# 14. Margin Features

If structured data quality is sufficient, include:

\[
GrossMargin
=
\frac{GrossProfit}{Revenue}
\]

\[
OperatingMargin
=
\frac{OperatingIncome}{Revenue}
\]

\[
NetMargin
=
\frac{NetIncome}{Revenue}
\]

For V0, include:

```text
gross_margin_q_minus_1
gross_margin_change

operating_margin_q_minus_1
operating_margin_change

net_margin_q_minus_1
net_margin_change
```

These should be considered recommended rather than mandatory if accounting-tag inconsistencies become a major engineering burden.

---

# 15. REQUIRED V0 FEATURE GROUP 3: Historical Earnings Surprise

## Priority

High.

## Acquisition difficulty

Low to medium.

Historical surprise is likely informative because companies can systematically:

- guide conservatively;
- beat estimates frequently;
- exhibit variable analyst coverage;
- have predictable estimate errors.

For previous quarters calculate:

\[
EPSsurprise_{q-k}
=
ActualEPS_{q-k}
-
ConsensusEPS_{q-k}
\]

and:

\[
RevenueSurprise_{q-k}
=
\frac{
ActualRevenue_{q-k}-ConsensusRevenue_{q-k}
}{
ConsensusRevenue_{q-k}
}
\]

---

# 16. Historical Surprise Features

Include at minimum:

```text
previous_eps_surprise
previous_revenue_surprise
```

Strongly recommended:

```text
mean_eps_surprise_last_4q
mean_revenue_surprise_last_4q

std_eps_surprise_last_4q
std_revenue_surprise_last_4q

eps_beat_rate_last_4q
revenue_beat_rate_last_4q
```

These features are simple but potentially powerful.

---

# 17. REQUIRED V0 FEATURE GROUP 4: News

## Priority

Critical.

## Acquisition difficulty

Medium.

News is the central experimental variable.

Without news, this is merely an improved fundamental earnings model.

V0 should use:

```text
headline
summary if available
publication timestamp
company/ticker association
source
```

Full article text is optional for V0.

A finance-oriented API is preferable to attempting to scrape Google News or arbitrary websites.

For example, Finnhub's company-news endpoint exposes timestamped company news including headline, source, summary, URL, and related ticker information. Its currently documented free company-news tier provides one year of historical news, so a longer backtest may require a paid archive or another historical source.

---

# 18. V0 News Text Input

Construct the article representation from:

```text
headline + summary
```

when summary is available.

Otherwise use:

```text
headline
```

Full-text scraping is deliberately excluded from V0.

Reasons:

- copyright/access restrictions;
- publisher blocking;
- HTML parsing complexity;
- historical page disappearance;
- vastly more storage;
- unclear incremental benefit before the hypothesis itself is validated.

---

# 19. News Embeddings

Use a pretrained text encoder.

Do not train the encoder.

For article \(j\):

\[
z_j=Encoder(text_j)
\]

The exact encoder should be configurable.

Reasonable options include:

- financial sentence encoder;
- modern general-purpose embedding model;
- FinBERT-derived representation if appropriate.

Do not optimize encoder choice extensively in V0.

The important experiment is whether semantic news information has signal at all.

Cache every article embedding.

---

# 20. Dimensionality Reduction

Do not feed hundreds of raw embedding dimensions directly into a small firm-quarter dataset without regularization.

For the XGBoost/tabular V0, reduce news embeddings using PCA.

Example:

\[
768
\rightarrow
32
\]

or:

\[
768
\rightarrow
64
\]

The dimensionality must be selected on validation data.

Recommended candidate values:

```text
16
32
64
```

PCA must be fit using the training set only.

Never fit PCA on the full dataset before the temporal split.

---

# 21. News Deduplication

Duplicate articles must be removed.

Use at least:

```text
normalized headline similarity
publication timing
source
embedding similarity
```

Near-duplicate syndicated articles should be clustered.

For each duplicate cluster retain either:

- one canonical article;

or

- one embedding plus a `syndication_count` feature.

Do not count twenty syndicated copies as twenty independent events.

---

# 22. News Temporal Windows

The news period begins:

\[
PreviousEarningsRelease
\]

and ends:

\[
PredictionCutoff
\]

Divide this interval into thirds.

Define:

```text
early_news
middle_news
late_news
```

For each segment calculate an aggregate embedding:

\[
z_{early}
\]

\[
z_{middle}
\]

\[
z_{late}
\]

using mean pooling initially.

---

# 23. Required News Embedding Features

After PCA, retain separate components for each temporal bucket.

Example with 32 PCA dimensions:

```text
early_news_pc_01 ... early_news_pc_32
middle_news_pc_01 ... middle_news_pc_32
late_news_pc_01 ... late_news_pc_32
```

Do not combine all news into one quarter-wide average in the primary V0 model.

A full-quarter pooled embedding should exist only as an ablation baseline.

---

# 24. Required News Metadata Features

For each temporal window include:

```text
article_count
unique_event_count
```

Therefore:

```text
early_article_count
middle_article_count
late_article_count
```

and corresponding unique-event counts where deduplication clusters are available.

Also include:

```text
total_quarter_article_count
```

News volume itself may encode material changes in company activity.

---

# 25. Sentiment Features

Sentiment is inexpensive and interpretable, so include it in V0.

For every article calculate a financial sentiment score if practical.

For each news window:

```text
mean_sentiment
median_sentiment
sentiment_std
max_positive_sentiment
max_negative_sentiment
```

At minimum:

```text
early_mean_sentiment
middle_mean_sentiment
late_mean_sentiment
```

The embeddings remain the primary semantic representation.

Sentiment should not replace embeddings.

---

# 26. REQUIRED V0 FEATURE GROUP 5: Basic Market Information

## Priority

High.

## Acquisition difficulty

Low.

Recent stock behavior tells the model whether public information may already have been incorporated into market prices.

V0 should include only simple daily-price features.

Do not use options or high-frequency data.

---

# 27. Market Features

At prediction cutoff compute:

```text
return_1d
return_5d
return_20d
return_since_previous_earnings
```

Also calculate:

```text
realized_volatility_20d
```

and:

```text
average_volume_20d
current_relative_volume
```

if volume data is available cleanly.

---

# 28. Market-Relative Features

Include at least one benchmark return.

For example:

\[
ExcessReturn_{20d}
=
StockReturn_{20d}
-
SPYReturn_{20d}
\]

For a technology-heavy universe, also consider QQQ as an ablation.

V0 required feature:

```text
market_adjusted_return_20d
```

Optional:

```text
sector_adjusted_return_20d
```

Do not spend significant engineering effort building factor-model residuals in V0.

---

# 29. V0 Canonical Feature Schema

The implementing agent should treat the following as the canonical V0 input.

## A. Analyst baseline

```text
consensus_eps
consensus_revenue
```

Optional:

```text
analyst_count_eps
analyst_count_revenue
```

---

## B. Historical fundamentals

Required:

```text
revenue_q_minus_1
revenue_q_minus_2
revenue_q_minus_3
revenue_q_minus_4

eps_q_minus_1
eps_q_minus_2
eps_q_minus_3
eps_q_minus_4

revenue_qoq_growth
revenue_yoy_growth
revenue_growth_acceleration
```

Recommended where reliable:

```text
gross_margin_q_minus_1
gross_margin_change

operating_margin_q_minus_1
operating_margin_change

net_margin_q_minus_1
net_margin_change
```

---

## C. Historical consensus errors

Required:

```text
previous_eps_surprise
previous_revenue_surprise
```

Recommended:

```text
mean_eps_surprise_last_4q
mean_revenue_surprise_last_4q

std_eps_surprise_last_4q
std_revenue_surprise_last_4q

eps_beat_rate_last_4q
revenue_beat_rate_last_4q
```

---

## D. News embeddings

Required:

```text
early_news_pc_01 ... early_news_pc_N
middle_news_pc_01 ... middle_news_pc_N
late_news_pc_01 ... late_news_pc_N
```

where initially:

```text
N = 32
```

and 16/32/64 should be compared during validation.

---

## E. News volume

Required:

```text
early_article_count
middle_article_count
late_article_count
total_article_count
```

Recommended:

```text
early_unique_event_count
middle_unique_event_count
late_unique_event_count
```

---

## F. News sentiment

Required:

```text
early_mean_sentiment
middle_mean_sentiment
late_mean_sentiment
```

Recommended:

```text
early_sentiment_std
middle_sentiment_std
late_sentiment_std
```

---

## G. Market features

Required:

```text
return_1d
return_5d
return_20d
return_since_previous_earnings
realized_volatility_20d
market_adjusted_return_20d
```

Recommended:

```text
relative_volume_20d
```

---

# 30. Explicitly Excluded From V0

Do not include these unless V0 has already established signal.

## Consensus revision trajectory

Examples:

```text
consensus_90d_ago
consensus_60d_ago
daily consensus revisions
individual analyst revisions
```

Reason:

Highly valuable, but historical point-in-time revision histories can substantially increase data cost and engineering complexity.

This belongs in V1.

The only analyst information V0 absolutely requires is the point-in-time consensus immediately before earnings.

---

## Full filing-text embeddings

Exclude:

```text
10-Q MD&A embeddings
10-K embeddings
8-K embeddings
```

Reason:

Structured historical financials already capture much of the basic information required for the initial hypothesis test.

Filing-text embeddings can be added in V1.

---

## Earnings call transcripts

Exclude from V0.

Previous-quarter transcripts could plausibly provide signal, but acquisition and timestamp handling add complexity.

Add only after news signal has been demonstrated.

---

## Options information

Exclude:

```text
implied volatility
option skew
expected earnings move
```

These may be extremely useful for trading but are not necessary to determine whether news improves fundamental surprise forecasting.

---

## Macro features

Exclude initially:

```text
rates
CPI
GDP
FX
commodity prices
industry indicators
```

These can later be incorporated when modeling particular sectors.

---

## Social media

Exclude:

```text
Reddit
X/Twitter
StockTwits
```

High noise and additional engineering complexity.

---

## Alternative data

Exclude:

```text
credit-card data
web traffic
app downloads
satellite data
job postings
supply-chain proprietary data
```

Not needed for hypothesis validation.

---

# 31. Why V0 Is Strong Enough

V0 contains information from four distinct channels:

\[
Consensus
\]

represents what professional forecasters currently believe.

\[
HistoricalFundamentals
\]

represent the company's existing earnings trajectory.

\[
News
\]

represents new information arriving during the quarter.

\[
PriceAction
\]

provides a crude measure of how much of that information the market may already have absorbed.

Therefore:

\[
f(
Consensus,
Fundamentals,
News,
Price
)
\]

is sufficiently rich to test whether there is meaningful residual information in quarter-to-date news.

If this feature set cannot outperform consensus, adding more exotic datasets should be treated skeptically.

---

# 32. Labels

For every earnings event create:

## Revenue

\[
y_{rev}
=
\frac{
ActualRevenue-ConsensusRevenue
}{
ConsensusRevenue
}
\]

## EPS

Primary:

\[
y_{eps}
=
ActualEPS-ConsensusEPS
\]

Also calculate:

\[
BeatEPS=1(y_{eps}>0)
\]

\[
BeatRevenue=1(y_{rev}>0)
\]

Do not discard events exactly at consensus; handle them explicitly.

---

# 33. Initial Modeling Strategy

V0 should use gradient-boosted trees before neural networks.

Recommended:

```text
LightGBM
or
XGBoost
```

Reasons:

- works well on relatively small tabular datasets;
- handles nonlinear interactions;
- efficient;
- interpretable through SHAP;
- little compute required;
- good benchmark before introducing temporal architectures.

Train separate models initially for:

```text
EPS surprise
Revenue surprise
```

Do not require a joint multivariate model in V0.

---

# 34. Model Hierarchy

Train the following sequentially.

## Model 0

Consensus only.

No ML correction:

\[
\widehat{Actual}=Consensus
\]

---

## Model 1

Historical fundamentals only:

```text
consensus
historical financials
historical surprises
```

This establishes whether conventional tabular information improves analyst consensus.

---

## Model 2

News only beyond consensus:

```text
consensus
news embeddings
news sentiment
news volume
```

This directly tests the core news hypothesis.

---

## Model 3 — Primary V0

```text
consensus
historical financials
historical surprises
news embeddings
news sentiment
news volume
market features
```

This is the main V0 model.

---

# 35. Most Important Statistical Comparison

The most important result is not the absolute accuracy of Model 3.

It is:

\[
Model1
\quad vs \quad
Model3
\]

because both contain fundamentals, but only Model 3 contains the full quarter-to-date news signal.

If:

\[
Error(Model3)
<
Error(Model1)
\]

consistently out of sample, news appears to provide incremental information.

---

# 36. Recency-Bias Ablations

Train:

## Recent-only model

```text
late-quarter news
```

## Early-only model

```text
early-quarter news
```

## Full model

```text
early + middle + late
```

## No-early model

```text
middle + late
```

The key comparison is:

\[
FullQuarter
\quad vs \quad
NoEarly
\]

If full-quarter performance is consistently superior, older news contains incremental information.

That is evidence compatible with the recency-bias hypothesis.

It is not, by itself, proof that analyst psychology is specifically causing the effect.

---

# 37. Probabilistic V0

V0 should produce uncertainty estimates without assuming Gaussian residuals.

Preferred initial approach:

\[
\boxed{\text{Quantile regression}}
\]

Train models for:

\[
Q_{0.10}
\]

\[
Q_{0.50}
\]

\[
Q_{0.90}
\]

for both EPS and revenue surprise.

This gives an 80% prediction interval:

\[
[Q_{0.10},Q_{0.90}]
\]

without assuming that earnings surprises follow a Gaussian distribution.

---

# 38. Beat Probability

Quantile regression alone does not directly yield a smooth exact beat probability.

Therefore V0 should additionally train binary classifiers:

\[
P(EPSBeat\mid X)
\]

and:

\[
P(RevenueBeat\mid X)
\]

using the same features.

Calibrate these probabilities using validation data.

Possible methods:

```text
isotonic regression
Platt scaling
```

depending on sample size.

---

# 39. Required V0 Output

For each event output:

```text
company
earnings timestamp
prediction timestamp

consensus EPS
consensus revenue

predicted median EPS surprise
predicted median revenue surprise

predicted EPS
predicted revenue

10th percentile surprise
90th percentile surprise

P(EPS beat)
P(revenue beat)

data completeness flags
```

Example:

```text
NVDA

Consensus EPS:
$0.89

Median predicted EPS surprise:
+$0.04

Predicted EPS:
$0.93

80% residual interval:
[-$0.01, +$0.09]

P(EPS beat):
0.84
```

---

# 40. Temporal Split

Never randomly split observations.

Preferred:

```text
Train:
oldest several years

Validation:
following year

Test:
final two years
```

All preprocessing must obey the same temporal split.

This includes:

- PCA;
- normalization;
- hyperparameter selection;
- probability calibration.

---

# 41. Dataset Leakage Rule

For every feature \(x\):

\[
timestamp(x)
\leq predictionCutoff
\]

must be explicitly verifiable.

If the timestamp cannot be verified, the feature should not enter V0.

Examples of prohibited leakage:

```text
post-earnings news
later revisions to consensus
financial results from the quarter being predicted
future-adjusted article metadata
future stock prices
```

---

# 42. Prediction Cutoff

Define the cutoff according to release timing.

For after-market-close earnings:

```text
prediction cutoff:
shortly before market close that day
```

For before-market-open earnings:

```text
prediction cutoff:
shortly before prior trading-day close
```

Use a conservative buffer if timestamps are imperfect.

---

# 43. Data Acquisition Difficulty Ranking

## Tier 1 — Easy

Use these aggressively.

```text
SEC structured financials
historical market prices
company metadata
earnings dates
```

SEC company-facts and filing-history data are freely available through official APIs.

---

## Tier 2 — Moderate but essential

```text
historical earnings actuals
pre-earnings consensus EPS
pre-earnings consensus revenue
historical company news
```

These are central enough to the hypothesis that V0 should acquire them even if a paid provider is required.

Finnhub currently documents earnings-calendar data containing estimated and actual EPS and the announcement timing; its company-news interface exposes timestamped company news.

Alpha Vantage also currently exposes quarterly EPS/revenue estimates, analyst counts, and revision information through its earnings-estimates API.

---

## Tier 3 — Valuable but defer

```text
full historical consensus revision trajectory
individual analyst estimates
full earnings transcripts
full filing text NLP
options surfaces
```

Implement in V1.

Historical estimate depth can become a commercial-data issue; for example, Finnhub advertises much deeper EPS/revenue estimate and company-news histories in its enterprise offering.

---

## Tier 4 — Expensive / unnecessary for proof of concept

```text
proprietary alternative data
high-frequency order book data
credit-card datasets
satellite imagery
institutional positioning
```

Do not acquire for V0.

---

# 44. Feature Importance Analysis

For tree-based models compute:

```text
SHAP values
permutation importance
```

Aggregate importance by feature family:

```text
consensus
historical fundamentals
historical surprises
early news
middle news
late news
sentiment
news volume
market features
```

A desirable result would show meaningful contribution from news features, especially early or middle-quarter news.

Do not use feature importance as proof of causality.

---

# 45. Missing Data Policy

Do not silently replace unavailable values with zeros.

For every potentially missing variable:

- preserve missingness;
- use model-native missing handling where appropriate;
- optionally create missing-indicator variables.

News absence is itself meaningful.

For example:

```text
article_count = 0
```

is different from:

```text
news API failed
```

The latter must be represented as a data-quality failure.

---

# 46. Minimum Event Quality Rules

Exclude an event from primary evaluation if:

- current consensus EPS is missing;
- current consensus revenue is missing;
- actual EPS or revenue is missing;
- earnings timestamp cannot be reliably determined;
- news retrieval clearly failed;
- required historical financial context is absent.

Keep a separate audit table recording exclusion reasons.

---

# 47. V0 Database Tables

At minimum:

```text
companies

earnings_events

consensus_snapshots

quarterly_financials

news_articles

article_embeddings

market_prices

event_features

event_labels

model_predictions
```

All source records should retain:

```text
source
retrieval_timestamp
effective_timestamp
```

when available.

---

# 48. V0 Pipeline

```text
1. Define company universe

2. Fetch earnings events

3. Obtain point-in-time consensus

4. Fetch historical financials

5. Fetch historical market prices

6. Fetch news between previous earnings and prediction cutoff

7. Deduplicate news

8. Generate article embeddings

9. Generate sentiment

10. Split news into early/middle/late windows

11. Pool embeddings by window

12. Generate historical financial features

13. Generate prior-surprise features

14. Generate market features

15. Construct labels

16. Run leakage validator

17. Temporal train/validation/test split

18. Fit PCA on training news embeddings only

19. Train Model 0

20. Train Model 1

21. Train Model 2

22. Train Model 3

23. Train quantile models

24. Train/calibrate beat classifiers

25. Run recency ablations

26. Evaluate final untouched test set
```

---

# 49. Primary Evaluation Metrics

For EPS residual regression:

```text
MAE
median absolute error
RMSE
```

For revenue residual regression:

```text
MAE
median absolute error
RMSE
```

Compare final absolute forecasts against consensus.

The key metric is:

\[
MAE(
Consensus+\hat{\epsilon},
Actual
)
\]

versus:

\[
MAE(
Consensus,
Actual
)
\]

---

# 50. Probabilistic Metrics

For beat classifiers:

```text
Brier score
log loss
ROC-AUC
reliability plot
```

For quantile forecasts:

```text
pinball loss
80% interval coverage
mean interval width
```

A nominal 80% prediction interval should cover approximately 80% of outcomes.

---

# 51. V0 Signal Criteria

V0 should be considered to show real signal only if news improves performance:

1. Out of sample
2. Across multiple time periods
3. Across a meaningful number of firms
4. Beyond fundamentals alone
5. Without a few extreme events dominating results

For example:

\[
MAE(Model3)<MAE(Model1)
\]

should hold consistently rather than only for one lucky test period.

---

# 52. Megacap Analysis

After evaluating the full universe, report the same metrics for megacaps.

The project hypothesis predicts that the signal may differ in megacaps because:

- news volume is higher;
- analyst coverage is greater;
- information incorporation may be faster;
- but the volume of information may also increase the possibility that some older information is overlooked.

Do not assume beforehand that megacaps will be easier to beat.

Treat this as an empirical question.

---

# 53. What V0 Is Supposed to Answer

V0 should provide clear answers to:

### Question 1

Can structured historical fundamentals improve analyst consensus?

### Question 2

Does quarter-to-date news improve forecasts after accounting for historical fundamentals?

### Question 3

Do semantic embeddings outperform simple news sentiment/volume?

### Question 4

Does early-quarter news add information beyond middle- and late-quarter news?

### Question 5

Are the resulting beat probabilities and intervals reasonably calibrated?

If the answer to Questions 2 and/or 4 is yes, proceed to V1.

---

# 54. V1 Trigger

Only begin V1 if V0 demonstrates convincing news signal.

V1 should then add:

```text
full point-in-time analyst revision trajectory
filing-text embeddings
earnings-call transcript embeddings
daily temporal news representations
TCN / temporal model
explicit under-incorporated-news representation
```

The most important V1 feature should probably be the consensus revision history because it allows the system to ask:

> Was this information already incorporated by analysts?

That is much closer to the proposed mechanism of recency bias.

---

# 55. V0 Success Definition

The V0 experiment is successful if it demonstrates that:

\[
\boxed{
News + Fundamentals + Consensus
}
\]

provides better out-of-sample estimates of:

\[
\boxed{
ActualEPS,\ ActualRevenue
}
\]

than:

\[
\boxed{
Consensus + Fundamentals
}
\]

and ideally shows that:

\[
\boxed{
EarlyQuarterNews
}
\]

contains incremental information beyond more recent news.

Trading profitability is **not required** for V0 success.

---

# 56. Final V0 Feature Set Summary

The final required feature families are:

| Feature group | V0? | Acquisition difficulty | Reason |
|---|---|---:|---|
| Current EPS consensus | Yes | Medium | Defines baseline |
| Current revenue consensus | Yes | Medium | Defines baseline |
| Previous 4 quarters revenue/EPS | Yes | Low | Company trajectory |
| Revenue growth | Yes | Low | Fundamental momentum |
| Prior EPS/revenue surprises | Yes | Medium | Persistent forecast bias |
| Early news embeddings | Yes | Medium | Core recency hypothesis |
| Middle news embeddings | Yes | Medium | Core recency hypothesis |
| Late news embeddings | Yes | Medium | Core recency hypothesis |
| News volume | Yes | Low once news exists | Event intensity |
| News sentiment | Yes | Low once news exists | Interpretable text signal |
| 1/5/20-day stock returns | Yes | Low | Market incorporation |
| Return since prior earnings | Yes | Low | Quarter market state |
| 20-day volatility | Yes | Low | Market uncertainty |
| Market-adjusted return | Yes | Low | Relative price response |
| Analyst revision history | No — V1 | High | Valuable but harder |
| Full filing embeddings | No — V1 | Medium | Extra complexity |
| Earnings-call NLP | No — V1 | Medium/high | Extra complexity |
| Options data | No — V1+ | Medium/high | Trading rather than core hypothesis |
| Alternative data | No | High | Unnecessary for V0 |

---

# 57. Canonical V0 Model Definition

The primary V0 model is therefore:

\[
\hat\epsilon_{EPS}
=
f_{EPS}(
C,
F,
S,
N_E,
N_M,
N_L,
M
)
\]

and:

\[
\hat\epsilon_{Revenue}
=
f_{Revenue}(
C,
F,
S,
N_E,
N_M,
N_L,
M
)
\]

where:

- \(C\): current analyst consensus
- \(F\): historical fundamentals
- \(S\): previous earnings surprises
- \(N_E\): early-quarter news representation
- \(N_M\): middle-quarter news representation
- \(N_L\): late-quarter news representation
- \(M\): simple market features

Use gradient-boosted trees for the primary point/quantile models.

Separately estimate:

\[
P(EPSBeat\mid X)
\]

and:

\[
P(RevenueBeat\mid X)
\]

and calibrate those probabilities on validation data.

---

# 58. One-Sentence V0 Definition

> V0 is a leakage-free, probabilistic residual forecasting system that starts from the point-in-time analyst EPS and revenue consensus and tests whether readily obtainable historical fundamentals, previous forecast errors, quarter-to-date news embeddings split by recency, news sentiment/volume, and simple market-price information improve the prediction of the upcoming earnings release.
# News analogues: nearest-neighbour forecasts from news

Workstream 5 of 5 for the news models. Branch `news-analogues`. Code in
[`analogues.py`](../../src/qepred/analogues.py), tests in
[`test_analogues.py`](../../tests/test_analogues.py).

**Result on 2024 validation: negative.** All three analogue models are worse than
`firm_bias` and `median_shift` for both targets, and the news analogues are no better
than the fundamentals control. A training-only, leave-firm-out check shows the same
thing, so this is not a validation-sample accident. Validation has 78 events and has
been used many times, so these numbers are development diagnostics only.

## Research and the choice made

- **Analogue forecasting** predicts from what followed the most similar past states. It
  goes back to Lorenz's weather analogues (Lorenz 1969, *J. Atmos. Sci.* 26:636–646).
  k-nearest-neighbour regression is consistent under weak conditions (Stone 1977, *Ann.
  Statist.* 5:595–620; Cover and Hart 1967, *IEEE Trans. Inf. Theory* 13:21–27). The
  only choices are the representation, k and the weighting, which suits 340 labels.
- **Text similarity in finance.** Firm-level text similarity carries economic content:
  product-description similarity defines industries (Hoberg and Phillips 2016, *JPE*
  124:1423–1465), and changes in a firm's own filings predict returns (Cohen, Malloy and
  Nguyen 2020, *J. Finance* 75:1371–1415). Both suggest that raw text vectors mostly
  encode *who* the firm is, and that the informative part is the change relative to the
  firm's own past. That is the reason for the firm demeaning below.
- **Retrieval over learned mappings.** kNN-LM (Khandelwal et al. 2020, ICLR) improves a
  language model by interpolating with neighbours retrieved from an embedding memory,
  without training a mapping. Our analogue is the regression version of that idea.
- **Embedding geometry.** Contextual BERT embeddings are anisotropic: almost all
  vectors point in a narrow cone, so raw cosine is close to 1 for unrelated texts
  (Ethayarajh 2019, EMNLP). The project sees the same with ChronoBERT (unrelated
  headlines score about 0.97, [experiment](../experiment.md#text-models)). Centring and
  whitening restores useful cosine geometry (Su et al. 2021, "Whitening sentence
  representations", arXiv:2103.15316). Distances concentrate in high dimensions (Beyer et
  al. 1999, ICDT), so neighbours are found in a 16- or 32-dimensional whitened space.

Sources are cited from the literature, not re-fetched for this work.

## Design

All grids and fixed constants below were set before the first development run and have
not changed.

### Representation

- **Blocks.** `analog_news` uses the early, middle and late pools of `news["all"]`
  (mean ChronoBERT vectors of the canonical stories in each third, as `news.py` builds
  them). `analog_no_early` uses the middle and late pools of the reclustered
  `news["no_early"]`. `analog_fundamentals` uses one block: the `fundamentals` and
  `surprises` groups, preprocessed by the training-fitted `baselines.Preprocessor`
  (missingness indicators, median imputation, 1–99% clipping, standardisation).
- **Firm demeaning (point in time).** From each block the model subtracts the mean of
  the same block over the firm's earlier *training* events, those with a cutoff
  strictly before the event's cutoff. At least `MIN_HISTORY = 2` such events are needed;
  otherwise the block is dropped for that event. Validation and test events use all of
  the firm's training events, so their representation does not depend on other
  validation or test rows.
- **Whitening.** One PCA (`whiten=True`, full SVD, deterministic) is fitted to the
  demeaned training blocks of all of the model's windows, as `matrix.fit_pca` pools
  windows. Its size is min(32, blocks − 1, input width). The candidate dimension d
  takes the first d whitened components, which equals a d-component whitened PCA.
  The PCA is fitted *after* demeaning, so its components describe within-firm variation
  rather than firm identity.
- **Empty windows.** An empty window, or one dropped for lack of firm history, is
  absent. Cosine similarity is computed over the concatenation of the blocks both events
  have. Events that share no block are not neighbours. Nothing is filled with zeros.

### Neighbours and forecast

- **Pool.** Training events only, for validation and test queries alike. A neighbour must
  belong to another firm, must not be the query itself, and its label
  (`event.effective_timestamp`) must be public strictly before the query's cutoff.
  For validation and test queries the last rule always holds, because every training
  label is public before the validation boundary.
- **Target.** The residual r = surprise − `firm_bias` point, so the analogue adds to firm
  bias. The base is the frozen, validation-selected `firm_bias` model; without a previous
  surprise it would fall back to the training-median surprise (no event needed it).
- **Point.** base + Σ wⱼ rⱼ over the k most similar neighbours (fewer if fewer are
  eligible; the base alone if none are). Weights are uniform or softmax(cosine / τ).
  Similar neighbours are ordered by cosine with a stable sort over the pool's time order.
- **Quantiles.** q10 and q90 = point + ½ · (q10, q90 of the neighbours' residuals around
  their weighted mean) + ½ · (q10, q90 of the training leave-firm-out residuals of the
  analogue point). The weight ½ (`SHRINK`) is fixed. Crossed bounds are clamped by
  `baselines.bounded`.
- **Beat probability.** (n_eff · f + 10 · p₀) / (n_eff + 10), where f is the weighted
  share of neighbours with a positive surprise, n_eff = 1 / Σ wⱼ² and p₀ is the training
  beat rate. The prior strength 10 (`BEAT_STRENGTH`) is fixed; no validation calibration.
- **Training-row scoring.** The training residual quantiles come from leave-firm-out
  predictions on training rows: each row excludes itself, its firm and any event whose
  label was not yet public at its cutoff. The first events of each firm (no demeaning
  history) and events with no eligible neighbour fall back to the base.

### Grids and selection

| Setting | Grid | Rule |
|---|---|---|
| d (`analog_dimensions`) | 16, 32 | capped at the fitted PCA size |
| k (`analog_neighbours`) | 5, 10, 20, 40 | |
| τ (`analog_temperatures`) | uniform, 0.05, 0.1 | uniform always included |

24 candidates per model and target, chosen by validation MAE of the point. Ties go to
larger k, then uniform weights (then larger τ), then smaller d. Fixed constants:
`MIN_HISTORY = 2`, `SHRINK = 0.5`, `BEAT_STRENGTH = 10`.

### Diagnostic variant

`within_firm` in `selection.json` uses the *same-firm* earlier neighbours with raw
(not demeaned) whitened pools, at the chosen (d, k, τ). It is a diagnostic only and is
not a registered model.

### Point-in-time argument

- Text inputs are the pools `news.py` builds from articles published and available in
  the event's own windows (previous release → cutoff). An article after the cutoff
  leaves the analogue forecast unchanged (test).
- Firm means use only the firm's training events with an earlier cutoff (test). Their
  news windows end at their own cutoffs, so all of their text was public.
- Neighbours carry labels public before the query cutoff, from other firms (test).
- PCA, preprocessing, residuals, residual quantiles and the beat rate are fitted on
  training rows. Changing validation features and labels leaves them unchanged (test);
  validation only selects (d, k, τ).
- No language model is added: ChronoBERT (training data to 2017-12-31) and FinBERT
  are the existing encoders, and the existing availability gate applies. No events are
  removed beyond the current cohort.
- Nothing is cross-fitted because nothing supervised is fitted on training rows and
  then used as a training-row feature. The training leave-firm-out scoring above plays
  that role for the residual quantiles.

## Validation results (2024, 78 events, 25 firms)

Development run at commit `79a42f1`, design `data/designs/v0_final.json`.

### Chosen settings

| Model | Target | d | k | τ | grid edge |
|---|---|---:|---:|---|---|
| `analog_news` | EPS | 32 | 10 | 0.05 | d, τ |
| `analog_news` | revenue | 32 | 40 | uniform | d, k |
| `analog_no_early` | EPS | 16 | 40 | uniform | d, k |
| `analog_no_early` | revenue | 16 | 40 | uniform | d, k |
| `analog_fundamentals` | EPS | 32 | 5 | uniform | d, k |
| `analog_fundamentals` | revenue | 16 | 40 | uniform | d, k |

With only two dimensions every choice is a grid edge. k = 40 is the largest neighbour
average, the closest the grid gets to "add nothing to the base". The grids were not
widened.

### Accuracy

| Model | EPS MAE | Revenue MAE | EPS Brier | EPS AUC | Revenue Brier | Revenue AUC |
|---|---:|---:|---:|---:|---:|---:|
| `median_shift` | 0.1449 | 0.02206 | 0.1147 | 0.50 | 0.2025 | 0.50 |
| `firm_bias` | 0.1340 | 0.02206 | 0.1178 | 0.52 | 0.1983 | 0.62 |
| `full` | 0.1440 | 0.02230 | 0.1095 | 0.65 | 0.2025 | 0.50 |
| `analog_news` | 0.2726 | 0.02817 | 0.1152 | 0.54 | 0.1997 | 0.60 |
| `analog_no_early` | 0.2925 | 0.02670 | 0.1183 | 0.50 | 0.1980 | 0.62 |
| `analog_fundamentals` | 0.1641 | 0.02642 | 0.1092 | 0.59 | 0.2024 | 0.52 |

### Paired MAE gains (positive favours the candidate; company-clustered 95% intervals)

| Candidate vs base | EPS gain | EPS 95% | firms improved | Revenue gain | Revenue 95% | firms improved |
|---|---:|---|---:|---:|---|---:|
| `analog_news` vs `firm_bias` | −0.1386 | [−0.206, −0.067] | 5/25 | −0.00611 | [−0.00835, −0.00395] | 4/25 |
| `analog_news` vs `median_shift` | −0.1277 | [−0.191, −0.063] | 8/25 | −0.00611 | [−0.00835, −0.00395] | 4/25 |
| `analog_news` vs `analog_fundamentals` | −0.1084 | [−0.175, −0.043] | 7/25 | −0.00174 | [−0.00367, −0.00003] | 8/25 |
| `analog_news` vs `analog_no_early` | +0.0199 | [−0.045, +0.087] | 11/25 | −0.00147 | [−0.00328, +0.00041] | 6/25 |
| `full` vs `analog_news` | +0.1286 | [+0.061, +0.195] | 18/25 | +0.00586 | [+0.00289, +0.00952] | 19/25 |

For revenue `firm_bias` chose κ = 0, so it equals `median_shift` and the two rows match.
Paired Brier gains of `analog_news` over `firm_bias` and `median_shift` are within noise
(EPS +0.0026 [−0.012, +0.018] and −0.0005 [−0.008, +0.006]; revenue −0.0014
[−0.017, +0.013] and +0.0028 [−0.015, +0.018]). Pinball loss is worse: EPS −0.033
[−0.053, −0.012] against `firm_bias`.

### Why it fails

- **No neighbour signal on training either.** Leave-firm-out on training rows (no
  validation data), at the chosen settings, EPS MAE is 0.705 for `analog_news` against
  0.478 for its base; revenue 0.0344 against 0.0326. A training-only check of the
  aggregator (`analog_news` EPS, 279 scorable training rows): the base residual error is
  0.509, the weighted mean vote 0.786 (k = 10, τ = 0.05) or 0.654 (k = 40, uniform), and
  a weighted *median* vote 0.626 or 0.515. A robust vote removes most of the damage but
  still does not beat "add nothing". The same holds for `analog_no_early` and
  `analog_fundamentals`. This check was run after the validation results and is not a
  registered model.
- **Heavy tails.** The vote is a mean of heavy-tailed residuals (a few training events
  have EPS surprises of several dollars). With k = 10 and τ = 0.05 a single outlying
  neighbour moves the forecast by tens of cents.
- **Similarity is weakly macro and sector driven.** Among training queries, 16% of
  `analog_news` EPS neighbours report in the query's calendar quarter against 4% for a
  random eligible event, and 18% share its sector against 12%. On validation, where
  every neighbour is from an earlier year, 20% share the sector (13% expected) and 24%
  the quarter of the year (25% expected). The median neighbour is 191 days (training)
  and 555 days (validation) older than the query. So demeaned news similarity partly
  matches dates and sectors, but those neighbours do not share residual surprises.
- **Within-firm diagnostic.** Same-firm earlier neighbours with raw pools give EPS MAE
  0.199 and revenue 0.0272: better than cross-firm `analog_news` for EPS, still worse
  than `firm_bias` (0.134), which already uses the firm's own history directly.
- **Coverage.** 60 of 340 training events have no block after demeaning (the first two
  events of each firm), and 61 have no eligible neighbour; all 78 validation events have
  blocks and neighbours. No `firm_bias` fallbacks were needed.

### Training-period examples

Training leave-firm-out neighbours of `analog_news` (EPS model, d = 32), from the run's
pickled pool and the archive's canonical stories; the three queries with the most
similar top neighbour and one more. Latest headlines before each cutoff, shortened.

- **Walmart FY2021 Q4** (cutoff 2021-02-17; "Walmart earnings preview", "Walmart
  earnings awaited tomorrow"). Top neighbour, cosine 0.61: **Amazon FY2020 Q4**
  (2021-02-02; "UPS's e-commerce bonanza amps up courier's dependence on Amazon",
  "Amazon to pay $61.7 million to drivers"). Next: two Alphabet quarters at cosine 0.33.
- **Nvidia FY2024 Q2** (2023-08-23; "AI chip maker Nvidia up ahead of results",
  "Trading strategies for Nvidia stock before and after Q2 earnings"). Neighbours:
  Intel FY2023 Q2 (0.53; "Intel all set to report earnings today, options market
  implies 6.5% move"), Apple FY2023 Q2 (0.48) and Cisco FY2023 Q3 (0.37), each with a
  "Trading strategies … before and after … earnings" headline.
- **Nvidia FY2024 Q1** (2023-05-24; "Nvidia Q1 earnings: AI to power data center").
  Neighbours: Home Depot FY2023 Q1 (0.52; "Home Depot earnings expected to fall for the
  first time in three years"), Apple FY2023 Q2 (0.37), Microsoft FY2023 Q3 (0.25).
- **Boeing FY2022 Q4** (2023-01-24; "Investors eye Boeing jet production outlook"; a
  737 crash investigation story). Neighbours: Home Depot FY2021 Q2 (0.29), Amazon FY2021
  Q2 (0.27), Home Depot FY2022 Q2 (0.27): generic pre-earnings market coverage.

The neighbours match the *genre* of pre-earnings coverage (previews, options-implied
moves, templated "trading strategies" articles), the sector and the earnings season,
rather than the substance of the quarter. A sector-and-season match does not predict a
firm's surprise beyond its own history.

## Determinism and identity

The run and its repeat (`artifacts/news-analogues-dev`, `...-dev-repeat`) give
byte-identical `model_predictions.jsonl` rows for the three analogue models. All 20
existing models' rows in `validation/model_predictions.jsonl` are byte-identical to the
reference run `artifacts/v0-freeze-2026-12-23`.

## Limitations

- 340 training labels across about 30 firms: the pool behind each query holds roughly
  270–330 events of other firms, so even a real but small analogue effect would be hard
  to see.
- Mean-pooled window vectors of GDELT headlines are noisy and dominated by topic; the
  demeaned vector of a quarter is mostly "which stories happened to be in the news".
- Demeaning uses at least two earlier training events. Early-sample firm means are
  noisy, and the first two events of each firm cannot be neighbours.
- The vote uses a mean, as specified, which is not robust to heavy-tailed residuals.
  A median vote helped on training but still did not beat the base; it was not added to
  avoid a post-hoc model.
- Validation has been used heavily; all numbers above are optimistic development
  diagnostics, and the test period remains sealed.

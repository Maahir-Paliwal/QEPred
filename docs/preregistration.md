# Pre-registration of the one-time V0 holdout test

Written on 2026-12-23, before any forecast was made or scored on the test period. It
applies to the single `--final` run described below. Anything not listed here is
exploratory and is reported as exploratory.

## Status of the evidence so far

- 2024 validation has selected settings, fitted calibrators, been inspected several times
  and motivated data cleaning. It is development evidence only.
- On validation no model beat the featureless "consensus plus training-median surprise"
  reference by more than noise ([experiment](experiment.md), [baselines](baselines.md)).
  A null on the test is the most likely outcome and will be reported as a result.
- The study is preliminary (spec §14): 30 companies, undated Alpha Vantage consensus
  assumed effective at the cutoff, and company disclosures plus GDELT headlines as news.

## Frozen inputs

| Item | Value |
|---|---|
| Archive | `v0-2026-12-22d`, schema `v0.1` |
| Table hashes (sha256) | `snapshot.json` 88f5ce93…, `companies` 5103860b…, `earnings_events` d280820e…, `consensus_snapshots` 4abc9488…, `quarterly_financials` 0c1261a5…, `market_prices` 876f81b7…, `news_articles` cea01b5e…, `news_retrievals` 2f3aa2f9… (full values in the manifest) |
| Code | Git revision `7f757b3` plus this document; no code change after `7f757b3` |
| Lockfile | `uv.lock` sha256 `55ed4e4daeb5659a0bfa50aee26abf05b802c79f8490c5600693d29404fb23cb` |
| Spec | `specs/v0_spec.md` sha256 `30b946ae557e2db1b284525de65d7d27bbcba9386961f841ce7f975c47ca9f39` |
| Encoder | ChronoBERT `02bde7f9…` (2017-12-31), FinBERT `0bc2ac10…`; cache key `5d1663be3eb4c0c8…` |
| Design | `data/designs/v0_final.json`: train from 2019-09-22, validation from 2024-01-01, test 2025-01-01 to 2026-12-21, seed 42, depths [2, 4], 80 rounds, PCA sizes {32, 16, 64}, buffer 5 minutes, consensus age 7 days, every baseline grid at its default |
| Frozen models | `models_sha256` `f5f98c05dbb316e9cf907e8bbbabd3cee4bb75c1f7b479958446b1b2ccdeffbd` |

The development run `artifacts/v0-freeze-2026-12-23` at `7f757b3` produced that model hash,
the same as the earlier archive-d run. Fitting is deterministic. **If the final run's
`selection.json` reports a different `models_sha256`, its holdout results are void** and
the difference is investigated and reported before anything else is read.

Command (run once):

```
uv run --locked --extra encoder python -m qepred data/archive/v0-2026-12-22d \
  data/designs/v0_final.json artifacts/v0-final-2026-12-23 \
  --cache data/embeddings.sqlite --encoder data/models/encoder-v0 --final
uv run --locked python -m qepred.preregistered artifacts/v0-final-2026-12-23/holdout/test
```

## Prior exposure of the test period

No forecast was made or scored on 2025–2026 before this run. Outcome-free data-quality
rules (spec §14) were applied to all years, and their audits list affected test-period
records. During debugging, one HON FY2024 Q4 operating-income value and one 2025 news
headline were printed. No test-period surprise was computed or viewed.

## Models

Every model the runner fits is evaluated: `consensus`, `fundamentals`, `news`, `full`,
`market_control`, `sentiment_volume`, `pooled`, `early`, `late`, `no_early`,
`median_shift`, `mean_shift`, `firm_bias`, `linear_fundamentals`, `linear_full`,
`linear_no_early`, `linear_market_control`, `sentiment_all`, `sentiment_no_early` and
`sentiment_decay`.

## Primary hypotheses

Six tests: three contrasts, each for EPS surprise and revenue surprise. Each is the
paired difference in absolute surprise error, base minus candidate, so positive favours
the candidate.

| # | Base → candidate | Question |
|---|---|---|
| H1 | `fundamentals` → `full` | Does news add to fundamentals and prices? (RQ2, spec key comparison) |
| H2 | `no_early` → `full` | Does early news add to middle and late news? (RQ4, recency) |
| H3 | `median_shift` → `full` | Does the full model beat a constant bias correction? |

This replaces the validation-phase "primary" labels in [baselines §8](baselines.md) and
the comment in `evaluate.COMPARISONS`. P2–P4 become secondary.

## Test and decision rule

[`qepred.preregistered`](../src/qepred/preregistered.py) computes everything below from
the holdout `event_labels.jsonl` and `model_predictions.jsonl`.

- **Uncertainty:** 2,000 company-clustered bootstrap resamples with seed 42, drawn exactly
  as `evaluate.clustered` draws them. The two-sided p-value is
  `min(1, 2 (1 + min(#draws ≤ 0, #draws ≥ 0)) / 2001)`.
- **Multiplicity:** Holm adjustment across the six tests at α = 0.05.
- **Signal** requires all of the following:
  - Holm-adjusted p < 0.05 with a positive mean gain;
  - a positive mean gain in both 2025 and 2026;
  - more than half of the companies improve on average;
  - the mean gain stays positive after removing the 5 events most favourable to the
    candidate.
- A test with Holm-adjusted p < 0.05 and a negative gain is reported as **worse**.
  Everything else is a **null**.
- **Recency is supported** only if H2 is a signal. **News adds value** only if H1 is a
  signal for that target; H3 must also be a signal before claiming signal beyond analyst
  bias.

## Secondary and descriptive results

These are reported without multiplicity correction and labelled exploratory:

- every other pair in `evaluate.COMPARISONS`, including P2–P4 and S1–S11 from the
  baselines plan;
- the paired Brier and pinball comparisons;
- each model's MAE, median error, RMSE, USD MAE, pinball loss, 80% coverage and width,
  Brier, log loss, ROC-AUC and reliability, overall and by year, megacap, sector and
  volatility;
- year- and quarter-clustered intervals, the 1% trimmed gain and the firm breakdowns.

## Expected power

On validation the EPS company-clustered interval had a half-width of about $0.02 with
78 events. With roughly twice as many test events (two years), a true gain of about $0.01 would
still probably be missed. A null therefore means "no detectable effect at this sample
size", not "no effect".

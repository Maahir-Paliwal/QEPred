---
name: leakage-tester
description: Audit financial features, datasets, or evaluation pipelines for information unavailable at prediction time. Use before backtesting or when changing time-sensitive data handling.
---

# Leakage Tester

Audit any financial ML dataset or backtest for information unavailable at prediction time.

## Rules

- Define the prediction timestamp for every observation.
- Require `feature_effective_time <= prediction_time`.
- Check publication time, revision time, filing availability, and market-session timing.
- Detect revised fundamentals, restatements, post-event labels, future-adjusted metadata, improperly normalized features, and preprocessing fitted on future data.
- Check index membership and universe construction for survivorship leakage.
- Fit scaling, PCA, and learned feature selection on training data only.
- Use validation data for hyperparameter selection and probability calibration; never use final-test data for fitting or selection.
- Allow post-cutoff outcomes only as labels, never as inputs to feature construction.
- Treat unverifiable timestamps as suspect.
- Test event-window boundaries explicitly.

## Output

Produce:

- leakage issue
- affected feature/records
- severity
- mechanism
- corrective action
- pass/fail status

Block final backtesting if critical leakage remains.

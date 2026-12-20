# Skill: Leakage Tester

Audit any financial ML dataset or backtest for information unavailable at prediction time.

## Rules
- Define the prediction timestamp for every observation.
- Require `feature_effective_time <= prediction_time`.
- Check publication time, revision time, filing availability, and market-session timing.
- Detect revised fundamentals, restatements, post-event labels, future-adjusted metadata, improperly normalized features, and preprocessing fitted on future data.
- Check index membership and universe construction for survivorship leakage.
- Ensure scaling, PCA, feature selection, calibration, and hyperparameter tuning use training data only.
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

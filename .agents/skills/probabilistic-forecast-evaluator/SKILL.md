---
name: probabilistic-forecast-evaluator
description: Evaluate financial forecast probabilities, quantiles, and prediction intervals. Use when checking calibration and uncertainty quality alongside point accuracy.
---

# Probabilistic Forecast Evaluator

Evaluate uncertainty estimates in financial prediction models.

## Rules

- Separate point accuracy from uncertainty quality.
- Test calibration: predicted probabilities should match empirical frequencies.
- Evaluate prediction-interval coverage and width.
- Use proper scoring rules such as log loss, Brier score, pinball loss, NLL, or CRPS when appropriate.
- Inspect calibration across time, sectors, volatility regimes, and confidence bins.
- Detect overconfident out-of-distribution predictions.
- Do not assume Gaussian errors unless justified empirically.
- Compare probabilistic forecasts against simple empirical/base-rate distributions.

## Output

Report:

- point metrics
- probabilistic metrics
- calibration results
- interval coverage
- confidence-bin performance
- failure regimes
- whether uncertainty estimates are decision-useful

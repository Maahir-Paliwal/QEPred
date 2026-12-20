---
name: financial-experiment-designer
description: Design falsifiable financial forecasting experiments with baselines, temporal splits, ablations, and predefined metrics. Use when planning or changing an experiment.
---

# Financial Hypothesis Experiment Designer

Convert an investment hypothesis into falsifiable experiments.

## Rules

- State the null and alternative hypotheses.
- Define prediction time, target, unit of observation, universe, and holding period when trading is in scope.
- Identify the strongest naive/economic baseline.
- Add features incrementally through ablations.
- Use temporal or walk-forward splits; do not randomly split V0 observations.
- Separate model-selection data from final test data.
- Predefine primary metrics and decision criteria.
- Distinguish prediction quality from trading profitability.
- Include subgroup and robustness tests.
- Prefer the simplest model capable of testing the hypothesis.

## Output

Specify:

- hypothesis
- target
- baseline
- feature groups
- train/validation/test design
- ablations
- primary metrics
- robustness checks
- success/failure criteria

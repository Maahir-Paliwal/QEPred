# Skill: Financial Hypothesis Experiment Designer

Convert an investment hypothesis into falsifiable experiments.

## Rules
- State the null and alternative hypotheses.
- Define prediction time, target, unit of observation, universe, and holding period.
- Identify the strongest naive/economic baseline.
- Add features incrementally through ablations.
- Use temporal or walk-forward splits; avoid random splitting unless clearly justified.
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

---
name: financial-dataset-auditor
description: Assess financial dataset coverage, quality, exclusions, and sample size. Use when deciding whether acquired data supports the planned experiment.
---

# Financial Dataset Auditor

Determine whether a dataset is suitable for testing a financial hypothesis.

## Audit

Check:

- sample count and effective independent observations
- time coverage
- entity coverage
- missingness
- duplicate records
- corporate actions
- ticker/entity mapping
- stale or revised values
- outliers
- class/target imbalance
- timestamp resolution
- data-source changes through time
- survivorship and delisting coverage

Distinguish missing economic information from data-ingestion failure.

Measure coverage by year and entity, not only globally.

Estimate whether sample size supports the proposed model complexity.

## Output

Return:

- dataset summary
- major quality risks
- exclusions
- missingness table
- temporal coverage
- usable sample count
- recommended model-complexity ceiling
- whether the dataset is fit for hypothesis testing

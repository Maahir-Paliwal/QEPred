---
name: financial-data-contracts
description: Define and validate financial record semantics before joining provider data, constructing surprise labels, or changing a data schema.
---

# Financial Data Contracts

Use the [V0 specification](../../../specs/v0_spec.md) for targets and required fields. Establish a contract for each source before combining records or calculating features.

## Workflow

1. Identify records by stable company identifier, security/share class where relevant, fiscal period, and earnings event. Keep ticker mappings effective-dated; do not join on ticker or calendar quarter alone.
2. Define field types, nullability, units/scaling, currency, reporting-period boundaries, and fiscal year/quarter. Distinguish quarterly from year-to-date values and document any conversion.
3. Match consensus and actuals on accounting basis: reported/GAAP versus adjusted EPS, basic versus diluted shares, currency, and split treatment. Require documented compatibility; flag incompatible or unknown bases rather than silently substituting.
4. Keep publication/effective, revision, and retrieval timestamps distinct, with explicit time zones. Preserve original releases and restatements separately; select the version available at the prediction cutoff for features. Later outcomes belong only in labels.
5. Specify keys and join cardinality; detect duplicate snapshots, ambiguous event matches, and row multiplication. Preserve source identifiers and provenance through normalization.
6. Define handling for missing/stale values, ingestion failures, invalid units, and zero/invalid revenue denominators. Use explicit quality flags and exclusion reasons instead of fabricated zeros or silent record loss.
7. Verify conversions and joins with small offline fixtures covering fiscal-period mismatch, accounting-basis mismatch, split changes, restatements, and missing data when implementing the contract.

## Output

Provide the field contract, matching/conversion rules, availability rules, quality checks, and unresolved incompatibilities. Report affected record counts when data is available. State which records can safely support features and surprise labels.

---
name: reproducible-experiment-runner
description: Execute or reproduce a financial forecasting experiment with versioned inputs, saved preprocessing and model artifacts, and an untouched final test set.
---

# Reproducible Experiment Runner

Follow the [V0 specification](../../../specs/v0_spec.md) and the agreed experiment design. This workflow records and executes that design; it does not expand its scope.

## Workflow

1. Save a run manifest with the Git revision and any uncommitted changes, specification version, resolved configuration, dependency lockfile/version, Python version, and random seeds. Record nondeterministic operations and practical reproduction limits.
2. Identify immutable input snapshots, provider/source versions, retrieval/effective times, the fixed company universe, feature/label schema versions, and exclusion policy. Record snapshot identifiers or content checksums; do not rely on a mutable latest-data path.
3. Record exact chronological split boundaries and event membership. Fit learned transformations on training data only; select hyperparameters and calibrate probabilities using validation data. Freeze choices before evaluating the final test; record any prior test exposure.
4. Reuse cached raw inputs and embeddings when compatible. Include text preprocessing and encoder versions in embedding-cache identity. Do not silently refresh a snapshot, overwrite an earlier run, or substitute missing inputs during reproduction.
5. Save fitted preprocessing, model and calibration artifacts, selected hyperparameters, feature ordering, predictions keyed by earnings event, metrics by split/model/subgroup, and data-quality/exclusion counts.
6. Record the command and artifact locations needed to repeat the run. Keep credentials out of manifests, logs, and committed files. Follow provider access and licensing limits for any stored or shared data.
7. When reproducing an existing run, compare inputs, predictions, and metrics using a stated tolerance. Explain discrepancies rather than selecting a more favorable run or retuning on the final test.

## Output

Return the run identifier, manifest/artifact locations, reproduction command, checks performed, metrics, and known limitations. Distinguish a completed evaluation from a run blocked by missing data or unresolved leakage; do not fabricate results.

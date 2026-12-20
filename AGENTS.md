# Development Guidelines

- All development code must be written in Python.
- Do not introduce JavaScript, TypeScript, or other implementation languages unless explicitly requested.
- Prefer standard Python project tooling and conventions.

# Specification and Implementation

- Treat `specs/v0_spec.md` as the source of truth for V0 requirements.
- Flag contradictions explicitly; do not silently change scope or research criteria.
- Prefer small functions and simple modules over speculative abstractions.
- Separate provider access, data validation, feature generation, and modeling.
- Type public interfaces and data contracts, especially provider inputs/outputs.
- Avoid unrelated refactors and unnecessary dependencies.

# Correctness and Verification

- Test changed behavior and important failure cases with small offline fixtures or fake providers.
- Prioritize timestamp boundaries, financial units/accounting basis, missingness, and forecast reconstruction.
- Fit learned transformations on training data only; use validation for model selection and calibration; keep the final test untouched.
- Never silently drop records, fabricate missing values, or swallow provider errors; retain quality flags and exclusion reasons.
- Report checks run, their results, and any checks that could not run. Do not describe an empty test suite as passing.

# Reproducibility and Data

- Record input snapshot/schema versions, configuration, seeds, split boundaries, and model/preprocessing versions for experiments.
- Preserve raw-source provenance and point-in-time availability through transformations.
- Keep credentials, provider datasets, caches, and generated experiment artifacts out of Git.

# Skills

- Load only the relevant workflows from `.agents/skills/`; do not read every skill for routine development.
- Use `financial-data-contracts` for source semantics and joins, `leakage-tester` for time-sensitive pipeline changes, and `reproducible-experiment-runner` when running experiments.
- Apply `backtest-skeptic` only when trading or profitability is in scope; V0 forecasting success does not require trading results.

# Python Tooling

- Use uv and the Python version in `.python-version`; run `uv sync --locked` to set up the environment.
- Manage dependencies in `pyproject.toml` with uv and commit `uv.lock`; verify with `uv lock --check`.
- After Python changes, run `uv run --locked ruff check .` and `uv run --locked ruff format --check .`.
- Put implementation in `src/qepred/` and offline tests in `tests/`. Once present, run `uv run --locked mypy src/qepred` and `uv run --locked pytest`, respectively.
- Until source/tests exist, report those checks as unavailable; do not add placeholder code or suppress pytest's no-tests exit code.
- Keep small non-sensitive fixtures in `tests/fixtures/`; local datasets belong in `data/` and generated experiment artifacts in `artifacts/`.

# Commit Cadence

Make one commit per focused section of work.

Each commit should:
- represent one coherent change;
- be small enough to review independently;
- avoid bundling unrelated edits;
- use a clear commit message describing that section.

Do not wait to combine several completed sections into one large commit.

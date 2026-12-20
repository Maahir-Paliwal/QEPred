# QEPred

Probabilistic quarterly EPS and revenue surprise forecasting relative to analyst
consensus. The [V0 specification](specs/v0_spec.md) defines the experiment;
[AGENTS.md](AGENTS.md) defines development conventions.

The repository currently contains the specification, agent skills, and development
tooling. Forecasting code and tests have not been implemented yet.

## Development

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run:

```sh
uv sync --locked
```

uv uses Python 3.12 from `.python-version` and installs the locked development tools
into `.venv`. Manage dependencies with uv and commit changes to both `pyproject.toml`
and `uv.lock`. There are no forecasting runtime dependencies yet; packaging is
disabled until the implementation is added under `src/qepred/`.

| Check | Command | When to run |
|---|---|---|
| Lockfile consistency | `uv lock --check` | After dependency/configuration changes |
| Lint | `uv run --locked ruff check .` | After Python changes |
| Formatting | `uv run --locked ruff format --check .` | After Python changes |
| Tests | `uv run --locked pytest` | Once tests exist under `tests/` |
| Types | `uv run --locked mypy src/qepred` | Once implementation exists under `src/qepred/` |

Keep routine tests offline with fixtures or fake providers. pytest returns exit
code 5 when no tests are collected; that is not a passing test suite. Type checking
requires source files. Do not add placeholder code or tests just to make checks pass.

Store local provider datasets under `data/` and generated runs/models under
`artifacts/`; both are ignored by Git. Keep credentials out of committed files.
Small, non-sensitive test fixtures may be committed under `tests/fixtures/`.

## Agent skills

Skills live in `.agents/skills/`, each with a `SKILL.md` entrypoint. Invoke one by
name, for example `$leakage-tester`, or let Codex select the relevant workflow.

| Skill | Purpose |
|---|---|
| [financial-data-researcher](.agents/skills/financial-data-researcher/SKILL.md) | Compare providers and historical availability |
| [financial-data-contracts](.agents/skills/financial-data-contracts/SKILL.md) | Define compatible units, accounting bases, periods, and joins |
| [leakage-tester](.agents/skills/leakage-tester/SKILL.md) | Audit point-in-time correctness and split handling |
| [financial-dataset-auditor](.agents/skills/financial-dataset-auditor/SKILL.md) | Assess coverage, quality, and usable sample size |
| [financial-experiment-designer](.agents/skills/financial-experiment-designer/SKILL.md) | Define baselines, splits, ablations, and criteria |
| [reproducible-experiment-runner](.agents/skills/reproducible-experiment-runner/SKILL.md) | Record inputs, configuration, artifacts, and reproduction steps |
| [probabilistic-forecast-evaluator](.agents/skills/probabilistic-forecast-evaluator/SKILL.md) | Evaluate calibration, probabilities, and intervals |
| [backtest-skeptic](.agents/skills/backtest-skeptic/SKILL.md) | Evaluate trading feasibility when trading is in scope |

# QEPred

Probabilistic quarterly EPS and revenue surprise forecasting relative to analyst
consensus. The [V0 specification](specs/v0_spec.md) defines the experiment;
[AGENTS.md](AGENTS.md) defines development conventions.

The Python pipeline imports an offline point-in-time archive, builds one observation
per issuer and fiscal quarter, and evaluates separate EPS and revenue forecasts.
It uses XGBoost quantiles, calibrated beat probabilities and a consensus baseline.
[Archive format and checks](docs/archive.md) · [Free consensus collection](docs/collection.md) · [Experiment design and outputs](docs/experiment.md)

## Run a synthetic example

Use Python 3.12 via uv from the repository root. On macOS install the OpenMP
runtime with `brew install libomp` if XGBoost cannot load it.

```sh
uv sync --locked
uv run --locked python -m tests.fixtures.synthetic data/example
uv run --locked python -m qepred data/example tests/fixtures/demo.json artifacts/example --final
```

Open **`artifacts/example/holdout/test/report.md`**. The six fictional companies,
random embeddings and artificial outcomes exercise the pipeline. These numbers
cannot answer the research questions.

## Work with an archive

Start with the [normalized input contract](docs/archive.md). Copy
[`tests/fixtures/demo.json`](tests/fixtures/demo.json) to `data/design.json`,
then set the dates, exposure history, training settings and preliminary status
for your snapshot. Use a new output directory for each run.

```sh
uv run --locked python -m qepred data/snapshot data/design.json artifacts/development
```

The default run stops after validation. Review `audit.json`, `exclusion_audit.jsonl`,
`selection.json` and `validation/report.md`. Reserve `--final` for the frozen
experiment. With this flag the runner fits all candidates, freezes the selected models
and then evaluates the holdout. A normalized export with dated vintages is required.
No data subscription, pretrained weights or live-provider credentials are bundled.

## Development

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run:

```sh
uv sync --locked
```

uv uses Python 3.12 from `.python-version` and installs the locked development tools
into `.venv`. Manage dependencies with uv and commit changes to both `pyproject.toml`
and `uv.lock`. For local ONNX models install the optional encoder dependencies with
`uv sync --locked --extra encoder` and pass `--extra encoder` to `uv run`.

| Check | Command | When to run |
|---|---|---|
| Lockfile consistency | `uv lock --check` | After dependency/configuration changes |
| Lint | `uv run --locked ruff check .` | After Python changes |
| Formatting | `uv run --locked ruff format --check .` | After Python changes |
| Tests | `uv run --locked pytest` | After Python changes |
| Types | `uv run --locked mypy src/qepred` | After Python changes |

Tests use offline fixtures. Run `uv run --locked --extra encoder pytest` to include
the optional ONNX test. The default environment skips it when the extra is absent.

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

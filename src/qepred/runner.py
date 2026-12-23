"""Freeze the full experiment before transforming or scoring any holdout events."""

import pickle
import shlex
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import median

from .analogues import fit_analogues
from .archive import Archive
from .artifacts import lines, manifest, predictions, save_cohort, save_features, write
from .baselines import Reference, describe, fit_baselines, imputations
from .contracts import Key
from .dataset import Design, Observation, build
from .encoding import Encoder, checksum
from .evaluate import (
    Report,
    Results,
    comparisons,
    importance,
    plot_reliability,
    probabilistic,
    score,
    summary,
    volatility,
)
from .extract import ExtractCache, open_cache
from .extract import attach as attach_signals
from .extract_models import fit_extract_models
from .financials import TARGETS, Target
from .llmforecast import fit_language_models
from .llmprompt import ScoreCache
from .llmprompt import attach as attach_forecasts
from .matrix import MODELS
from .models import Baseline, Model, baseline, fit, outcomes
from .return_projection import StageOne, fit_projection_models, news_starts, stage_one
from .supervised import fit_supervised


@dataclass
class Experiment:
    reference: dict[Target, Baseline]
    models: dict[str, dict[Target, Model]]
    baselines: dict[str, dict[Target, Reference]]
    volatility_median: float | None


def freeze(
    folder: Path,
    train: list[Observation],
    valid: list[Observation],
    config: Design,
    projection: tuple[StageOne, dict[Key, datetime]] | None = None,
    *,
    language: bool = False,
    extract: bool = False,
) -> Experiment:
    reference = {t: baseline(outcomes(train, t)) for t in TARGETS}
    models = {name: fit(name, train, valid, config) for name in MODELS}
    baselines = fit_baselines(train, valid, config)
    baselines.update(fit_supervised(train, valid, config))
    if projection is not None:
        stage, starts = projection
        baselines |= fit_projection_models(stage, train, valid, config, starts)
    for name, pair in fit_analogues(train, valid, config, baselines["firm_bias"]).items():
        baselines[name] = {**pair}
    if language:
        # Zero-shot language-model scores already attached to the rows (`llmprompt`).
        for name, scored in fit_language_models(train, valid, config).items():
            baselines[name] = {**scored}
    if extract:
        # Language-model signal shares already attached to the rows (`extract`).
        for name, signals in fit_extract_models(train, valid, config).items():
            baselines[name] = {**signals}
    vols = [v for r in train if (v := volatility(r)) is not None]
    fitted = Experiment(reference, models, baselines, median(vols) if vols else None)
    with (folder / "models.pkl").open("xb") as stream:
        pickle.dump(fitted, stream)
    write(
        folder / "selection.json",
        {
            "models_sha256": checksum(folder / "models.pkl"),
            "volatility_median": fitted.volatility_median,
            "models": {
                name: {
                    t: dict(
                        dimension=m.dimension,
                        depth=m.depth,
                        features=m.features,
                        groups=m.groups,
                        calibration=m.calibration.method,
                        trials=m.trials,
                    )
                    for t, m in pair.items()
                }
                for name, pair in models.items()
            },
            "baselines": {
                name: {t: describe(m, config) for t, m in pair.items()}
                for name, pair in baselines.items()
            },
        },
    )
    return fitted


def evaluate(path: Path, fitted: Experiment, rows: list[Observation], config: Design) -> None:
    seed = config.seed
    results: Results = {
        "consensus": {t: ref.forecast(len(rows)) for t, ref in fitted.reference.items()}
    }
    contributions: Report = {}
    for name, pair in fitted.models.items():
        results[name] = {}
        for t, model in pair.items():
            x = model.inputs(rows)
            results[name][t] = model.forecast(x)
            contributions[f"{name}/{t}"] = importance(model, x, outcomes(rows, t), seed)
    for name, references in fitted.baselines.items():
        results[name] = {t: model.predict(rows) for t, model in references.items()}
    lines(path / "model_predictions.jsonl", predictions(rows, results))
    scores = score(rows, results, fitted.volatility_median)
    write(path / "metrics.json", scores)
    (path / "report.md").write_text(summary(scores, config.preliminary, path.name == "validation"))
    write(path / "importance.json", contributions)
    write(path / "comparisons.json", comparisons(rows, results, seed))
    write(path / "probabilistic_comparisons.json", probabilistic(rows, results, seed))
    write(path / "baseline_imputation.json", imputations(fitted.baselines, rows))
    write(
        path / "quantile_crossings.json",
        {name: {t: f.crossings for t, f in pair.items()} for name, pair in results.items()},
    )
    plot_reliability(rows, results, path / "reliability.png")


def run(
    archive: Path,
    design: Path,
    output: Path,
    *,
    encoder_path: Path | None = None,
    cache: Path = Path("data/embeddings.sqlite"),
    final: bool = False,
    forecast_cache: Path | None = None,
    extract_cache: Path | None = None,
) -> None:
    config = Design.model_validate_json(design.read_bytes())
    db = Archive(archive)
    signals: ExtractCache | None = open_cache(extract_cache) if extract_cache else None
    output.mkdir(parents=True, exist_ok=False)
    cache.parent.mkdir(parents=True, exist_ok=True)
    args = ["uv", "run", "--locked"]
    with closing(sqlite3.connect(cache)) as conn:
        encoder = Encoder(encoder_path or archive, conn)
        if not encoder.precomputed:
            args += ["--extra", "encoder"]
        args += [
            "python",
            "-m",
            "qepred",
            str(archive),
            str(design),
            str(output) + "-repeat",
            "--cache",
            str(cache),
        ]
        if encoder_path:
            args += ["--encoder", str(encoder_path)]
        if forecast_cache:
            args += ["--forecast-cache", str(forecast_cache)]
        if final:
            args.append("--final")
        if forecast_cache and not forecast_cache.is_file():
            raise FileNotFoundError(f"forecast cache {forecast_cache} does not exist")
        forecasts = ScoreCache(forecast_cache) if forecast_cache else None
        if signals:
            args += ["--extract-cache", str(signals.path)]
        extra = ((forecasts.model,) if forecasts else ()) + ((signals.model,) if signals else ())
        info = manifest(db, encoder, config, shlex.join(args), final)
        if forecasts:
            assert forecast_cache is not None
            info["forecast_cache"] = forecasts.summary() | {"sha256": checksum(forecast_cache)}
        if signals:
            info["extract"] = signals.manifest() | {"method": signals.description}
        if extra:
            info["text_models_training_data_end"] = max(
                [encoder.info.training_data_end, *(m.training_data_end for m in extra)]
            ).isoformat()
        write(output / "manifest.json", info)
        data = build(db, encoder, config, models=extra)
        save_cohort(output, data)
        train, valid = data.rows["train"], data.rows["validation"]
        if forecasts:
            attach_forecasts(db, encoder, train + valid, forecasts)
        if signals:
            attach_signals(db, train + valid, signals, encoder.info, config)
        # The article-return projection reads only pre-validation articles and prices.
        projection = (stage_one(db, encoder, config), news_starts(db, train))
        fitted = freeze(
            output,
            train,
            valid,
            config,
            projection,
            language=forecasts is not None,
            extract=signals is not None,
        )
        full = fitted.models["full"]["eps"]
        for split, rows in data.rows.items():
            save_features(output / split, rows, full)
        evaluate(output / "validation", fitted, valid, config)
        if final:
            # Only start holdout feature construction after all models are frozen.
            holdout = build(db, encoder, config, holdout=True, models=extra)
            folder = output / "holdout"
            folder.mkdir()
            save_cohort(folder, holdout)
            test = holdout.rows["test"]
            if forecasts:
                attach_forecasts(db, encoder, test, forecasts)
            if signals:
                attach_signals(db, test, signals, encoder.info, config)
            save_features(folder / "test", test, full)
            evaluate(folder / "test", fitted, test, config)
    write(
        output / "completed.json",
        {str(p.relative_to(output)): checksum(p) for p in sorted(output.rglob("*")) if p.is_file()},
    )

"""Run provenance, quality audit and stable event-keyed exports."""

import json
import platform
import subprocess
from collections import Counter
from collections.abc import Iterable, Iterator
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .archive import Archive
from .dataset import Dataset, Design, Observation
from .encoding import Encoder, checksum
from .evaluate import Report, Results
from .financials import TARGETS, reconstruct
from .matrix import transform
from .models import Model, outcomes


def serialize(value: object) -> str:
    if isinstance(value, datetime):
        return value.isoformat()
    raise TypeError(type(value).__name__)


def write(path: Path, value: object) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, default=serialize, allow_nan=False)
        stream.write("\n")


def lines(path: Path, records: Iterable[object]) -> None:
    with path.open("x") as stream:
        for item in records:
            print(json.dumps(item, default=serialize, allow_nan=False), file=stream)


def manifest(db: Archive, encoder: Encoder, config: Design, command: str, final: bool) -> Report:
    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], text=True).strip()

    return dict(
        revision=git("rev-parse", "HEAD"),
        changes=git("status", "--short"),
        code={str(p): checksum(p) for p in sorted(Path("src/qepred").glob("*.py"))},
        spec_sha256=checksum(Path("specs/v0_spec.md")),
        lock_sha256=checksum(Path("uv.lock")),
        python=platform.python_version(),
        platform=platform.platform(),
        versions={
            d: version(d)
            for d in (
                "qepred",
                "numpy",
                "scikit-learn",
                "xgboost",
                "exchange-calendars",
                "pydantic",
                "matplotlib",
            )
        },
        config=config.model_dump(mode="json"),
        command=command,
        final_requested=final,
        snapshot=db.info.model_dump(),
        inputs=db.hashes,
        counts=db.counts,
        universe=[c.model_dump(mode="json") for c in db.companies.values()],
        encoder=encoder.info.model_dump(mode="json"),
        encoder_files=encoder.versions,
        text_models_training_data_end=encoder.info.training_data_end.isoformat(),
        cache_key=encoder.identity,
        feature_schema="v0.1",
        label_schema="v0.1",
        exclusion_policy="v0.1-first-failure",
        limits="Floating point results can vary with BLAS, CPU and library builds. Validation includes calibration and model selection.",
    )


def audit(rows: list[Observation]) -> Report:
    if not rows:
        return {"n": 0}
    targets = {}
    for t in TARGETS:
        y = outcomes(rows, t)
        targets[t] = dict(
            beat_rate=float(np.mean(y > 0)),
            ties=int((y == 0).sum()),
            min=float(y.min()),
            max=float(y.max()),
            p01_p99=np.quantile(y, [0.01, 0.99]).tolist(),
        )
    values = [
        {**{k: v for g in r.groups.values() for k, v in g.items()}, **r.news["all"].values}
        for r in rows
    ]
    return dict(
        n=len(rows),
        first=rows[0].at,
        last=rows[-1].at,
        by_year=Counter(r.at.year for r in rows),
        by_company=Counter(r.company.company for r in rows),
        distinct_cutoffs=len({r.at for r in rows}),
        megacaps=sum(r.company.megacap for r in rows),
        targets=targets,
        flags=Counter(flag for r in rows for flag in r.evidence.flags),
        missing={k: sum(v[k] is None for v in values) for k in values[0]},
        sources_by_year=Counter(
            f"{r.at.year}/{group}/{source}"
            for r in rows
            for group, items in r.evidence.sources.items()
            for source, _, _ in items
        ),
    )


def save_cohort(folder: Path, data: Dataset) -> None:
    lines(folder / "exclusion_audit.jsonl", data.exclusions)
    write(
        folder / "audit.json",
        dict(
            splits={k: audit(rows) for k, rows in data.rows.items()},
            exclusions=Counter(str(d["reason"]) for d in data.exclusions),
            excluded_by_company=Counter(str(d["company"]) for d in data.exclusions),
        ),
    )
    for name, rows in data.rows.items():
        path = folder / name
        path.mkdir()
        lines(
            path / "event_labels.jsonl",
            (
                {
                    **r.identity(),
                    "actual_eps": r.event.eps,
                    "actual_revenue": r.event.revenue,
                    "available": r.event.effective_timestamp,
                    "source": r.event.source,
                    "source_id": r.event.source_id,
                    "surprises": r.y,
                    "beat": {k: int(y > 0) for k, y in r.y.items()},
                }
                for r in rows
            ),
        )
        if not rows:
            raise ValueError(f"no eligible {name} observations, see {folder}/audit.json")


def save_features(path: Path, rows: list[Observation], model: Model) -> None:
    # Export the full available training basis. Each selected model records its own subset.
    design = transform(rows, "full", model.pca)
    lines(
        path / "event_features.jsonl",
        (
            {
                **r.identity(),
                "flags": r.evidence.flags,
                "sources": r.evidence.sources,
                "syndication_count": r.syndication,
                "values": {
                    k: None if np.isnan(v) else float(v)
                    for k, v in zip(design.names, x, strict=True)
                },
            }
            for r, x in zip(rows, design.x, strict=True)
        ),
    )


def predictions(rows: list[Observation], results: Results) -> Iterator[Report]:
    for i, r in enumerate(rows):
        for name, pair in results.items():
            item: Report = {**r.identity(), "model": name, "flags": r.evidence.flags}
            for target in TARGETS:
                f = pair[target]
                c = r.consensus(target)
                item[f"consensus_{target}"] = c
                item[f"predicted_{target}"] = reconstruct(target, c, float(f.point[i]))
                item[f"{target}_surprise"] = float(f.point[i])
                item[f"{target}_q10"] = float(f.low[i])
                item[f"{target}_q50"] = float(f.median[i])
                item[f"{target}_q90"] = float(f.high[i])
                item[f"{target}_beat_probability"] = float(f.probability[i])
            yield item

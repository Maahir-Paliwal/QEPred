import hashlib
import sqlite3
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

import pytest

from qepred import llmprompt
from qepred.archive import Archive
from qepred.dataset import build
from qepred.encoding import Encoder, Encodings, ModelInfo
from qepred.financials import Policy
from qepred.llmprompt import (
    DESIGNS,
    MAX_HEADLINES,
    NEWS_CHARACTERS,
    OWN_SLOTS,
    VARIANTS,
    VERBALISERS,
    Context,
    Headline,
    Request,
    ScoreCache,
    attach,
    context_from_event,
    context_from_row,
    key,
    prefix,
    requests,
    scores,
    select,
)
from qepred.llmscore import precompute
from tests.fixtures.synthetic import generate
from tests.test_dataset import design

FAKE = ModelInfo(
    model="fake-lm",
    revision="fixture",
    license="fictional",
    training_data_end=datetime(2015, 6, 1, tzinfo=UTC),
    released_at=None,
)
START = datetime(2020, 1, 1, tzinfo=UTC)


def headline(day: int, own: bool = False, syndication: int = 1, size: int = 20) -> Headline:
    return Headline(
        START + timedelta(days=day),
        "x" * size,
        "company release" if own else None,
        syndication,
        f"s/{day}",
    )


class FakeScorer:
    """Deterministic pseudo log-likelihoods from a hash of the scored text."""

    description = {"device": "none", "dtype": "none", "method": "hash"}

    def score(
        self, prefix: str, stems: Sequence[tuple[str, Sequence[str]]]
    ) -> list[list[tuple[float, int]]]:
        def value(text: str) -> float:
            return -(int(hashlib.sha256(text.encode()).hexdigest()[:6], 16) % 1000) / 100

        return [
            [(value(prefix + stem + c), len(c.split())) for c in continuations]
            for stem, continuations in stems
        ]


def context(news: tuple[Headline, ...] = ()) -> Context:
    return Context("AAPL", 2020, 1, START, 1.25, 5.5e10, 0.04, -0.012, {v: news for v in VARIANTS})


def test_selection_rule_and_time_order():
    own = [headline(d, own=True) for d in range(12)]
    gdelt = [headline(20 + d, syndication=d) for d in range(30)]
    chosen = select(own + gdelt)
    assert len(chosen) == MAX_HEADLINES
    assert sum(h.label is not None for h in chosen) == OWN_SLOTS
    # The latest company items and the most syndicated stories are kept.
    assert {h.published.day for h in chosen if h.label} == {
        (START + timedelta(d)).day for d in range(4, 12)
    }
    assert min(h.syndication for h in chosen if h.label is None) == 30 - (MAX_HEADLINES - OWN_SLOTS)
    assert [h.published for h in chosen] == sorted(h.published for h in chosen)


def test_selection_respects_character_budget():
    long = [headline(d, syndication=100 - d, size=140) for d in range(40)]
    chosen = select(long)
    assert sum(len(llmprompt.line(h)) + 1 for h in chosen) <= NEWS_CHARACTERS
    assert len(chosen) < MAX_HEADLINES


def test_prefix_variants_and_wording():
    news = (headline(1), headline(2, own=True))
    c = Context(
        "AAPL",
        2020,
        1,
        START,
        -0.05,
        8.0e8,
        0.0,
        -0.012,
        {"full": news, "no_news": (), "no_early": news[1:]},
    )
    full, none, late = (prefix(c, v) for v in VARIANTS)
    assert "Apple (AAPL)" in full and "-$0.05 per share" in full and "$800 million" in full
    assert "matched the consensus earnings estimate," in full
    assert "1.2% below the consensus estimate" in full
    assert "Recent news" in full and "Recent news" not in none
    assert full.startswith(none)  # the ablation removes only the headlines
    assert full.count("\n- ") == 2 and late.count("\n- ") == 1
    assert "(company release)" in late
    empty = Context(**{**c.__dict__, "headlines": {v: () for v in VARIANTS}})
    assert "- (no news)" in prefix(empty, "full")


def test_requests_cover_every_pair_and_digest_tracks_text():
    items = list(requests(context()))
    pairs = sum(len(VERBALISERS[d][t]) for d in DESIGNS for t in ("eps", "revenue"))
    assert len(items) == len(VARIANTS) * pairs
    r = items[0][4]
    assert Request(r.prefix + " ", r.stem, r.continuation).digest != r.digest
    assert Request(r.prefix, r.stem, r.continuation + ".").digest != r.digest


def test_missing_cache_entry_fails_loudly(tmp_path):
    cache = ScoreCache(tmp_path / "scores.sqlite", FAKE)
    with pytest.raises(KeyError, match="no cached log-likelihood"):
        scores(context(), cache)


def test_scores_average_pairs(tmp_path):
    cache = ScoreCache(tmp_path / "scores.sqlite", FAKE)
    for *_, good, bad in requests(context()):
        cache.save(good.digest, -1.0, 2)
        cache.save(bad.digest, -1.5, 2)
    values = scores(context(), cache)
    assert values[key("full", "report", "eps")] == pytest.approx(0.5)
    assert values[key("no_news", "headline", "revenue", 2)] == pytest.approx(0.5)
    # Another model revision or prompt version does not see these entries.
    other = ScoreCache(tmp_path / "scores.sqlite", FAKE.model_copy(update={"revision": "x"}))
    with pytest.raises(KeyError):
        scores(context(), other)


@pytest.fixture
def archive(tmp_path):
    folder = tmp_path / "archive"
    generate(folder, 2, 12)
    return folder


def test_contexts_are_point_in_time_and_match_events(archive):
    db = Archive(archive)
    encoder = Encoder(archive, sqlite3.connect(":memory:"))
    config = design()
    rows = build(db, encoder, config).rows
    policy = Policy(config.buffer_minutes, config.max_consensus_age_days)
    for row in rows["train"] + rows["validation"]:
        c = context_from_row(db, encoder, row)
        previous = llmprompt.previous_release(db, row.event)
        for variant in VARIANTS:
            for h in c.headlines[variant]:
                assert previous <= h.published <= row.at
        # The event path, which never reads the label, builds the same prompt.
        hidden = row.event.model_copy(update={"eps": None, "revenue": None})
        assert context_from_event(db, encoder, hidden, policy) == c
        assert all(
            h.published >= previous + (row.at - previous) / 3 for h in c.headlines["no_early"]
        )
        assert c.headlines["no_news"] == ()


def test_articles_after_cutoff_are_not_shown(archive):
    db = Archive(archive)
    encoder = Encoder(archive, sqlite3.connect(":memory:"))
    row = build(db, encoder, design()).rows["train"][-1]
    late = db.articles[row.event.company][-1].model_copy(
        update={
            "published": row.at + timedelta(seconds=1),
            "effective_timestamp": row.at + timedelta(seconds=1),
            "source_id": "late",
            "headline": "Story published after the cutoff",
        }
    )
    db.articles[row.event.company].append(late)
    c = context_from_row(db, encoder, row)
    assert all("after the cutoff" not in h.text for h in c.headlines["full"])


def test_precompute_then_attach(archive, tmp_path):
    db = Archive(archive)
    encoder = Encoder(archive, sqlite3.connect(":memory:"))
    config = design()
    cache = ScoreCache(tmp_path / "scores.sqlite", FAKE)
    scorer = FakeScorer()
    counts = precompute(db, encoder, config, cache, scorer, log=lambda _: None)
    assert counts["scored events"] > 0
    assert precompute(db, encoder, config, cache, scorer, log=lambda _: None)["scored events"] == 0
    other = FakeScorer()
    other.description = {**scorer.description, "dtype": "float32"}
    with pytest.raises(ValueError, match="not"):
        precompute(db, encoder, config, cache, other, log=lambda _: None)
    assert cache.summary()["scorer"] == scorer.description
    data = build(db, encoder, config, models=(FAKE,))
    rows = data.rows["train"] + data.rows["validation"]
    attach(db, encoder, rows, cache)
    assert all(key("full", "report", "eps") in r.forecasts for r in rows)
    # A prompt that changes after precompute has no cached entry.
    rows[0].groups["consensus"]["consensus_eps"] = 123.0
    with pytest.raises(KeyError):
        attach(db, encoder, rows[:1], cache)


def test_language_model_gate(archive, tmp_path):
    db = Archive(archive)
    encoder = Encoder(archive, sqlite3.connect(":memory:"))
    config = design()
    late = FAKE.model_copy(update={"training_data_end": datetime(2017, 9, 1, tzinfo=UTC)})
    data = build(db, encoder, config, models=(late,))
    assert all(r.at > late.training_data_end for r in data.rows["train"])
    reasons = Counter(e["reason"] for e in data.exclusions)
    assert reasons["text model training data does not end before cutoff"] > 0
    cache = ScoreCache(tmp_path / "scores.sqlite", late)
    early = build(db, encoder, config).rows["train"][0]
    with pytest.raises(ValueError, match="not available"):
        attach(db, encoder, [early], cache)


def test_prompt_boundaries_keep_token_prefixes():
    """GPT-2 merges newline runs, so prefixes end in one newline and stems start with text."""
    for variant in VARIANTS:
        text = prefix(context((headline(1),)), variant)
        assert text.endswith("\n") and not text.endswith("\n\n")
    for stems in llmprompt.STEMS.values():
        assert all(s[0].isalpha() for s in stems.values())
    for pairs in VERBALISERS.values():
        assert all(c.startswith(" ") and c[1].isalpha() for p in pairs.values() for c in sum(p, ()))


def test_text_only_clustering_matches_embeddings(archive):
    db = Archive(archive)
    encoder = Encoder(archive, sqlite3.connect(":memory:"))
    articles = db.articles[next(iter(db.companies))]
    stories = llmprompt.headlines(articles, Encodings(encoder, articles))
    assert llmprompt.headlines(articles, llmprompt.clustering(encoder, articles)) == stories
    calibrated = encoder.info.model_copy(update={"duplicate_threshold": 0.9})
    with pytest.raises(ValueError):
        llmprompt.TextOnly(calibrated)

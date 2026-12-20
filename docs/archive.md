# Import an archive

The importer reads a directory of immutable UTF-8 files. Generate a working example
with `uv run --locked python -m tests.fixtures.synthetic data/example`.
[contracts.py](../src/qepred/contracts.py) defines the strict row types and
[archive.py](../src/qepred/archive.py) indexes the tables. Extra fields, nonfinite
numbers, malformed rows, ambiguous keys, duplicate source vintages and orphan
consensus rows stop the run. Keep raw files, the normalized export and any symbol
mapping history under `data/`. Never include keys or sensitive request URLs in metadata.

## Snapshot and identifiers

Supply `snapshot.json` with the following fields. Replace the example values with
the actual source versions, sampling frame and limitations.

```json
{
  "schema_version": "v0.1",
  "snapshot_id": "example-1",
  "providers": {"wire": "export-1", "fundamentals": "export-2"},
  "universe_method": "Describe eligibility rules and their as-of date",
  "survivorship_notes": "Describe coverage of delistings, mergers and ticker changes",
  "benchmark": "security-id-for-SPY"
}
```

Include all seven `.jsonl` source files, even when empty. Each line is one JSON
object with these fields plus its table-specific fields.

| Common field | Meaning |
|---|---|
| `company` | Stable identifier for an issuer and its selected common share class. Use one security per issuer. Resolve historical ticker aliases upstream using validity dates. |
| `source`, `source_id` | Provider key in `providers` and stable provider record identifier. Retain the identifier on revisions. |
| `effective_timestamp` | First verified time this exact version, including metadata, could be used. For outcomes this is the original actual's availability. |
| `retrieval_timestamp` | Archive capture time at or after availability. A later capture requires independent evidence of the historical vintage. |

All timestamps use ISO 8601 with a UTC offset or Z. Dates use YYYY-MM-DD.
Preserve each revision as a separate row with its effective time. The importer
selects the latest eligible vintage and rejects ties. Source identity includes
table, company, source, source ID and vintage. Explicitly supply JSON null for
unknown nullable fields. Never convert missing data to zero.

## Tables and units

`companies.jsonl` fixes the universe with `ticker` (display only), `sector` (string)
and `megacap` (boolean), one record per company effective by training start.
Use a historical eligibility screen for size, analyst and news coverage,
consistent quarterly reporting and liquid US common stock. Document exclusions
and the megacap rule before evaluation. The software cannot detect backfilled
universe membership or authenticate provider timestamps.

The three quarterly tables share integer `fiscal_year`, integer `fiscal_quarter`
(1–4), inclusive `period_start` and `period_end`, numeric or null `eps` and
`revenue`, and a `basis` object. Use USD per share for EPS, whole USD for money
and actual shares for share counts. Example basis follows.

```json
{"currency":"USD","unit":"ones","duration":"quarter","eps_basis":"GAAP","shares":"diluted","revenue_basis":"GAAP","split_basis":"issuer-A-pre-split"}
```

Both basis fields accept GAAP or adjusted. Shares may be basic or diluted.
Ensure adjustment methodologies match across sources. Use a documented identifier
for the split vintage. The pipeline requires matching basis fields and fiscal periods.
Normalize units and standalone quarters upstream, with provenance. Only subtract
cumulative periods of compatible vintages, using the later availability time.
The duration check accepts 75–105 elapsed days. Stub periods require review.
Never apply today's split factors or convert adjusted earnings to GAAP by assumption.

| File | Additional fields and cardinality |
|---|---|
| `earnings_events.jsonl` | One original release per company and fiscal period, including warmup events. `eps` and `revenue` are actuals. `earnings_timestamp` is the actual release time, `timing` is AMC or BMO and `schedule_known_at` is the time that release date and timing category were known. Use null when unverifiable. Preserve later revisions in financials. |
| `consensus_snapshots.jsonl` | One or more timestamped estimates per event. Optional `analyst_count_eps` and `analyst_count_revenue` are nonnegative integers or null. Only the cutoff vintage is used. |
| `quarterly_financials.jsonl` | Reported quarter vintages. Optional numeric or null `gross_profit`, `operating_income`, `net_income`, `diluted_shares`. Omit unreliable tags. Provide five prior contiguous quarters where possible. |
| `market_prices.jsonl` | Per security, including the benchmark, and XNYS trading date `session`. Positive USD `close`, `split_basis` and optional nonnegative integer `volume` in shares. Availability must be at or after the close. |
| `news_articles.jsonl` | Per company association and article vintage. Supply `published`, `publisher`, `headline` and optional `summary`. Include associations and text only as they existed at the stated availability. |
| `news_retrievals.jsonl` | Exactly one coverage receipt per evaluated event. `start` equals previous release, `end` equals cutoff, both inclusive. `article_count` counts distinct source articles before syndication clustering, with one eligible vintage per ID. Use `error: null` for success. On failure provide a sanitized error string and a nullable count. |

A receipt attests to coverage of the historical interval. It is audit evidence,
never a model input. A successful receipt with count zero supports zero volume.
A timeout, pagination gap, count mismatch or unverifiable article version invalidates
the observation. Align receipts with the configured cutoff buffer.

## Embeddings and financial sentiment

By default the archive also holds `encoder.json` and `article_embeddings.jsonl`.
Use `--encoder PATH` to read these from a separate directory. The model availability
time must cover **both** frozen models and precede the prediction, including for
externally encoded text. Example metadata follows.

```json
{"model_version":"encoder-and-sentiment-revision","available_at":"2016-01-01T00:00Z","dimensions":768,"positive_index":0,"negative_index":1}
```

For precomputed data, supply each distinct text once with `text_sha256`, nonzero
numeric `vector` of the specified dimension and `sentiment` in [−1, 1].
Hash the UTF-8 headline, adding one newline and the summary only when present.
Trim outer whitespace on each input. Use the helpers in
[encoding.py](../src/qepred/encoding.py). Sentiment is positive probability minus
negative probability. Supply the models' actual revision IDs and availability,
including the provenance of any external preprocessing.

For local inference omit the precomputed file. Provide `embedding/model.onnx`,
`embedding/tokenizer.json`, `sentiment/model.onnx` and `sentiment/tokenizer.json`.
Use self-contained models with int64 BERT-style inputs and a compatible tokenizer.
The first embedding output must be [batch, dimension] or [batch, tokens, dimension].
The latter is mean pooled. The first sentiment output must be [batch, classes]
logits. Check class indices against the model. Inputs are truncated to 256 tokens.
Run with `uv run --locked --extra encoder python -m qepred ...`.
The local SQLite table `article_embeddings` caches each text by content and
versioned encoder configuration. Missing required encodings stop the run.

## Sourcing an export

These are mapping leads for preparing an archive. There are no live downloads.
Confirm licensed history, timestamp precision, revisions, historical constituents,
request limits and retention rights before importing any provider.

| Data | Candidate and remaining verification |
|---|---|
| Quarterly facts and filing times | [SEC EDGAR APIs](https://www.sec.gov/search-filings/edgar-application-programming-interfaces) provide public submissions and XBRL JSON without keys. Match accession, duration, units and dissemination time. Check issuer-specific history or use a licensed vintage export. |
| Analyst snapshots and actuals | [Alpha Vantage estimates](https://www.alphavantage.co/documentation/#earnings-estimates) describe quarterly estimates and analyst counts. Historical cutoff snapshots and original matched actuals remain unverified. Require dated captures or a licensed archive. |
| News and schedules | The [spec acquisition plan](../specs/v0_spec.md#7-data-acquisition-priorities) identifies Finnhub as a candidate. Verify historical schedules, corrections, completeness and access tier. Use an archived wire feed if coverage falls short. |
| Prices and security mapping | [Alpha Vantage daily prices](https://www.alphavantage.co/documentation/#daily) offer a compact history and a premium full series. Check split vintages, delisted names and exchange timing separately or use a licensed security master and daily tape. |

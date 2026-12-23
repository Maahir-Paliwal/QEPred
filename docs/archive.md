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
The duration check accepts 75–120 elapsed days, which admits the 16- and 17-week
fourth quarters of PepsiCo and Costco. Stub periods require review.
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
Use `--encoder PATH` to read these from a separate directory. `encoder.json`
describes the embedding and sentiment models separately, including for externally
encoded text. Example metadata for the approved models follows
([text models](experiment.md#text-models)), as written by the export below.

```json
{
  "embedding": {"model":"manelalab/chrono-bert-v1-20171231","revision":"02bde7f9d3d8c55c1e44d7e3ee071f374a1b9bb4","license":"MIT","training_data_end":"2017-12-31T23:59:59-05:00","released_at":null},
  "sentiment": {"model":"ProsusAI/finbert","revision":"0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031","license":"CC-BY-NC-SA-4.0","training_data_end":"2018-10-11T23:59:59-04:00","released_at":null},
  "dimensions":768,"positive_index":0,"negative_index":1,"duplicate_threshold":null
}
```

| Field | Meaning |
|---|---|
| `model`, `revision`, `license` | Repository ID, pinned commit and licence of each model. |
| `training_data_end` | Last instant of text the model was trained on, with a UTC offset. When only a date is known, use the end of that day in US Eastern time or later. |
| `released_at` | Release time of the pinned revision. Recorded for provenance only. Use null when unverified, never a guess. |
| `dimensions` | Embedding length. |
| `positive_index`, `negative_index` | Sentiment logit indices. FinBERT lists 0 positive, 1 negative, 2 neutral. Verify against the pinned revision. |
| `duplicate_threshold` | Optional embedding cosine for duplicate detection, calibrated for this encoder. Null or absent disables the embedding criterion. |

**Availability.** A frozen model is available for an event when its training data
ends before the prediction cutoff. An event is excluded unless the **later**
`training_data_end` of the two models is strictly before its cutoff. Release dates
never gate events, in either direction. With the approved models the gate is the
FinBERT end, so events with cutoffs before about 2018-10-12 are excluded and
reported as such. The run manifest records each model and the effective gate.

**Older metadata.** Files with `model_version` and `available_at` are rejected with an
error naming the new fields. `available_at` meant a release date and is not converted.
To migrate, write both model objects by hand from each model card and training-data
description. The embedding cache key covers every metadata field except
`duplicate_threshold`, so migrated metadata re-encodes the text once.

For precomputed data, supply each distinct text once with `text_sha256`, nonzero
numeric `vector` of the specified dimension and `sentiment` in [−1, 1].
Hash the UTF-8 headline, adding one newline and the summary only when present.
Trim outer whitespace on each input. Use the helpers in
[encoding.py](../src/qepred/encoding.py). Sentiment is positive probability minus
negative probability. Supply the models' actual revision IDs and training-data ends,
including the provenance of any external preprocessing.

For local inference omit the precomputed file. Provide `embedding/model.onnx`,
`embedding/tokenizer.json`, `sentiment/model.onnx` and `sentiment/tokenizer.json`.
Use self-contained models with int64 BERT-style inputs and a compatible tokenizer.
The first embedding output must be [batch, dimension] or [batch, tokens, dimension].
The latter is mean pooled. The first sentiment output must be [batch, classes]
logits. Check class indices against the model. Inputs are truncated to 256 tokens.
Run with `uv run --locked --extra encoder python -m qepred ...`.
The local SQLite cache keys each text by content and versioned encoder configuration.
Table `article_vectors` stores the vector as little-endian float64 bytes beside the
sentiment; rows in the older JSON table `article_embeddings` are still read, with the same
values. Missing required encodings stop the run.

### Local encoder for the approved models

[export_encoder.py](../src/qepred/export_encoder.py) converts pinned Hugging Face snapshots
into this layout. Download each repository's files at the commit into
`data/models/hf/<name>/<commit>/` and check `model.safetensors` against the LFS SHA-256 the
Hub lists. The export needs PyTorch and Transformers only once, so they are not project
dependencies.

```sh
uv run --locked --extra encoder --with torch --with transformers --with onnx \
  python -m qepred.export_encoder data/models/hf/chrono-bert-v1-20171231/<commit> \
  data/models/hf/finbert/<commit> data/models/encoder-v0 \
  --chronobert-revision <commit> --finbert-revision <commit>
```

- ChronoBERT is ModernBERT (`model_type: modernbert`, 768 dimensions). The export takes
  the base model's last hidden state, which `encoding` mean pools over all tokens
  including `[CLS]` and `[SEP]`, as ModernBERT's own `classifier_pooling: mean` does.
  ModernBERT has no `token_type_ids` input; `encoding` feeds only inputs a model declares.
- FinBERT has no `tokenizer.json`; the export saves the fast tokenizer converted from its
  lowercasing WordPiece vocabulary. `config.json` lists `0 positive, 1 negative, 2
  neutral`, and the export reads `positive_index` and `negative_index` from it.
- `duplicate_threshold` stays null until calibrated (spec §14).
- The export compares ONNX with PyTorch on sample texts from 3 to 256 tokens. On the
  approved commits the largest differences were 5e-5 (embeddings) and 4e-6 (logits).
- Inference uses ONNX Runtime's CPU provider, which runs natively on Apple Silicon. It does
  not use MPS. Texts are right-padded into batches; the embedding mean covers only tokens in
  the attention mask, so it equals the unpadded mean and the cache identity is unchanged. On
  two samples of about 380 real GDELT and disclosure headlines (6–141 tokens), batches of
  16–128 differed from one text at a time by at most 8.0e-6 (embeddings) and 2.7e-6
  (sentiment).

### Precompute the cache

Encode every article once before a run, so the runner only reads the cache:

```sh
uv run --locked --extra encoder python -m qepred.precompute data/models/encoder-v0 \
  data/embeddings.sqlite data/raw/gdelt/news_articles.jsonl \
  data/raw/disclosures/news_articles.jsonl --workers 5 --threads 2
```

It parses every line as an `Article` (an invalid line stops it), encodes each distinct text
missing under the encoder's identity, shortest first, and commits every 4096 texts.
Rerunning skips cached texts, so an interrupted run resumes. On an M3 Pro (5 performance and
6 efficiency cores) with GDELT headlines (median 19 tokens): one text at a time ran at about
27 texts per second; one process with batches of 16 at about 34; 5 processes of 2 ONNX
threads each at about 45, using about 1 GB of memory per process. Larger batches and more
threads per process were slower. Batch composition changes results only at float-rounding
level (about 1e-6), below the export's ONNX-versus-PyTorch differences.

## Assemble from the free collectors

[assemble.py](../src/qepred/assemble.py) writes an archive from the collector outputs in
[collection.md](collection.md). It reads only local files and cached SEC filing lists.

```sh
uv run --locked python -m qepred.assemble --universe data/raw/pilot.json \
  --out data/archive/v0-pilot-<date> [--prices FILE] [--gdelt DIR] [--sec-financials DIR]
```

Besides the seven tables and `snapshot.json` it writes `assembly_audit.jsonl`, with every
exclusion and quality flag per record, and `assembly.json`, with input hashes, counts and
reason totals. Records carry no flag field, so the audit is where the §14 flags live.

| Table | Rule |
|---|---|
| `companies` | Universe issuers with Alpha Vantage, SEC and sector data. Sectors come from a hand-maintained GICS map. Megacap means the four largest by market capitalisation at 2019-12-31 (AAPL, MSFT, AMZN, GOOGL). Records are dated `--universe-as-of` (default 2018-01-01) so that the runner accepts the universe; membership was in fact chosen in 2026 (survivorship-biased, §14). |
| `earnings_events` | One per Alpha Vantage reported quarter mapped to an SEC period. `earnings_timestamp` is the 8-K item 2.02 acceptance that `collect.releases` matches to the provider date, or its EDGAR publication at 06:00 ET when a pre-market release's 8-K was filed after 17:30 the evening before. Excluded: provisional releases, `earlier_item_202_filing`, and any provider time that disagrees with the filing, including releases during the session. `schedule_known_at` is midnight ET seven days before the release date (`schedule_assumed`). EPS is provider adjusted EPS; revenue is the original SEC vintage. The record is effective once both are public, usually at the 10-Q or 10-K. |
| `quarterly_financials` | Every SEC vintage with the quarter's provider EPS, effective at the later of the filing and the release. `diluted_shares` is null because as-filed share counts and provider EPS can sit on different split bases. |
| `consensus_snapshots` | The Alpha Vantage records for kept events, flagged preliminary and undated, less those failing quality rule A or B below. |
| `market_prices` | Copied from `--prices`, `Price` records for universe companies and `SPY`. Without it, market features are missing. |
| `news_articles` | Disclosures plus optional GDELT `Article` records. A version modified after the cutoff of the event window it was published in is dropped and audited (§14). |
| `news_retrievals` | One receipt per event with a kept previous event, from that release to the cutoff. It fails when the disclosures collection or the GDELT receipts do not cover the whole window, so such events are excluded. `article_count` counts distinct article IDs left in the window, as `news.articles_as_of` does. |

**Split basis.** Alpha Vantage `EARNINGS` restates EPS for later splits, but
`EARNINGS_ESTIMATES` keeps each quarter's own share basis: Netflix consensus is ten times
its restated EPS before the 2025 split, and Apple four times before 2020. The assembler
multiplies provider EPS by the ratio of the company's latest SEC split epoch to the
quarter's, recovering EPS as reported, and labels events, financials and consensus with the
quarter's SEC `split_basis`. Quarters across a split then have different bases, so up to
four events after a split lose their history and are excluded.

**Quality rules (§14).** [quality.py](../src/qepred/quality.py) holds four outcome-free
rules, with thresholds chosen on events whose cutoff is before 2025-01-01 05:00 UTC and frozen
as constants. Each exclusion is an `excluded` audit row with a `rule` field and the measured
values in its reason; nothing is replaced or imputed.

- **A, self-consistency.** A snapshot whose average EPS departs from Alpha Vantage's own
  7-days-ago value by more than 8%, relative to max(|7-day value|, $0.25), is excluded
  whole, EPS and revenue. A 7-day value on the previous quarter's split basis is converted
  first (Alphabet 2022 Q2: 26.25 before the 20-for-1 split against 1.30).
- **B, plausibility.** Against the last four events whose actuals were public at the
  snapshot's cutoff: consensus revenue outside 0.5 to 2 times their mean revenue, or
  |consensus EPS| more than 3 times max(their largest |EPS| on this quarter's split basis,
  $0.50), excludes the snapshot. It catches Pfizer 2021 Q4 and 2022 Q3 (EPS 15.52, revenue
  $231B).
- **C, EPS basis.** For a company whose provider EPS differed from SEC diluted GAAP EPS in
  more than 85% of its comparable quarters before 2025, a quarter where they agree (within
  half a cent, on the provider's split basis, `reported.jsonl` `eps_equals_gaap`) loses its
  EPS label.
- **C-switch, provider basis switch.** Four or more consecutive comparable quarters equal to
  GAAP, after eight comparable quarters that differed in more than 85% of cases, lose their
  EPS labels (`provider_basis_switch_gaap`), with any Q4 inside the run that has no SEC
  value to compare. It catches Walmart from fiscal 2022 Q1, where Alpha Vantage switched to
  GAAP EPS, but also Procter & Gamble 2021 Q3 to 2024 Q1 and Starbucks 2024 Q1 to 2025 Q1,
  whose adjusted EPS genuinely equalled GAAP. Equality alone cannot tell them apart.

A label excluded by C or C-switch sets the event's `eps` to null; its revenue stays, and the
quarter's EPS in `quarterly_financials` is kept as a feature input. The dataset then excludes
the event as `missing actual`, and the next event as a missing previous surprise.

The archive is built for `buffer_minutes: 5`, the cutoff at which Alpha Vantage consensus is
assumed effective and news receipts end. With GDELT, each receipt must cover the window with
successful GDELT receipts whose `article_count` equals the GDELT articles in their own
interval. Windows that start before the first GDELT receipt fail, which excludes events
before 2019-09-22 (§14). Without GDELT the news is company disclosures only.

## Duplicate detection

[news.py](../src/qepred/news.py) clusters a company's articles published within 48
hours of a story's first article. It merges an article when the normalized headlines
(casefolded words) are identical, or when their similarity is at least 0.90 across
publishers or 0.95 within one publisher. A publisher does not syndicate to itself, so
its near-repeats need a closer match. Each story keeps the first article, its
encoding and `syndication_count`.

Raw cosine similarity is not comparable across encoders. Mean-pooled ChronoBERT
vectors are nearly collinear: unrelated headlines and a syndicated copy both score
about 0.97. Embeddings therefore count only when `duplicate_threshold` is set. Then an
article also merges when headline similarity is at least 0.65 across publishers or
0.82 within one, and cosine reaches the threshold. Calibrate it as follows, using
training-period articles only.

1. Take articles whose news intervals end before `validation_start`, from the same
   archive and encoder revision. Never inspect validation or test articles.
2. Within each company, list pairs published within 48 hours whose headline
   similarity is below the text-only bar but at or above the embedding bar. These
   are the only pairs the threshold can change.
3. Label a random sample of at least 200 pairs, without seeing their cosine, as the
   same story or not. Record the sample, labels, labeller and dates under `data/`.
4. Choose the lowest threshold whose merged pairs are at least 95% true duplicates.
   Leave it null if no threshold reaches that, or if fewer than 20 labelled pairs
   reach it.
5. Record the threshold, label counts, precision and recall in the experiment notes.
   Changing it alters news features, so fix it before validation and never tune it on
   test results.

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

# Collect free data

## Consensus

The collector finds analyst estimates in public web captures of Yahoo Finance
analysis pages. The capture time is independent evidence that an estimate was
visible before a release. No account or key is needed.

```sh
uv run --locked python -m qepred.collect data/raw/pilot.json data/raw/consensus.jsonl --seconds 600
```

The first argument is a JSON list such as
`[{"company":"cik-21344","ticker":"KO","cik":21344}]`. Responses are cached in
`data/raw/web`, so rerunning the command resumes a run that stopped early. The
output covers only the issuers completed so far.

### Selection rules

- Releases come from SEC 8-K item 2.02 acceptance times, the first in any 45 days.
  A filing can trail the press release, and a preliminary announcement can precede
  the full one. Treat these times as provisional, not as `earnings_timestamp`.
- A capture must precede the close before the filing date, less five minutes, and be at
  most `--max-age-days` old (default 7). This is stricter than the V0 cutoff for
  after-close releases. Pages that already show the quarter's result are rejected.
- The time of the capture actually served is checked again after any redirect.
- Zero estimates with zero analysts are missing values. Both targets are required.
- Every release gets a row. Misses keep `status: missing` and their reasons.

### Limits

- The output is raw evidence, not `consensus_snapshots.jsonl`. Yahoo does not state
  whether EPS is GAAP or adjusted, and labels quarters by calendar month end. Resolve
  the basis, fiscal period and split vintage before normalizing.
- `layout: table` revenue is rounded to about four digits.
- Captures depend on who archived a page, so coverage favors popular companies and
  2018–2021. Report the selection effect with any result.
- Requests are serial with a five second pause. The run stops on HTTP 429 or 503.
  Do not run several copies at once. Check the source terms before wider use.

### Approved exception: undated Alpha Vantage consensus

The [specification](../specs/v0_spec.md) bars features whose availability cannot be
verified. Alpha Vantage quarterly estimates carry no as-of date. The project owner
approved using them on 2026-12-20 on these conditions.

- Set `preliminary: true` and label every result preliminary.
- State that the timing of consensus is unproven. Estimates may include revisions
  made after the prediction cutoff.
- Keep dated Yahoo captures as a check and report how closely they agree.

Evidence so far covers 44 releases from KO, JNJ, HD, CAT and IBM, compared with Yahoo
captures made before each release. EPS agreed within one cent for 35 and revenue
within 0.2% for 37. The largest gaps were $0.12 and 5.0%, for JNJ in 2023 Q3. This
supports, but does not prove, that the values predate the results.

## Company disclosures

This collector gathers news that companies issued themselves: PR Newswire releases and
SEC 8-K filing notices. No account or key is needed. See the
[scope change](experiment.md#news-scope-company-disclosures) this implies.

```sh
uv run --locked python -m qepred.disclosures issuers.json data/raw/disclosures --seconds 10800
```

Each issuer adds two lists to the fields used for consensus:

```json
[{"company":"cik-21344","ticker":"KO","cik":21344,
  "newswire_titles":["Coca-Cola"],"newswire_authors":["The Coca-Cola Company"]}]
```

| Output | Content |
| --- | --- |
| `news_articles.jsonl` | Records matching the `Article` contract |
| `rejected.jsonl` | Every candidate not used. `excluded` is a decision, `failed` is a source error to retry |
| `coverage.jsonl` | Counts per quarter and early, middle and late window |
| `run.json` | Whether the run is complete, its dates and totals |

Use the output only when `run.json` says `complete` and no row is `failed`.

### Rules

- A release is a candidate when its title starts with a listed name. The page must then
  name a listed issuer as its author. Review `rejected.jsonl` for missed author names.
- `published` is the page's stated time and `effective_timestamp` its last modification.
  The archive builder excludes an event if an article changed after its cutoff.
- Only the page head is kept: headline, short summary, issuer and times. Release bodies
  are discarded, as the spec excludes full-text scraping.
- An 8-K contributes its official item titles, never filing text. Filings accepted after
  17:30 ET count from 06:00 on the next business day, when EDGAR publishes them.
- Text judged not English by a count of common words is excluded with that reason.

### Limits

- The archive lists releases that still exist. Deleted ones cannot be detected.
- Titles that omit the company name are missed. In a sample of 40 releases from 2019 and
  2023 that named a company later in the title, one was issued by that company.
- Companies that use another wire service have few or no releases here. Zero means none
  were found on this wire, not that the company issued none.
- One event can appear as both a release and an 8-K. Clustering may not merge them.
- Quarter boundaries in `coverage.jsonl` use provisional 8-K times, so this is not a
  substitute for `news_retrievals.jsonl`.

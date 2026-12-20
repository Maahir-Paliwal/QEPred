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

## Alpha Vantage estimates and reported EPS

This collector uses the `EARNINGS_ESTIMATES` and `EARNINGS` endpoints under the
exception above. It needs the free key `ALPHAVANTAGE_API_KEY`, read from the
environment or `.env`. It also reads SEC filing lists and company facts, which need
no key. Run it once a day from the repository root until `run.json` says `complete`.

```sh
uv run --locked python -m qepred.avcollect data/raw/pilot.json data/raw/alphavantage
```

The issuers file has the same fields as for consensus. Every company costs two
requests. A run requests a company only when both requests fit in the budget, so it
always finishes whole companies, in file order.

### Daily budget

- The free tier allows 25 requests a day. Alpha Vantage does not say when its day
  starts, so `data/raw/alphavantage/budget.json` counts requests in any trailing
  24 hours. The run stops when that window is full.
- A request is recorded just before it is sent, so a failed request still counts.
  Requests are 15 seconds apart. Change `--limit` only to go lower.
- Only one copy may run at a time, and nothing else may use the key.
- A refusal (`Information` or `Note`), HTTP 429 or 503, or a network error stops the
  run. A missing key stops it before any request is sent or counted.
- An `Error Message` answer marks the symbol in `failed.json`. Later runs skip it
  unless `--retry-failed` is given. Neither is ever cached.
- Answers are cached in `data/raw/alphavantage/cache` with their retrieval time. Cached
  answers cost nothing. `--offline` rebuilds the outputs from the cache alone.

### Outputs

Every run rebuilds these files from the cache.

| Output | Content |
| --- | --- |
| `estimates.jsonl` | Every `fiscal quarter` estimate row, with `undated: true`, the mapped SEC period, the assumed effective time and flags |
| `reported.jsonl` | Every reported quarter: provider EPS, SEC diluted GAAP EPS, release timing and its agreement with SEC |
| `consensus_snapshots.jsonl` | Records matching the `Consensus` contract, for reported quarters mapped to an SEC period |
| `failed.json` | Symbols the provider rejected |
| `run.json` | Completeness, stop reason, requests used and left, counts per company, timing and basis agreement, flag totals |

Every row has `preliminary: true`. Flags explain each null. Zero analysts or a zero
estimate without analysts is missing, not zero. Nonpositive revenue is missing. An
exact zero in the 7 to 90 days ago EPS averages is treated as missing when the current
average is not zero.

### Rules

- **Fiscal periods.** Alpha Vantage labels a quarter by the nearest month end. Home
  Depot's quarter ending 2 November 2025 is labelled 31 October, and Coca-Cola's ending
  3 April 2026 is labelled 31 March. Each label is mapped to the SEC quarter that ends
  within 10 days. Fiscal year, quarter and exact dates come from the 10-Q that first
  reported the quarter. Q4 runs from the day after Q3 to the 10-K year end. Labels
  with no SEC quarter, usually future quarters, get no consensus record.
- **EPS basis.** Provider EPS is adjusted (street) EPS. The basis is recorded as
  `adjusted` and diluted. Revenue is recorded as GAAP total revenue. See the evidence
  below. Never compare these values with SEC GAAP EPS as if the bases matched.
- **Split basis.** Provider values appear restated for later splits, so `split_basis`
  is `alphavantage-<retrieval date>`. It will not match as-filed SEC per-share values.
- **Availability.** Estimates have no date. Each consensus record is assumed effective
  at its event's prediction cutoff, and `estimates.jsonl` repeats that time as
  `assumed_effective`. This makes the record usable only at that cutoff. The
  retrieval time is the only verified availability.
- **Release timing.** `reportTime` gives the category: `pre-market` is BMO and
  `post-market` is AMC. It is checked against the first original 8-K item 2.02 accepted
  on the reported date or up to three days later. When the filing is on the same day
  and on the stated side of the session, `earnings_timestamp` is its acceptance time
  and the cutoff follows that category. When they disagree, `timing` and
  `earnings_timestamp` are null and the cutoff is the close before the earlier date,
  less the buffer. Without a filing the provider's category is used, or BMO if none
  is given, and the row is flagged `release_unverified`.
- An item 2.02 filing between the quarter end and the reported date is flagged
  `earlier_item_202_filing`. It may be preliminary results and needs review.
- `schedule_known_at` cannot be derived from these sources, so no `Event` record is
  written. Actual revenue must come from SEC filings.

### Evidence for the pilot

These figures cover KO, JNJ, HD and CAT, from the cached responses of 2026-12-20.

- **Basis.** Since 2018, provider reported EPS matched SEC diluted GAAP EPS within half
  a cent in 25 of 119 quarters with a standalone SEC value: KO 1/27, JNJ 0/31, HD 22/30,
  CAT 2/31. KO, JNJ and CAT publish adjusted EPS. HD matched GAAP except from fiscal
  2025 on and in two earlier Q4s, which fits a company that rarely adjusts. The other
  25 quarters are Q4s, where the 10-K has no standalone value.
- **Revenue.** Median revenue surprises against SEC 10-Q revenue were small: −1.3% to
  −3.0% per company, largest 11.3% (KO). This fits total GAAP revenue but does not prove it.
- **Timing.** All 144 releases since 2018 agreed with an item 2.02 filing on the same
  day and side of the session. Before 2012 JNJ often filed during market hours, so
  those rows are flagged.
- **Two estimates.** The estimate in `EARNINGS` differed from `EARNINGS_ESTIMATES` by a
  cent or more for 66 of 150 reported quarters. Against 34 dated Yahoo captures,
  each agreed within a cent for 27. The collector uses `EARNINGS_ESTIMATES`, which also
  has revenue and analyst counts.
- **Coverage.** Each company has 38 to 40 quarterly estimates from mid 2017 or early
  2018, including two future quarters. No estimate or analyst count is null.

### Adjusted EPS history

`fundamentals()` requires the four previous quarters to share the event's basis. With
adjusted consensus, those quarters need adjusted EPS. `EARNINGS` gives adjusted EPS for
every reported quarter back to 1996, and its reported date shows when each became
public. An archive builder can make each `Financial` row from provider EPS, with the
release as its availability, plus GAAP revenue and other values from the SEC filing,
available from that filing's acceptance. The basis would then say adjusted EPS and
GAAP revenue for both events and history. Provider values may have been revised
since release, and that vintage cannot be checked. Mark these rows preliminary too.

### Limits

- Estimates are a single undated vintage. They may include revisions made after the
  cutoff. Consensus timing is unproven.
- Free history starts in 2017, which allows only a preliminary study under the spec.
- Coverage of delisted or acquired companies is untested.
- The SEC period mapping covers years with XBRL company facts, from about 2009.
- Check the provider's terms before wider use.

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

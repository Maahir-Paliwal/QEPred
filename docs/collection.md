# Collect free data

## Universe identifiers

`data/raw/universe_v0.json` lists the 30 companies of the
[preliminary run](../specs/v0_spec.md#14-preliminary-free-data-run-approved-deviations).
`company` is a permanent id, the company's earliest CIK. `cik` is the SEC filer the
collectors read. They differ only for Disney.

| Company | Filer collected | Not merged | Effect |
| --- | --- | --- | --- |
| Disney, `cik-1001039` | 1744489, the Walt Disney Company since the Fox deal of March 2019 | 1001039, now TWDC Enterprises 18, which filed until early 2019 | Releases and filings start with fiscal 2019 Q2. Earlier quarters come only from comparatives in later filings |
| Exxon Mobil, `cik-34088` | 34088 | 2115436, ExxonMobil Holdings, the parent since its move to Texas on 1 July 2026 | Releases from 2026 Q2 and SEC quarters from 2026 Q2 are missing |

On 2026-12-21 every other filer had three 10-Qs, a 10-K and at least four 8-K item 2.02
filings in each year from 2017. Merging two filers would need multi-CIK support in every
collector. That is not worth it for this run: the GDELT window excludes Disney's events
before fiscal 2020 Q1 anyway, and Exxon loses two quarters at the end.

Honeywell's filer is continuous, but two changes in 2026 break its series. Diluted shares
halve from the 2026 Q2 10-Q, which the collector detects as a split of ratio 0.5. Revenue
halves from the 2026 Q3 10-Q, which restated 2025 Q3 the same way, consistent with a
business separation. Nothing flags the revenue change.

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
output covers only the issuers completed so far. Release dates also use cached Alpha
Vantage `EARNINGS` answers from `--av-cache` (default `data/raw/alphavantage/cache`);
nothing is requested from Alpha Vantage.

### Selection rules

- Releases follow the [release date rules](#release-dates). Each row carries the
  `release_*` columns described there. Drop or review rows with
  `release_provisional: true` or a `release_flags` entry. Even a confirmed time is an
  8-K acceptance, which can trail the press release, so it is not `earnings_timestamp`.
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

`--sec-financials data/raw/sec_financials_v3` lets `reported.jsonl` compare provider EPS
with SEC diluted GAAP EPS on one basis. Alpha Vantage restates reported EPS for later
splits, while SEC values are as filed, so the SEC value is divided by the split factor
added since the quarter (`eps_split_scale`, the latest quarter's `split_basis` factor over
the quarter's own). `eps_equals_gaap` is true when they agree within half a cent. Without
the option, or for a quarter missing from it, it is null and flagged
`gaap_split_scale_unknown`. Before this, Walmart's split-restated 0.21 was compared with
its as-filed 0.62 and called different.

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
  answers cost nothing. `--offline` rebuilds the outputs from the cache alone and lists
  companies without cached answers as pending.

### Outputs

Every run rebuilds these files from the cache.

| Output | Content |
| --- | --- |
| `estimates.jsonl` | Every `fiscal quarter` estimate row, with `undated: true`, the mapped SEC period, the assumed effective time and flags |
| `reported.jsonl` | Every reported quarter: provider EPS, SEC diluted GAAP EPS and whether they agree on one split basis, release timing and its agreement with SEC |
| `consensus_snapshots.jsonl` | Records matching the `Consensus` contract, for reported quarters mapped to an SEC period whose release time an 8-K confirms |
| `failed.json` | Symbols the provider rejected |
| `run.json` | Completeness, stop reason, requests used and left, counts per company, timing and basis agreement, flag totals |

Every row has `preliminary: true`. Flags explain each null. Zero analysts or a zero
estimate without analysts is missing, not zero. Nonpositive revenue is missing. An
exact zero in the 7 to 90 days ago EPS averages is treated as missing when the current
average is not zero.

### Rules

- **Fiscal periods.** Alpha Vantage labels a quarter by the end of the month it ends in,
  or by a month end a few days before. Home Depot's quarter ending 2 November 2025 is
  labelled 31 October, Coca-Cola's ending 3 April 2026 is labelled 31 March, and
  PepsiCo's 12-week Q3 ending 7 September 2024 is labelled 30 September. Each label is
  mapped to the SEC quarter that ends in the label's month or up to 10 days after it
  (`estimates.labelled`). Fiscal year, quarter and exact dates come from the 10-Q that first
  reported the quarter. Q4 runs from the day after Q3 to the 10-K year end. Labels
  with no SEC quarter, usually future quarters, get no consensus record.
- **EPS basis.** Provider EPS is adjusted (street) EPS. The basis is recorded as
  `adjusted` and diluted. Revenue is recorded as GAAP total revenue. See the evidence
  below. Never compare these values with SEC GAAP EPS as if the bases matched.
- **Split basis.** `EARNINGS` EPS is restated for later splits, but `EARNINGS_ESTIMATES`
  values are not: they keep each quarter's own share basis. The collector still labels
  consensus `alphavantage-<retrieval date>`. The [assembler](archive.md#assemble-from-the-free-collectors)
  relabels it with the quarter's as-filed SEC basis and converts reported EPS to match.
- **Availability.** Estimates have no date. Each consensus record is assumed effective
  at its event's prediction cutoff, and `estimates.jsonl` repeats that time as
  `assumed_effective`. This makes the record usable only at that cutoff. The
  retrieval time is the only verified availability. A snapshot is written only when the
  release agrees with its 8-K (`agreement` is `agree`). Otherwise the cutoff rests on an
  unverified or conflicting release time and may follow the real release (`reportTime`
  is wrong for some Costco and Microsoft quarters), so the estimate row stays in
  `estimates.jsonl` flagged `snapshot_withheld_unverified_release`. The assembler already
  drops such events, so the archive's consensus table does not change.
- **Release timing.** `reportTime` gives the category: `pre-market` is BMO and
  `post-market` is AMC. It is checked against the first original 8-K item 2.02 accepted
  on the reported date or up to three days later (`estimates.matching`, the rule the
  [release dates](#release-dates) also use). For a BMO release the window opens at the
  previous session's close, because PepsiCo files its 8-K at about 18:00 the evening
  before. The BMO cutoff is that close less the buffer, so it stays before the filing.
  When the filing is on the same day and on the stated side of the session,
  `earnings_timestamp` is its acceptance time and the cutoff follows that category. A BMO
  filing accepted after 17:30 the evening before is published by EDGAR at 06:00 ET on the
  release day, so `earnings_timestamp` is that time (flagged
  `timestamp_is_8k_publication`, with the acceptance kept in `accepted`); the assembler
  also makes the provider EPS available from it. One accepted between the close and 17:30
  was public the evening before the provider's date and counts as a `date_mismatch`.
  When they disagree, `timing` and
  `earnings_timestamp` are null and the cutoff is the close before the earlier date,
  less the buffer. Without a filing the provider's category is used, or BMO if none
  is given, and the row is flagged `release_unverified`.
- An item 2.02 filing between the quarter end and the start of that window is flagged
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

## Release dates

The consensus and disclosure collectors share one function, `collect.releases`, for
the times of a company's earnings releases. It reads original 8-K filings with item
2.02 from the SEC filing list and the cached Alpha Vantage `EARNINGS` answer for the
ticker. It never requests Alpha Vantage. Companies often file item 2.02 for guidance,
recasts and preliminary results, so taking the first such filing in each quarter skips
real releases and adds false ones. For example, Lilly's December guidance and Apple's
January 2019 revenue warning were taken as releases before this rule.

| `rule` | When | Provisional |
| --- | --- | --- |
| `alphavantage_date` | Each quarter Alpha Vantage lists takes the first item 2.02 filing accepted on its `reportedDate` or up to three days later, in New York time; for a pre-market release, from the previous session's close | no |
| `first_after_quarter_end` | A listed quarter with no `reportedDate` takes its first unused item 2.02 filing after its month-end label, up to the next label or three months | yes |
| `first_in_45_days` | Filings outside every listed quarter, or all filings if no answer is cached or it lists no quarters, take the first filing in any 45 days, at least 45 days from every other release | yes |

- A listed quarter covers the time from its label to the next label, at most three
  months. Other item 2.02 filings in a covered quarter are not releases.
- A quarter whose `reportedDate` matches no item 2.02 filing gets no time. Some
  companies filed releases under other items, and item 2.02 began in August 2004. The
  next release is flagged `unlocated_quarter`, so its interval spans two quarters. A
  date is never guessed from another filing.
- Each release lists in `passed_over` the item 2.02 filings since the previous
  release that were not chosen. If one came after the quarter end, the release is
  flagged `earlier_item_202_filing`: results may have been public before it, as with
  Starbucks' item 2.02 filing of 8 April 2020. Review or exclude these events.
- A missing Alpha Vantage date never falls back silently. The old 45-day rule is kept
  because it still locates most releases and lets companies without cached answers be
  collected. Excluding them instead would merge news windows into half years and stop
  collection until the free budget reaches each company. Every such time has
  `provisional: true` and a `reason`, such as `no cached Alpha Vantage EARNINGS
  response`. Refresh the cache and rerun to confirm them.
- Outputs carry `accession`, `rule`, `provisional`, `reason`, `passed_over` and
  `flags`, prefixed `release_` in consensus rows and `start_` and `end_` in coverage rows.

On the cached pilot since October 2017, every one of the 296 releases matched an
Alpha Vantage date. The 45-day rule had taken another item 2.02 filing in place of 10
of them, and had made 2 extra Lilly quarters from December guidance. Seven of the 10
are flagged `earlier_item_202_filing`. The other three followed December filings.

## Company disclosures

This collector gathers news that companies issued themselves: PR Newswire releases and
SEC 8-K filing notices. No account or key is needed. See the
[scope change](experiment.md#news-scope-company-disclosures) this implies.

```sh
uv run --locked python -m qepred.disclosures issuers.json data/raw/disclosures --seconds 10800
```

Quarter boundaries follow the [release date rules](#release-dates), with cached Alpha
Vantage answers from `--av-cache`.

Each issuer adds two lists to the fields used for consensus:

```json
[{"company":"cik-21344","ticker":"KO","cik":21344,
  "newswire_titles":["Coca-Cola"],"newswire_authors":["The Coca-Cola Company"]}]
```

| Output | Content |
| --- | --- |
| `news_articles.jsonl` | Records matching the `Article` contract |
| `rejected.jsonl` | Every candidate not used. `excluded` is a decision, `failed` is a source error to retry |
| `coverage.jsonl` | Counts per quarter and early, middle and late window, with both releases' rules and flags. `provisional` is true if either release is |
| `run.json` | Whether the run is complete, its dates and totals, including provisional quarters |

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
- Quarter boundaries in `coverage.jsonl` are 8-K acceptance times, some of them
  provisional, so this is not a substitute for `news_retrievals.jsonl`.

### The 30-company universe

`data/raw/universe_v0_disclosures.json` copies the 8 pilot entries unchanged. Names for
the other 22 came from about 10 sampled releases per candidate title, then from the
authors in `rejected.jsonl` after the first full run.

- Accepted: the company, its divisions and wholly owned units (Google Cloud, Honeywell
  Aerospace, Disney Vacation Club), and joint releases that name it as an issuer.
- Rejected, as for the pilot: foundations, franchisees (McDonald's Türkiye and regional
  co-ops), bottlers, joint ventures (Chevron Lummus Global, NikeSKIMS), licensees
  (Nike Vision), and law firms and other third parties.
- Amazon and Merck & Co. have no titles. No sampled "Amazon" release was Amazon's, and
  "Merck" releases come from Merck KGaA. NVIDIA, Costco and UnitedHealth had no release
  of their own on this wire, and Nike, Intel, Exxon, Chevron, Walmart and Pfizer six or
  fewer each. Their news is almost all 8-K items.

## GDELT headlines

This collector takes page titles that name a company from the GDELT 2 knowledge graph
on BigQuery (`gdelt-bq.gdeltv2.gkg_partitioned`). The rules are simple by design, for
a preliminary backtest. Queries run only in the project named by
`GOOGLE_CLOUD_PROJECT` in the git-ignored `.env`, through the `bq` CLI.

```sh
CONFIG=data/raw/gdelt/universe_v0_gdelt.json
uv run --locked python -m qepred.gdelt $CONFIG data/raw/gdelt extract --end 2026-12-22
uv run --locked python -m qepred.gdelt $CONFIG data/raw/gdelt download
uv run --locked python -m qepred.gdelt $CONFIG data/raw/gdelt build
```

- `extract` runs the one wide scan. It dry-runs the query, refuses to pass
  `--budget-gb` (default 550) over everything in `ledger.jsonl`, sets
  `--maximum_bytes_billed`, and logs the bytes billed. Matching rows go to the table
  `gdelt.titles_v1`. Only four columns are read, and partitions are pruned to
  2019-09-22 onwards. Do not rerun it to change rules; rebuild offline instead.
- `download` pages that table into `rows/` with `bq head`, which bills no query bytes.
- `build` rewrites the outputs from `rows/` alone. It refuses a config that names
  something the stored `extraction.sql` could not have found. Narrowing is allowed.

The config lists each company's title `names`, `ambiguous` names that count only with a
`context` word, `url` tokens for the last path segment, and `exclude` phrases. Names
match case-sensitively as whole words. Its `publishers` list sets the sites kept.

| Output | Content |
| --- | --- |
| `news_articles.jsonl` | `Article` records: `source` `gdelt`, the page title as `headline`, the domain as `publisher`, no summary |
| `news_retrievals.jsonl` | One `Retrieval` per company for the whole extraction interval |
| `rejected.jsonl` | Rows from listed publishers that were not used, with the reason and company if one matched |
| `run.json` | Config and page hashes, extraction job, interval, English share, totals, reasons and articles per quarter |
| `extraction.sql`, `extraction.json`, `ledger.jsonl` | The scan, its job and the bytes of every query |

### Rules

- **Timing.** GDELT's record time is both `published` and `effective_timestamp`. It
  trails publication by a median of one to two hours. A date in the URL can move the
  time later, to that day's midnight UTC, never earlier. A URL date more than a day
  after the record is rejected.
- **Publishers.** Only 120 listed domains are kept: major English general, business and
  finance outlets, and trade press for the universe's industries. Aggregators, wire
  services (already a separate source), gadget, entertainment and local sites are left
  out. They supplied 10.2 million of the 11.1 million extracted rows. That many
  headlines are too many to cluster and encode, and noisier.
- **Language and spam.** A title is English if at least 97% of its letters are ASCII
  and foreign function words do not match or outnumber English ones. Known
  stock-holding bot sites, holdings and rating headlines, and market research listings
  are rejected.
- **One URL once.** A URL recorded more than once keeps its earliest record. One URL may
  name several companies and then gives one article for each. Syndicated copies at
  other URLs are kept, since clustering in `news.py` merges them.

### Run of 2026-12-21

- The scan billed 480.4 GB, plus 0.23 GB for a one-day trial. It found 11,114,370 rows
  up to 2026-12-21 07:45 UTC. 63% of all titled rows are English by the rule above.
- 896,358 rows came from listed publishers and gave 868,904 articles. Of those rows,
  41,072 were not English, 20,630 matched an excluded phrase, 17,034 named no company
  on closer matching, 5,713 were spam and 1,801 were repeats.
- Over the 28 complete quarters from 2019 Q4 to 2026 Q3, the median articles per
  quarter run from 72 (UNP) to 4,279 (AAPL). The lowest quarters are UNP 28, CAT 43,
  HON 48 and PG 60.
- In 50 sampled headlines each, the company was right in 49 for HD, 50 for CAT, 47 for
  INTC, 50 for LLY and 48 for AMZN. Errors were a shooting at a store, "intel" meaning
  intelligence, and the Amazon region and Café Amazon. Many correct matches carry
  little information, such as shopping deals, options-activity notes and one market
  research listing.

### Limits

- `news.py` needs one retrieval per company and event, with `start` the previous
  release and `end` the cutoff, and counts articles from all sources against it. The
  interval records here do not match that. The archive builder must derive per-event
  records, using GDELT only for events whose window lies inside the interval.
- The publisher list favours mainstream and finance coverage. Small companies get far
  fewer articles than large ones, and the list's balance across industries is a choice.
- Rows from unlisted publishers are counted in `run.json` and kept in `rows/`, not
  written to `rejected.jsonl`, which would otherwise hold 10 million rows.
- The extraction table expires after 60 days, the sandbox default, since billing is not
  linked to the project. `rows/` is git-ignored, so keep it with the outputs; the config is versioned as
  `configs/gdelt_universe_v0.json`, and `run.json` records both hashes.

## Quarterly financials from SEC XBRL

This collector builds `quarterly_financials` records from SEC company facts. No account or
key is needed. It requests two JSON files per issuer, one second apart, from data.sec.gov.

```sh
uv run --locked python -m qepred.sec_financials issuers.json data/raw/sec_financials \
  --prices data/raw/prices
```

The issuer list uses the same fields as the consensus collector. Responses are cached in
`data/raw/sec`. `--since` (default 2014-01-01) drops quarters that ended earlier;
`run.json` records the value.

| Output | Content |
| --- | --- |
| `quarterly_financials.jsonl` | One `Financial` record per quarter: the original vintage |
| `restated_financials.jsonl` | Later vintages that changed a value, each a `Financial` record |
| `provenance.jsonl` | Per record: filing, form, acceptance time, concept per field, derivations, bridged concepts, missing reasons |
| `audit.jsonl` | Exclusions, missing fields, derivations, flags, restatements and detected splits |
| `run.json` | Status, failures and per-company coverage, concepts, switches and splits |

Use the output only when `run.json` says `complete` and `failed` is empty.

### Fields and concepts

Each field takes the first concept in this list that a filing reports or implies for the
quarter. Values must be in the expected unit. Other units are audited and not used.

| Field | Concepts, in priority order | Unit |
| --- | --- | --- |
| `revenue` | `Revenues`, `RevenueFromContractWithCustomerExcludingAssessedTax`, `SalesRevenueNet`, `RevenueFromContractWithCustomerIncludingAssessedTax`, `SalesRevenueGoodsNet` | USD |
| `eps` | `EarningsPerShareDiluted`, `EarningsPerShareBasicAndDiluted` | USD/shares |
| `net_income` | `NetIncomeLoss`, `NetIncomeLossAvailableToCommonStockholdersBasic`, `ProfitLoss` | USD |
| `gross_profit` | `GrossProfit` | USD |
| `operating_income` | `OperatingIncomeLoss` | USD |
| `diluted_shares` | `WeightedAverageNumberOfDilutedSharesOutstanding` | shares |

`ProfitLoss` includes noncontrolling interests. It is used only when neither alternative is
tagged; `provenance.jsonl` names the concept behind every value. Only 10-K, 10-Q and 8-K
filings count, with their amendments. Proxy pay-versus-performance tables are excluded.

### Periods and fiscal labels

Quarter boundaries and labels follow `secfacts.periods`, so these records join to the Alpha
Vantage output. The 10-Q that first reported a quarter supplies its dates and quarter number;
a nine-month or six-month year to date overrides a contradicting `fp` tag (Honeywell's 2021 Q3
10-Q says Q2). Fiscal years are numbered consecutively by their start dates, anchored where most
`fy` tags agree, so a few mis-tagged filings (NVIDIA's FY2021 Q1 and Q2 10-Qs say 2020,
Honeywell's FY2021 10-K says 2020) no longer drop quarters. This also relabels NVIDIA's and
Walmart's quarters ending by January 2015, whose early filings tagged the year by its start.
Q4 runs from the day after Q3 to the 10-K year end. A quarter that `secfacts.periods` lacks
is labelled by the year-end rule and flagged: a fiscal year ending January to May belongs to
the prior calendar year. On the pilot the rule and the filings agreed on all 459 quarters.
Fiscal years come from 10-K annual periods only. Amazon's 10-Qs also tag trailing twelve
months, which once made every Q4 look like a new year and left its revenue underived.

### Standalone quarters

- A reported three-month value is used as is.
- Otherwise, for revenue, income and gross profit, the quarter is the filing's year-to-date
  total less the previous year-to-date total under the same concept. Usually this is Q4,
  the 10-K year less the Q3 nine months. The audit records each derivation.
- The subtraction is refused when only one total was revised from its first vintage, when
  the 10-K restated the prior year but the 10-Q did not, or when it gives negative revenue.
- A Q4 revenue may subtract a nine-month total tagged under another total-revenue concept
  (`Revenues`, `RevenueFromContractWithCustomerExcludingAssessedTax` or `…IncludingAssessedTax`)
  when no same-concept total exists, but only with evidence, known by the 10-K, that the two
  concepts are one measure that fiscal year. Either a filing reports both for one period of
  the year within 0.5%, or the 10-K's prior fiscal year under one concept is within 0.5% of
  its latest value under the other. A filing that reports both more than 0.5% apart for a
  period of the year blocks the bridge. The audit flags `revenue_concept_bridged` with the
  evidence, and `provenance.jsonl` names the subtracted concept under `bridged`. On the V0
  universe this recovers Alphabet's 2020 and 2021 Q4 and Pfizer's 2022 Q4 at their 10-Ks;
  Pfizer's 2020 Q4 stays missing, since the Upjohn spin-off recast its prior year.
- Each subtracted total must be its filing's own measure. If the 10-K (or the later 10-Q)
  reports a higher-ranked concept for the same period at a value more than 0.5% away, its
  concept is a different measure there, and nothing is derived from it. The same holds for
  the earlier total. Then the earlier filing's higher-ranked total is subtracted instead,
  but only when the 10-K shows its concept is that measure: every period of this or the
  prior fiscal year that the 10-K reports under its concept must match the other
  concept's latest value within 0.5%, and at least one must. Otherwise the quarter stays
  missing. The audit flags `<field>_ytd_concept_mismatch` either way, including when an
  older vintage stands. Union Pacific is the case: its 2019–2021 10-Qs tagged freight
  revenue as `RevenueFromContractWithCustomerExcludingAssessedTax` beside total `Revenues`,
  while its 10-Ks tagged total revenue under the contract concept. Subtracting freight nine
  months from a total year had overstated 2021 Q4 by about $1.1B. It had also written
  restated 2019 and 2020 Q4 vintages from the 2022 10-K.
- If earlier standalone quarters do not add up to the subtracted total, the year had a
  restatement. The derivation stands, since the totals share the newer basis. It is flagged.
  KO 2019, XOM 2019 and MRK 2021 Q4 revenue show this: the year-to-date totals reflect a
  recast (MRK's Organon spin-off), while the first quarter's 10-Q value does not.
- EPS and diluted shares are not additive. They are never derived. Since the SEC dropped
  quarterly data from 10-Ks in 2021, most Q4 EPS and all Q4 shares are missing.

### Vintages and availability

- Each filing that reports a quarter updates what was known about it. A new vintage is
  written whenever a value changes. The first is the original; it is never overwritten.
- `effective_timestamp` is the EDGAR acceptance time of the vintage's filing, joined on
  accession number from the submissions index. Filings accepted after 17:30 ET, or on a
  non-trading day, count from 06:00 ET on the next trading day. If an accession is
  missing from the index, its filing date bounds the time and a flag is raised.
- `retrieval_timestamp` is when the company facts file was downloaded.
- `source_id` is `CIK##########:start:end` for every vintage of a quarter.
- A filing that gives two values for one concept and period is unusable for that value.
- Diluted shares that disagree with net income / EPS by a factor of 300 or more are
  treated as a scale error and dropped. KO tagged shares in millions in four 10-Qs.

### Splits

The original vintage keeps per-share values as filed. Splits are detected where a later
filing restates a period's diluted shares by a plausible ratio, up to 50.
The first filing on the new basis starts a new epoch.
`split_basis` is `<company>:as-filed:x<factor>`, the shares per share of the company's
earliest XBRL filings, for example `cik-320193:as-filed:x28` after Apple's 2014 and 2020
splits. EPS or shares from an older epoch are never carried into a newer vintage.

Share restatements stay the primary evidence. Alphabet tags diluted shares for only 8 of
its quarters, so its 2022 20-for-1 split leaves no restatement. With `--prices` pointing at
a price run, splits that Alpaca lists back up the detection. A listed split agrees with a
detected one of the same ratio when its ex-date falls between the last old-basis and first
new-basis filings, give or take 7 days. A listed split that no restatement shows starts its
epoch at the first filing accepted on or after the ex-date, since statements issued after a
split present per-share amounts on the new basis; that filing already knew of the split.
A listed split that disagrees with a detected one is noted and the detected one is used.
Listed adjustments that are not split ratios (Honeywell's 2018 spin-offs, 1.011 and 1.032)
are ignored. Detected splits after the listing starts with no listed split are noted. The
notes are in `audit.jsonl` (kind `split`) and in `run.json` under `listed_splits`; each
split there has a `source`, `shares` or `listed`. On the V0 universe, every listed split
from 2017 matched a detected one with the same ratio, and its first filing on or after the
ex-date was the detected epoch's first filing, except Alphabet's, which is listed only.

Records with different `split_basis` values are not comparable. The pipeline rejects a
basis mismatch. To align them, a consumer must convert EPS and shares by the ratios in
`run.json`, label the result with the target basis, and make it effective no earlier than
the first new-basis filing. The collector does not do this.

### Limits

- On the pilot, 2016 to 2026, every issuer has revenue for every quarter, except IBM 2021
  Q4. The Kyndryl spin-off left IBM's annual and nine-month totals on different bases.
- Q4 EPS is missing for 5 to 10 of 42 to 44 quarters per company. KO and IBM tag no
  three-month Q4 EPS at all. Every four-quarter window contains a Q4, so only 129 of 352
  events since 2017 have four quarters of as-filed EPS. `financials.fundamentals` requires
  them.
- Gross profit is absent for SBUX and LLY and covers 5 quarters for CAT and NFLX.
  Operating income is absent for JNJ, LLY and IBM. The specification allows these margins
  to be dropped.
- The first filing on a new split basis can follow the earnings release by hours, and
  the release itself is not XBRL. Split epochs mark filings, not the split's effective date.

## Daily prices from Alpaca

This collector builds `market_prices` records for the universe and the benchmark SPY from
Alpaca's free market-data plan. It needs `APCA_API_KEY_ID` and `APCA_API_SECRET_KEY`,
read from the environment or `.env`, but only when an answer is not cached.

```sh
uv run --locked python -m qepred.prices data/raw/universe_v0.json data/raw/prices \
  --start 2017-06-01 --end 2026-12-21
```

The end is moved back to the last session whose close is more than 16 minutes old, since
the free plan withholds the latest 15 minutes of SIP data. Requests are half a second
apart, at most 120 a minute against the plan's 200. HTTP 429 is retried after a minute;
any other provider or network error stops the run and nothing is cached for it. Answers
are cached in `data/raw/prices/cache`, so a rerun with the same arguments sends no
requests. A full run from 2017-06-01 sends about 2,470 requests and takes about 30
minutes, almost all of them minute bars.

| Output | Content |
| --- | --- |
| `market_prices.jsonl` | One `Price` record per company and accepted session; SPY uses company `SPY` |
| `flags.jsonl` | Rejected bars, missing sessions and warnings, each with a reason |
| `provenance.json` | Every cache file used: request, retrieval time and SHA-256 |
| `run.json` | Arguments, request count, flag totals and per-ticker counts, gaps and splits |

### Rules

- Bars are `/v2/stocks/bars`, `timeframe=1Day`, `feed=sip`, `adjustment=raw`. IEX is never
  used. Closes and volumes are stored unadjusted: adjusted volume uses later splits.
- `effective_timestamp` is the session close from the XNYS calendar, including early
  closes. `retrieval_timestamp` is when the last page of the answer arrived. `source` is
  `alpaca-sip` and `source_id` is `bars/1Day/raw/<ticker>/<session>`.
- Splits come from `/v1/corporate-actions` and are checked against `adjustment=split`
  bars: a step of more than 0.5% in the raw/adjusted close ratio is a split. A split seen by
  only one source is still used and is flagged `split_sources_disagree`. A listed split
  whose raw close does not move by roughly its ratio is flagged `split_not_in_raw_prices`.
- `split_basis` is `<company>:raw:<n>`, where `n` counts splits since `--start` with an
  ex-date on or before the session. Prices on different bases are never combined, so a
  trailing window that spans a split stays missing (§14).
- Rejected, with no record: bars on non-XNYS days, bars with zero volume (filler), bars
  whose session had not closed when retrieved, and duplicate bars. A rejected or absent
  XNYS session is also listed as `missing_session`.
- Flagged, record kept: a daily close more than 1% from the close of the last one-minute
  bar before the session close (`close_differs_from_last_minute`); no such minute bar; a raw
  move of more than 40% on a non-split session (`jump_without_split`, a sign of a reused
  ticker). Every session is checked against the minute bar, all tickers in one request.

### Limits

- The minute bar is the last trade before the closing auction, not the official close. A
  flagged close may be right; flagged closes are kept rather than corrected.
- Unadjusted closes ignore dividends, so returns are price returns.
- Alpaca lists Honeywell's 2018 spin-offs (Garrett, Resideo) as forward splits of 1.011
  and 1.032, and a 1-for-2 reverse split with a new CUSIP on 2026-06-29 that the raw close
  does not show (232.21 to 227.80). Each still starts a new basis, which only leaves more
  windows missing. Other spin-offs, such as Merck's Organon, are not listed and are not
  breaks, so their returns include the spin-off drop.
- 28 closes differ from the last minute bar by over 1%, 20 of them in March 2020; 3
  sessions (2019-10-29, 2021-10-25, 2022-01-26) lack a minute bar for many tickers. The
  2017-06-01 to 2026-12-18 run found no zero-volume bars, missing sessions or jumps.
- The universe is currently listed companies only, so ticker reuse should not arise; the
  jump and gap checks would show it.

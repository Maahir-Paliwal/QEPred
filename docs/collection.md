# Collect free consensus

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

## Selection rules

- Releases come from SEC 8-K item 2.02 acceptance times, the first in any 45 days.
  A filing can trail the press release, and a preliminary announcement can precede
  the full one. Treat these times as provisional, not as `earnings_timestamp`.
- A capture must precede the close before the filing date, less five minutes, and be at
  most `--max-age-days` old (default 7). This is stricter than the V0 cutoff for
  after-close releases. Pages that already show the quarter's result are rejected.
- The time of the capture actually served is checked again after any redirect.
- Zero estimates with zero analysts are missing values. Both targets are required.
- Every release gets a row. Misses keep `status: missing` and their reasons.

## Limits

- The output is raw evidence, not `consensus_snapshots.jsonl`. Yahoo does not state
  whether EPS is GAAP or adjusted, and labels quarters by calendar month end. Resolve
  the basis, fiscal period and split vintage before normalizing.
- `layout: table` revenue is rounded to about four digits.
- Captures depend on who archived a page, so coverage favors popular companies and
  2018–2021. Report the selection effect with any result.
- Requests are serial with a five second pause. The run stops on HTTP 429 or 503.
  Do not run several copies at once. Check the source terms before wider use.

## Approved exception: undated Alpha Vantage consensus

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

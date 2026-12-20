---
name: financial-data-researcher
description: Find and compare financial data providers for required fields, historical coverage, and point-in-time suitability. Use when selecting or replacing a data source.
---

# Financial Data Researcher

Find the best data sources for a stated financial research need.

## Rules

- Translate the hypothesis into exact required fields, timestamps, frequency, history, and universe.
- Search official/free sources first, then low-cost APIs, then commercial sources.
- Prefer APIs, bulk files, and point-in-time datasets over web scraping.
- Verify historical depth, survivorship properties, revisions, licensing, rate limits, and timestamp precision.
- Distinguish “available today” from “historically available at the prediction time.”
- Never recommend a source based only on marketing claims; verify documentation and sample fields.
- Identify gaps explicitly.

## Output

For each required dataset report:

- required fields
- preferred source
- free/paid
- historical coverage
- point-in-time suitability
- access method
- major limitations
- fallback source

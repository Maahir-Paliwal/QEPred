import json
from datetime import UTC, date, datetime

from qepred.collect import Issuer
from qepred.sec_financials import gather
from qepred.wayback import Client
from tests.fixtures.companyfacts import FILINGS, Q4, base, facts_json, quarter


def test_gather_joins_acceptance_times_from_submissions(tmp_path):
    concepts = base()
    recent = {
        "accessionNumber": list(FILINGS),
        "acceptanceDateTime": [f"{at:%Y-%m-%dT%H:%M:%S}.000Z" for _, at in FILINGS.values()],
        "form": [form for form, _ in FILINGS.values()],
        "items": ["" for _ in FILINGS],
    }

    def web(url):
        if "companyfacts" in url:
            return url, json.dumps(facts_json(concepts)).encode()
        return url, json.dumps({"filings": {"recent": recent, "files": []}}).encode()

    client = Client(tmp_path, seconds=60, get=web, sleep=lambda _: None)
    result = gather(client, Issuer(company="c", ticker="T", cik=1), date(2014, 1, 1))
    q4 = quarter(result.original, Q4[1])
    assert q4.effective_timestamp == datetime(2020, 2, 21, 11, tzinfo=UTC)
    assert q4.retrieval_timestamp > q4.effective_timestamp
    assert q4.source_id == "CIK0000000001:2019-10-01:2019-12-31"
    # secfacts.periods supplied every 2019 quarter, so none fell back to the year-end rule.
    assert not [a for a in result.audit if a.kind == "flag" and a.fiscal_year == 2019]

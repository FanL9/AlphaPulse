"""Phase 6: quarter comparison, revisions from their own date, missing values, SEC evidence."""
from __future__ import annotations

import pandas as pd
import pytest

from factor_platform.earnings_compare import compare_facts, sec_filing_url

Q1, Q2, Q3, FY = ("2023-01-01", "2023-03-31"), ("2023-04-01", "2023-06-30"), ("2023-07-01", "2023-09-30"), ("2023-01-01", "2023-12-31")
H1, M9 = ("2023-01-01", "2023-06-30"), ("2023-01-01", "2023-09-30")


def _facts(rows) -> pd.DataFrame:
    """rows: (concept, (start, end), value, usable_from, accession, fiscal_period[, unit])"""
    out = []
    for c, (ps, pe), val, avail, acc, fp, *unit in rows:
        ps, pe, av = pd.Timestamp(ps), pd.Timestamp(pe), pd.Timestamp(avail)
        out.append({"security_id": "S", "concept": c, "p_start": ps, "p_end": pe, "dur": (pe - ps).days, "val": float(val), "avail": av,
                    "revision_seq": 1, "accession_number": acc, "form": "10-K" if fp == "FY" else "10-Q", "avail_delayed": False, "cik": 1069183,
                    "xbrl_tag": "T", "unit": unit[0] if unit else "USD", "filed_at": av.tz_localize("UTC"), "fiscal_year": 2023, "fiscal_period": fp,
                    "accepted_at": (av - pd.Timedelta(hours=3)).tz_localize("UTC")})
    return pd.DataFrame(out).sort_values("avail", kind="mergesort").reset_index(drop=True)


BASE = [
    ("revenue", Q1, 100, "2023-05-02", "a-1", "Q1"), ("cfo", Q1, 10, "2023-05-02", "a-1", "Q1"),
    ("revenue", Q2, 110, "2023-08-02", "a-2", "Q2"), ("revenue", H1, 210, "2023-08-02", "a-2", "Q2"), ("cfo", H1, 25, "2023-08-02", "a-2", "Q2"),
    ("revenue", Q3, 120, "2023-11-02", "a-3", "Q3"), ("revenue", M9, 333, "2023-11-02", "a-3", "Q3"), ("cfo", M9, 45, "2023-11-02", "a-3", "Q3"),
    ("revenue", Q2, 113, "2023-11-02", "a-3", "Q3"),                                    # Q2 restated inside the Q3 report
    ("revenue", FY, 470, "2024-02-20", "a-4", "FY"), ("cfo", FY, 70, "2024-02-20", "a-4", "FY"),
]


def _get(res, metric, basis="quarter"):
    return next(m for m in res["metrics"] if m["metric"] == metric and m["basis"] == basis)


def test_default_quarters_follow_what_was_disclosed():
    f = _facts(BASE)
    for day, cur, prv in (("2023-11-01", "2023-06-30", "2023-03-31"), ("2023-11-02", "2023-09-30", "2023-06-30"), ("2024-02-20", "2023-12-31", "2023-09-30")):
        p = compare_facts(f, pd.Timestamp(day))["periods"]
        assert (p["current"]["quarter_end"], p["comparison"]["quarter_end"]) == (cur, prv)
    assert compare_facts(f, pd.Timestamp("2023-05-01")) is None


def test_revision_applies_only_from_its_usable_date_and_is_not_hinted_earlier():
    f = _facts(BASE)
    before = _get(compare_facts(f, pd.Timestamp("2023-11-01")), "revenue")["current"]
    assert before["value"] == 110 and not before["revised"] and len(before["versions"]) == 1
    truncated = compare_facts(f[f["avail"] <= "2023-11-01"], pd.Timestamp("2023-11-01"))
    assert compare_facts(f, pd.Timestamp("2023-11-01")) == truncated                       # later rows change nothing

    after = _get(compare_facts(f, pd.Timestamp("2023-11-02")), "revenue")["comparison"]
    assert after["value"] == 113 and after["revised"]
    assert after["first_disclosed"]["value"] == 110 and after["first_disclosed"]["usable_from"] == "2023-08-02"
    assert [(v["kind"], v["value"], v["sources"][0]["accession_number"]) for v in after["versions"]] == [("first", 110, "a-2"), ("revised", 113, "a-3")]


def test_derived_quarter_links_both_sources_and_ytd_stays_separate():
    r = compare_facts(_facts(BASE), pd.Timestamp("2023-11-02"))
    cfo = _get(r, "cfo")
    assert cfo["current"]["value"] == 20 and cfo["current"]["method"] == "derived" and cfo["current"]["period_start"] == "2023-07-01"
    assert [(s["accession_number"], s["value"]) for s in cfo["current"]["latest"]["sources"]] == [("a-3", 45), ("a-2", 25)]
    assert cfo["change"] == {"absolute": 5, "pct": pytest.approx(5 / 15), "note": None}
    ytd = _get(r, "cfo", "ytd")
    assert ytd["current"]["value"] == 45 and ytd["current"]["period_start"] == "2023-01-01"
    assert ytd["change"]["absolute"] is None and "273 and 181 days" in ytd["change"]["note"]
    assert cfo["current"]["latest"]["sources"][0]["url"] == sec_filing_url(1069183, "a-3")


def test_missing_values_are_marked_not_guessed():
    r = compare_facts(_facts(BASE), pd.Timestamp("2023-11-02"))
    ni = _get(r, "net_income")
    assert ni["current"]["value"] is None and ni["current"]["missing_reason"] and ni["change"]["absolute"] is None

    only_fy = _facts([x for x in BASE if x[4] != "a-3"])                                    # the nine-month report is absent
    r = compare_facts(only_fy, pd.Timestamp("2024-02-20"))
    assert r["periods"]["comparison"] is None                                              # never silently falls back to Q2
    q4 = _get(r, "revenue")["current"]
    assert q4["value"] is None and "cumulative" in q4["missing_reason"]
    assert _get(r, "revenue", "ytd")["current"]["value"] == 470


def test_mis_tagged_full_year_never_yields_negative_revenue():
    f = _facts(BASE + [("revenue", FY, 100, "2024-05-07", "a-5", "Q1")])                    # a Q1 figure tagged as the full year
    q4 = _get(compare_facts(f, pd.Timestamp("2024-05-07")), "revenue")["current"]
    assert q4["value"] is None and "mis-tagged" in q4["missing_reason"]
    assert [v["kind"] for v in q4["versions"]] == ["first", "unusable"]
    assert _get(compare_facts(f, pd.Timestamp("2024-05-07")), "revenue", "ytd")["current"]["latest"]["large_change"]


def test_year_ago_mode_and_currency_mismatch():
    f = _facts(BASE + [("revenue", ("2022-07-01", "2022-09-30"), 90, "2022-11-02", "b-3", "Q3", "EUR"), ("cfo", ("2022-01-01", "2022-09-30"), 30, "2022-11-02", "b-3", "Q3")])
    r = compare_facts(f, pd.Timestamp("2023-11-02"), "yoy")
    assert r["periods"]["comparison"]["quarter_end"] == "2022-09-30"
    assert "currencies" in _get(r, "revenue")["change"]["note"]
    assert _get(r, "cfo", "ytd")["change"]["absolute"] == 15                               # same-length year-to-date periods compare


def test_real_axon_restatement_through_the_api():
    """Axon's 10-Q accepted 2024-11-07 20:45 ET restated Q2 2024; it is usable from the 2024-11-08 session."""
    from fastapi.testclient import TestClient

    from backend.main import app

    c = TestClient(app)
    q2 = {}
    for day, side in (("2024-11-07", "current"), ("2024-11-08", "comparison")):
        r = c.get("/api/research/earnings-compare", params={"ticker": "axon", "as_of": day})
        assert r.status_code == 200
        body = r.json()
        assert body["periods"][side]["quarter_end"] == "2024-06-30"
        q2[day] = {m["metric"]: m[side] for m in body["metrics"] if m["basis"] == "quarter"}
    old, new = q2["2024-11-07"], q2["2024-11-08"]
    assert (old["revenue"]["value"], new["revenue"]["value"]) == (504_099_000, 503_236_000)
    assert (old["net_income"]["value"], new["net_income"]["value"]) == (40_797_000, 41_473_000)
    assert not old["revenue"]["revised"] and new["revenue"]["first_disclosed"]["value"] == 504_099_000
    src = new["revenue"]["latest"]["sources"][0]
    assert src["accession_number"] == "0001069183-24-000061"
    assert src["url"] == "https://www.sec.gov/Archives/edgar/data/1069183/000106918324000061/0001069183-24-000061-index.htm"
    assert len(new["cfo"]["latest"]["sources"]) == 2

    assert c.get("/api/research/earnings-compare", params={"ticker": "NOSUCH"}).status_code == 404
    assert c.get("/api/research/earnings-compare", params={"ticker": "AAPL", "as_of": "2099-01-01"}).status_code == 422
    assert c.get("/api/research/earnings-compare", params={"ticker": "AAPL", "as_of": "2024-02-31"}).status_code == 422

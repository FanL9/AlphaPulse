"""Phase 5 tests: earnings-event timing, restatement handling, zero look-ahead, and news event hygiene.

All tests use synthetic data except `test_real_lake_versions_respect_time_order`, which checks the
versions file written by `python -m factor_platform.phase5_event_study` when it exists.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

from factor_platform import event_features as ev
from pit_data import news_events as ne
from pit_data.calendar import classify_disclosure

SID = "SEC_US_TEST"
QEND = {1: "03-31", 2: "06-30", 3: "09-30", 4: "12-31"}


def _bday(ts: pd.Timestamp) -> str:
    return (ts + pd.offsets.BDay(0)).strftime("%Y-%m-%d")


def _ni(k: int) -> float:
    return 100.0 + 5.0 * k + (k % 3) * 7.0


def _rev(k: int) -> float:
    return 1000.0 * (1.02 ** k) + (k % 4) * 10.0


def _cfo_q(k: int) -> float:
    return 150.0 + 3.0 * k + (k % 2) * 11.0


def _synthetic_facts(years=range(2015, 2021)) -> pd.DataFrame:
    """Calendar-year filer: 10-Q direct quarters (Q1-Q3), 9M YTD, 10-K FY; CFO reported YTD only."""
    rows = []
    k = 0
    for y in years:
        ytd_cfo = 0.0
        ytd_ni = ytd_rev = 0.0
        for q in (1, 2, 3, 4):
            p_end = pd.Timestamp(f"{y}-{QEND[q]}")
            q_start = pd.Timestamp(f"{y}-01-01") if q == 1 else pd.Timestamp(f"{y}-{QEND[q - 1]}") + pd.Timedelta(days=1)
            form = "10-K" if q == 4 else "10-Q"
            avail = _bday(p_end + pd.Timedelta(days=60 if q == 4 else 40))
            acc = f"ACC-{y}-Q{q}"
            ni, rv, cf = _ni(k), _rev(k), _cfo_q(k)
            ytd_ni += ni
            ytd_rev += rv
            ytd_cfo += cf
            base = {"security_id": SID, "form": form, "accession_number": acc, "available_trade_date": avail, "revision_seq": 1}
            if q < 4:
                rows.append({**base, "concept": "net_income", "period_start": q_start, "period_end": p_end, "value": ni})
                rows.append({**base, "concept": "revenue", "period_start": q_start, "period_end": p_end, "value": rv})
            if q == 3:
                rows.append({**base, "concept": "net_income", "period_start": f"{y}-01-01", "period_end": p_end, "value": ytd_ni})
                rows.append({**base, "concept": "revenue", "period_start": f"{y}-01-01", "period_end": p_end, "value": ytd_rev})
            if q == 4:
                rows.append({**base, "concept": "net_income", "period_start": f"{y}-01-01", "period_end": p_end, "value": ytd_ni})
                rows.append({**base, "concept": "revenue", "period_start": f"{y}-01-01", "period_end": p_end, "value": ytd_rev})
            rows.append({**base, "concept": "cfo", "period_start": f"{y}-01-01", "period_end": p_end, "value": ytd_cfo})
            rows.append({**base, "concept": "assets", "period_start": None, "period_end": p_end, "value": 10_000.0 + 50 * k})
            k += 1
    df = pd.DataFrame(rows)
    df["period_start"] = pd.to_datetime(df["period_start"]).dt.strftime("%Y-%m-%d")
    df["period_end"] = pd.to_datetime(df["period_end"]).dt.strftime("%Y-%m-%d")
    return df


def _versions(raw: pd.DataFrame) -> pd.DataFrame:
    return ev.build_earnings_feature_versions(ev.prepare_fact_rows(raw))


def _panel_dates() -> pd.DatetimeIndex:
    return pd.bdate_range("2015-01-01", "2021-06-30")


# ----------------------------------------------------------------------------------- quarter algebra
def test_ytd_differencing_recovers_single_quarters():
    facts = ev.prepare_fact_rows(_synthetic_facts())
    cfo = facts[facts["concept"] == "cfo"].drop_duplicates(["p_start", "p_end"], keep="last")
    q = ev.derive_quarters(cfo)
    # 6 years x 4 quarters, every quarter recovered from YTD differences (Q1 is a direct 90-day fact)
    assert len(q) == 24
    np.testing.assert_allclose(q["val"].to_numpy(), [_cfo_q(k) for k in range(24)])
    ni = ev.derive_quarters(facts[facts["concept"] == "net_income"])
    np.testing.assert_allclose(ni["val"].to_numpy(), [_ni(k) for k in range(24)])  # Q4 = FY - 9M


def test_feature_values_match_hand_computation():
    v = _versions(_synthetic_facts())
    q_end = pd.Timestamp("2019-12-31")
    row = v[(v["quarter_end"] == q_end) & (~v["is_revision"])].iloc[0]
    k = 19
    diffs = [_ni(j) - _ni(j - 4) for j in range(4, k + 1)]
    sue = diffs[-1] / np.std(diffs[:-1][-8:], ddof=1)
    assert row["ev_earn_sue"] == pytest.approx(np.clip(sue, -10, 10))
    accel = (_rev(k) / _rev(k - 4) - 1) - (_rev(k - 1) / _rev(k - 5) - 1)
    assert row["ev_rev_accel"] == pytest.approx(accel)
    cfo = (_cfo_q(k) - _cfo_q(k - 4)) / (10_000.0 + 50 * k)
    assert row["ev_cfo_yoy"] == pytest.approx(cfo)
    assert row["first_form"] == "10-K" and row["event_date"] == row["knowledge_date"]


# ----------------------------------------------------------------------------------- zero look-ahead
def test_future_facts_never_change_past_features():
    raw = _synthetic_facts()
    cut = pd.Timestamp("2018-06-15")
    dates = _panel_dates()
    secs = [SID]
    base = ev.feature_versions_to_panel(_versions(raw), dates, secs)

    future = raw.copy()
    late = pd.to_datetime(future["available_trade_date"]) > cut
    future.loc[late, "value"] = future.loc[late, "value"] * -37.0  # corrupt every future filing
    # plus a wild future restatement of an OLD quarter, published after the cut-off
    restate = raw[(raw["concept"] == "net_income") & (raw["period_end"] == "2017-06-30") & (raw["form"] == "10-Q")].copy()
    restate[["value", "available_trade_date", "revision_seq", "accession_number"]] = [9e9, "2019-02-01", 2, "ACC-RESTATE"]
    pert = ev.feature_versions_to_panel(_versions(pd.concat([future, restate], ignore_index=True)), dates, secs)

    past = dates <= cut
    for fid in ev.FEATURE_IDS:
        pdt.assert_frame_equal(base[fid].loc[past], pert[fid].loc[past])
    # and the future really did change (the test would be vacuous otherwise)
    assert not base["ev_earn_sue"].loc[~past].equals(pert["ev_earn_sue"].loc[~past])


def test_truncated_history_equals_full_history_as_of():
    raw = _synthetic_facts()
    full = _versions(raw)
    for cut in ("2017-05-10", "2018-11-09", "2020-03-02"):
        c = pd.Timestamp(cut)
        trunc = _versions(raw[pd.to_datetime(raw["available_trade_date"]) <= c])
        a = full[full["knowledge_date"] <= c].reset_index(drop=True)
        pdt.assert_frame_equal(a, trunc.reset_index(drop=True))


def test_event_date_and_knowledge_date_order():
    v = _versions(_synthetic_facts())
    assert (v["event_date"] <= v["knowledge_date"]).all()
    assert (v["quarter_end"] < v["event_date"]).all()


def test_feature_not_visible_before_first_session():
    raw = _synthetic_facts()
    v = _versions(raw)
    dates = _panel_dates()
    m = ev.feature_versions_to_panel(v, dates, [SID])["ev_earn_sue"][SID]
    first = v[v["quarter_end"] == pd.Timestamp("2018-03-31")]["event_date"].iloc[0]
    prev_day = dates[dates < first][-1]
    # the day before the 10-Q session still shows the previous quarter (2017-12-31) value
    prev_q = v[(v["quarter_end"] == pd.Timestamp("2017-12-31"))]["ev_earn_sue"].iloc[-1]
    assert m.loc[prev_day] == pytest.approx(prev_q)
    new_q = v[v["quarter_end"] == pd.Timestamp("2018-03-31")]["ev_earn_sue"].iloc[0]
    assert m.loc[first] == pytest.approx(new_q)


# ----------------------------------------------------------------------------------- restatements
def test_restatement_creates_new_version_and_keeps_original():
    raw = _synthetic_facts()
    # Restate the year-ago quarter (2018-Q2) of the 2019-Q2 event, published one month after the event
    target = raw[(raw["concept"] == "net_income") & (raw["period_end"] == "2018-06-30") & (raw["form"] == "10-Q")].copy()
    target[["value", "available_trade_date", "revision_seq", "accession_number"]] = [_ni(13) - 40.0, "2019-09-10", 2, "ACC-AMEND"]
    target["form"] = "10-Q/A"
    v = _versions(pd.concat([raw, target], ignore_index=True))
    chain = v[v["quarter_end"] == pd.Timestamp("2019-06-30")]
    assert len(chain) == 2
    orig, revd = chain.iloc[0], chain.iloc[1]
    assert not orig["is_revision"] and revd["is_revision"]
    assert revd["knowledge_date"] == pd.Timestamp("2019-09-10")
    assert orig["event_date"] == revd["event_date"]  # event identity is the first disclosure
    assert revd["ev_earn_sue"] > orig["ev_earn_sue"]  # lower base year -> larger YoY change
    assert "ACC-AMEND" in revd["source_accessions"]

    dates = _panel_dates()
    sue = ev.feature_versions_to_panel(v, dates, [SID])["ev_earn_sue"][SID]
    assert sue.loc["2019-09-09"] == pytest.approx(orig["ev_earn_sue"])
    assert sue.loc["2019-09-10"] == pytest.approx(revd["ev_earn_sue"])


def test_first_reported_value_kept_when_later_filing_repeats_it():
    raw = _synthetic_facts()
    dup = raw[(raw["concept"] == "net_income") & (raw["period_end"] == "2018-03-31")].copy()
    dup["available_trade_date"], dup["accession_number"] = "2019-05-10", "ACC-COMPARATIVE"
    v1, v2 = _versions(raw), _versions(pd.concat([raw, dup], ignore_index=True))
    pdt.assert_frame_equal(
        v1.drop(columns=["source_accessions"]).reset_index(drop=True),
        v2.drop(columns=["source_accessions"]).reset_index(drop=True),
    )


# ----------------------------------------------------------------------------------- calendar
@pytest.mark.parametrize(
    "published_utc, session, trade_date",
    [
        ("2024-05-03T20:05:00Z", "after_hours", "2024-05-06"),  # Friday after 16:00 ET -> Monday
        ("2024-05-02T12:00:00Z", "pre_market", "2024-05-02"),
        ("2024-07-03T17:30:00Z", "after_hours", "2024-07-05"),  # 13:30 ET after the 13:00 early close; July 4 closed
        ("2024-03-29T14:00:00Z", "non_trading_day", "2024-04-01"),  # Good Friday
        ("2024-11-30T15:00:00Z", "non_trading_day", "2024-12-02"),  # Saturday
    ],
)
def test_nyse_calendar_availability(published_utc, session, trade_date):
    sess, _, day = classify_disclosure(published_utc)
    assert sess == session
    assert pd.Timestamp(day).strftime("%Y-%m-%d") == trade_date


def test_consensus_surprise_uses_only_prior_estimates():
    ann = pd.Timestamp("2024-05-02T20:30:00Z")
    cons = pd.DataFrame(
        {"available_from": ["2024-04-20T00:00:00Z", "2024-05-02T21:00:00Z"], "estimate": [1.00, 1.50]}
    )
    assert ev.consensus_surprise(1.20, ann, cons) == pytest.approx(0.20)
    assert np.isnan(ev.consensus_surprise(1.20, ann, cons.iloc[1:]))
    assert np.isnan(ev.consensus_surprise(1.20, ann, None))


def test_event_features_expire_and_decay():
    v = _versions(_synthetic_facts(range(2015, 2019)))
    dates = pd.bdate_range("2015-01-01", "2020-12-31")
    mats = ev.feature_versions_to_panel(v, dates, [SID])
    last_event = v["event_date"].max()
    pos = dates.get_loc(last_event)
    assert np.isfinite(mats["ev_earn_sue"][SID].iloc[pos + ev.MAX_EVENT_AGE_DAYS])
    assert np.isnan(mats["ev_earn_sue"][SID].iloc[pos + ev.MAX_EVENT_AGE_DAYS + 1])
    fresh, sue = mats["ev_earn_sue_fresh"][SID].iloc[pos + 21], mats["ev_earn_sue"][SID].iloc[pos + 21]
    assert fresh == pytest.approx(sue * np.exp(-1.0), rel=1e-5)


# ----------------------------------------------------------------------------------- news hygiene
def _news(rows: list[dict]) -> pd.DataFrame:
    base = {
        "story_cluster_id": None, "is_canonical": True, "summary": "", "publisher": "Finnhub",
        "revised_at": pd.NaT, "is_backfill": True, "source": "test", "data_version": "t",
    }
    out = []
    for i, r in enumerate(rows):
        d = {**base, "news_id": f"n{i}", "url": f"https://x/{i}", **r}
        for c in ("published_at", "available_from", "event_time", "ingested_at"):
            d.setdefault(c, d.get("published_at"))
        out.append(d)
    df = pd.DataFrame(out)
    for c in ("published_at", "available_from", "event_time", "ingested_at"):
        df[c] = pd.to_datetime(df[c], utc=True)
    return df


def test_news_dedup_mapping_and_availability():
    raw = _news(
        [
            {"security_id": "S1", "ticker_raw": "ABC", "headline": "ABC posts record Q3 earnings", "published_at": "2026-10-20T21:00:00Z"},
            {"security_id": "S1", "ticker_raw": "ABC", "headline": "UPDATE 1-ABC posts record Q3 earnings", "published_at": "2026-10-20T21:30:00Z"},
            {"security_id": "S1", "ticker_raw": "ABC", "headline": "ABC reprint", "published_at": "2026-10-20T22:00:00Z", "is_canonical": False},
            {"security_id": "S1", "ticker_raw": "ABC", "headline": "dup url", "published_at": "2026-10-21T13:00:00Z", "url": "https://x/0"},
            {"security_id": "S1", "ticker_raw": "OLD", "headline": "ABC old ticker story", "published_at": "2026-10-21T14:00:00Z"},
            {"security_id": "MACRO", "ticker_raw": "MACRO", "headline": "Fed holds rates", "published_at": "2026-10-21T18:00:00Z"},
            {"security_id": "S1", "ticker_raw": "ABC", "headline": "leaky", "published_at": "2026-10-22T15:00:00Z", "available_from": "2026-10-22T14:00:00Z"},
        ]
    )
    dd, audit = ne.dedup_news(raw)
    assert audit["company_rows"] == 6 and len(dd) == 3  # reprint, same-day UPDATE and repeated URL removed
    sm = pd.DataFrame(
        [
            {"security_id": "S1", "ticker": "OLD", "valid_from": "2000-01-01", "valid_to": "2020-01-01"},
            {"security_id": "S1", "ticker": "ABC", "valid_from": "2020-01-02", "valid_to": None},
        ]
    )
    mapped, maudit = ne.validate_mapping(dd, sm, pd.DataFrame({"security_id": ["S1"]}))
    assert maudit.get("ticker_outside_validity") == 1 and len(mapped) == 2
    ok, aaudit = ne.validate_availability(mapped)
    assert aaudit["available_before_published"] == 1 and len(ok) == 1
    r = ok.iloc[0]
    assert r["disclosure_session"] == "after_hours" and r["available_trade_date"] == pd.Timestamp("2026-10-21")


def test_earnings_news_classifier_excludes_previews():
    assert ne.classify_earnings_news("Acme beats estimates as Q3 revenue jumps 20%")
    assert ne.classify_earnings_news("Acme reports third-quarter results")
    assert not ne.classify_earnings_news("Acme earnings preview: what to expect")
    assert not ne.classify_earnings_news("Acme set to report Q3 earnings next week")
    assert not ne.classify_earnings_news("Acme names new CFO")


def test_sec_verification_window_and_event_return_timing():
    sessions = pd.bdate_range("2026-10-01", "2026-11-30")
    events = pd.DataFrame(
        {"news_id": ["a", "b"], "security_id": ["S1", "S2"], "available_trade_date": [pd.Timestamp("2026-10-21")] * 2,
         "published_at": pd.to_datetime(["2026-10-20T21:00:00Z"] * 2)}
    )
    filings = pd.DataFrame(
        {"security_id": ["S1", "S2"], "form": ["8-K", "8-K"], "accession_number": ["A1", "A2"],
         "available_trade_date": ["2026-10-20", "2026-10-28"]}
    )
    out = ne.verify_against_sec(events, filings, sessions)
    assert out["sec_verified"].tolist() == [True, False]  # S2's filing is 5 sessions later
    assert out.loc[0, "sec_session_offset"] == -1

    idx = pd.bdate_range("2026-10-15", "2026-11-10")
    o = pd.DataFrame({"S1": np.linspace(100, 126, len(idx)), "SPY": 100.0}, index=idx)
    c = o + 0.5
    car = ne.event_returns(out.iloc[:1], o, c, o["SPY"], c["SPY"])
    t = idx.get_loc(pd.Timestamp("2026-10-21"))
    expected = o["S1"].iloc[t + 6] / o["S1"].iloc[t + 1] - 1.0  # open T+1 -> open T+6, SPY flat
    assert car.loc[0, "car_open_5d"] == pytest.approx(expected)


# ----------------------------------------------------------------------------------- real lake
def test_real_lake_versions_respect_time_order():
    root = Path(__file__).resolve().parents[2] / "data" / "lake" / "features" / "earnings_events"
    files = sorted(root.glob("*/earnings_feature_versions.parquet"))
    if not files:
        pytest.skip("Phase 5 study has not been run yet")
    v = pd.read_parquet(files[-1])
    assert (v["event_date"] <= v["knowledge_date"]).all()
    assert (v["quarter_end"] < v["event_date"]).all()
    assert v["is_revision"].eq(v["knowledge_date"] > v["event_date"]).all()
    assert not v.duplicated(["security_id", "knowledge_date"]).any()


def test_acceptance_timestamp_can_only_delay_a_fact():
    raw = _synthetic_facts()
    q = raw[(raw["accession_number"] == "ACC-2018-Q1")]
    stored = pd.Timestamp(q["available_trade_date"].iloc[0])
    sessions = pd.Series(
        {
            "ACC-2018-Q1": stored + pd.offsets.BDay(3),  # acceptance later than stored -> delayed
            "ACC-2018-Q2": pd.Timestamp("2018-07-02"),  # acceptance EARLIER than stored -> ignored
        }
    )
    f = ev.prepare_fact_rows(raw, acceptance_sessions=sessions)
    assert (f.loc[f["accession_number"] == "ACC-2018-Q1", "avail"] == stored + pd.offsets.BDay(3)).all()
    q2_stored = pd.Timestamp(raw.loc[raw["accession_number"] == "ACC-2018-Q2", "available_trade_date"].iloc[0])
    assert (f.loc[f["accession_number"] == "ACC-2018-Q2", "avail"] == q2_stored).all()
    assert f["avail_delayed"].sum() == (raw["accession_number"] == "ACC-2018-Q1").sum()


def test_research_route_event_study():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from backend.research_routes import router

    app = FastAPI()
    app.include_router(router)
    r = TestClient(app).get("/api/research/event-study")
    assert r.status_code == 200
    assert "available" in r.json()

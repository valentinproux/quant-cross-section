import datetime as dt

import pandas as pd
import pytest

from qcs.data.identifiers import (
    build_ticker_cik_map,
    coverage_by_year,
    current_ticker_map,
    load_overrides,
    periodic_filing_dates,
    ticker_to_cik,
)

TODAY = pd.Timestamp("2026-11-30")
WSTART = pd.Timestamp("2009-01-01")
T = pd.Timestamp


def test_current_ticker_map_normalizes_and_rejects_conflicts():
    data = {"0": {"cik_str": 1, "ticker": "BRK.B", "title": "x"}}
    assert current_ticker_map(data) == {"BRK-B": 1}
    data["1"] = {"cik_str": 2, "ticker": "BRK-B", "title": "y"}
    with pytest.raises(ValueError, match="deux CIK"):
        current_ticker_map(data)


def test_periodic_filing_dates_keeps_only_periodic_forms():
    block = {
        "form": ["4", "10-Q", "8-K", "10-K/A", "10-K"],
        "filingDate": ["2020-01-01", "2020-05-01", "2020-06-01", "2020-07-01", "2021-02-01"],
    }
    assert periodic_filing_dates([block]) == [
        dt.date(2020, 5, 1),
        dt.date(2020, 7, 1),
        dt.date(2021, 2, 1),
    ]


def _intervals(rows):
    return pd.DataFrame(rows, columns=["ticker", "start", "end"])


def _empty_overrides():
    return pd.DataFrame(columns=["ticker", "start", "cik", "source"])


def test_reused_ticker_is_rejected():
    # « S » = Sprint jusqu'en 2013 ; aujourd'hui « S » = une société cotée depuis 2021.
    intervals = _intervals([("S", T("2005-01-03"), T("2013-07-09"))])
    filings = {999: [dt.date(2021, 8, 1), dt.date(2022, 3, 1)]}
    m = build_ticker_cik_map(intervals, {"S": 999}, filings.get, _empty_overrides(), TODAY, WSTART)
    assert m.loc[0, "status"] == "rejected"
    assert pd.isna(m.loc[0, "cik"])


def test_current_ticker_accepted_when_active_during_interval():
    intervals = _intervals([("AAPL", T("2005-01-03"), pd.NaT)])
    filings = {320193: [dt.date(2009, 2, 1), dt.date(2026, 10, 31)]}
    m = build_ticker_cik_map(
        intervals, {"AAPL": 320193}, filings.get, _empty_overrides(), TODAY, WSTART
    )
    assert m.loc[0, "status"] == "sec_current"
    assert m.loc[0, "cik"] == 320193


def test_unknown_ticker_kept_as_unresolved_not_dropped():
    intervals = _intervals([("GONE", T("2010-01-04"), T("2012-01-03"))])
    m = build_ticker_cik_map(intervals, {}, lambda c: [], _empty_overrides(), TODAY, WSTART)
    assert len(m) == 1
    assert m.loc[0, "status"] == "unresolved"


def test_override_wins_and_requires_source(tmp_path):
    p = tmp_path / "ov.csv"
    p.write_text(
        "# commentaire\nticker,start,cik,source\nFB,2012-12-24,1326801,https://sec.gov/x\n"
    )
    ov = load_overrides(p)
    intervals = _intervals([("FB", T("2012-12-24"), T("2022-06-09"))])
    m = build_ticker_cik_map(intervals, {}, lambda c: [], ov, TODAY, WSTART)
    assert (m.loc[0, "status"], m.loc[0, "cik"]) == ("override", 1326801)

    p.write_text("ticker,start,cik,source\nFB,2012-12-24,1326801,\n")
    with pytest.raises(ValueError, match="source"):
        load_overrides(p)


def test_ticker_to_cik_respects_dates_and_reuse():
    # Même ticker, deux entreprises à deux époques.
    m = pd.DataFrame(
        {
            "ticker": ["AAL", "AAL"],
            "start": [T("1996-01-02"), T("2015-03-23")],
            "end": [T("1997-01-15"), pd.NaT],
            "cik": pd.array([111, 6201], dtype="Int64"),
            "status": ["override", "sec_current"],
            "source": ["s", "s"],
        }
    )
    assert ticker_to_cik(m, "AAL", "1996-06-30") == 111
    assert ticker_to_cik(m, "AAL", "1997-01-15") is None  # borne de fin exclue
    assert ticker_to_cik(m, "AAL", "2020-06-30") == 6201


def test_overlapping_intervals_rejected():
    intervals = _intervals(
        [("X", T("2010-01-04"), T("2012-01-03")), ("X", T("2011-01-03"), pd.NaT)]
    )
    with pytest.raises(ValueError, match="chevauchent"):
        build_ticker_cik_map(intervals, {}, lambda c: [], _empty_overrides(), TODAY, WSTART)


def test_coverage_by_year():
    snaps = pd.DataFrame({"date": [T("2010-12-31")] * 2, "ticker": ["AAPL", "GONE"]})
    m = pd.DataFrame(
        {
            "ticker": ["AAPL", "GONE"],
            "start": [T("2000-01-03")] * 2,
            "end": [pd.NaT] * 2,
            "cik": pd.array([320193, pd.NA], dtype="Int64"),
            "status": ["sec_current", "unresolved"],
            "source": ["", ""],
        }
    )
    cov = coverage_by_year(m, snaps)
    assert cov.loc[0, "coverage"] == 0.5


def test_ticker_taken_over_by_newer_company_rejected():
    # Cas IR : membre depuis 2010 sous IR (Ingersoll-Rand plc). Depuis 2020, IR désigne
    # une autre société, active seulement à la fin de l'intervalle → rejet.
    intervals = _intervals([("IR", T("2010-11-17"), pd.NaT)])
    newer = {1: [dt.date(2017, 3, 1), dt.date(2020, 5, 1), dt.date(2026, 11, 1)]}
    m = build_ticker_cik_map(intervals, {"IR": 1}, newer.get, _empty_overrides(), TODAY, WSTART)
    assert m.loc[0, "status"] == "rejected"


def test_activity_checked_from_window_start_for_old_intervals():
    # Membre depuis 1996 : on vérifie l'activité au début de la fenêtre d'étude (2009).
    intervals = _intervals([("AAPL", T("1996-01-02"), pd.NaT)])
    filings = {320193: [dt.date(2009, 1, 20), dt.date(2026, 10, 31)]}
    m = build_ticker_cik_map(
        intervals, {"AAPL": 320193}, filings.get, _empty_overrides(), TODAY, WSTART
    )
    assert m.loc[0, "status"] == "sec_current"

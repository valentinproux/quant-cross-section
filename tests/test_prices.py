import datetime as dt

import numpy as np
import pandas as pd
import pytest

from qcs.data.price_quality import quality_report
from qcs.data.prices import add_derived, flag_illiquid, parse_chart, price_validity

NY_OPEN_UTC = {  # 9h30 à New York, en UTC (heure d'été : 13h30, d'hiver : 14h30)
    "2020-08-27": 1598535000,
    "2020-08-28": 1598621400,
    "2020-08-31": 1598880600,
    "2020-09-01": 1598967000,
}


def chart(closes, *, adj=None, dividends=None, splits=None, dates=None):
    dates = dates or list(NY_OPEN_UTC)
    ts = [NY_OPEN_UTC[d] for d in dates]
    events = {}
    if dividends:
        events["dividends"] = {
            str(NY_OPEN_UTC[d]): {"amount": a, "date": NY_OPEN_UTC[d]} for d, a in dividends.items()
        }
    if splits:
        events["splits"] = {
            str(NY_OPEN_UTC[d]): {"date": NY_OPEN_UTC[d], "numerator": n, "denominator": 1.0}
            for d, n in splits.items()
        }
    return {
        "chart": {
            "result": [
                {
                    "meta": {"exchangeTimezoneName": "America/New_York"},
                    "timestamp": ts,
                    "events": events,
                    "indicators": {
                        "quote": [
                            {
                                "open": closes,
                                "high": [c * 1.01 if c else None for c in closes],
                                "low": [c * 0.99 if c else None for c in closes],
                                "close": closes,
                                "volume": [1000] * len(closes),
                            }
                        ],
                        "adjclose": [{"adjclose": adj or closes}],
                    },
                }
            ],
            "error": None,
        }
    }


def test_parse_dates_are_new_york_session_dates():
    df = parse_chart(chart([10.0, 11.0, 12.0, 13.0]))
    assert list(df["date"].dt.date.astype(str)) == list(NY_OPEN_UTC)


def test_no_data_payloads_give_empty_frame():
    assert parse_chart({"chart": {"result": None, "error": {"code": "Not Found"}}}).empty
    assert add_derived(parse_chart({})).empty


def test_null_rows_dropped():
    df = parse_chart(chart([10.0, None, 12.0, 13.0]))
    assert len(df) == 3


def test_total_return_includes_dividend():
    df = add_derived(parse_chart(chart([100.0, 99.0, 99.0, 99.0], dividends={"2020-08-28": 2.0})))
    # (99 + 2) / 100 - 1 = 1 %
    assert df.loc[1, "ret"] == pytest.approx(0.01)
    assert np.isnan(df.loc[0, "ret"])


def test_split_is_neutral_and_raw_close_is_reconstructed():
    # Prix déjà ajustés du split 4:1 du 31/08 (convention Yahoo) : 125 avant = 500 réels.
    df = add_derived(parse_chart(chart([125.0, 124.0, 129.0, 130.0], splits={"2020-08-31": 4.0})))
    assert df.loc[2, "ret"] == pytest.approx(129 / 124 - 1)  # pas de -75 %
    assert list(df["close_raw"]) == [500.0, 496.0, 129.0, 130.0]
    assert list(df["volume_raw"]) == [250.0, 250.0, 1000.0, 1000.0]


def test_quality_flags():
    closes = [100.0, 100.0, 100.0, 300.0]
    df = add_derived(parse_chart(chart(closes, adj=[100.0, 100.0, 100.0, 200.0])))
    cal = pd.DatetimeIndex(pd.to_datetime(list(NY_OPEN_UTC)))
    q = quality_report(df.drop(index=1), cal)
    assert q["missing_days"] == 1
    assert q["extreme_returns"] == 1  # +200 % sans split
    assert q["adj_mismatch_days"] == 1  # notre rendement ≠ celui d'adjclose
    assert q["longest_stale_run"] == 2


T = pd.Timestamp


@pytest.mark.parametrize(
    ("span", "expected"),
    [
        (None, "no_data"),
        ((T("2021-06-30"), T("2026-11-27")), "other_company"),  # cas S : SentinelOne
        ((T("2012-01-03"), T("2026-11-27")), "late_start"),  # ticker repris en cours
        ((T("2008-01-02"), T("2011-06-30")), "early_end"),
        ((T("2008-01-02"), T("2026-11-27")), "ok"),
        ((T("2013-07-01"), T("2013-07-08")), "purged"),  # dernière séance seulement
    ],
)
def test_price_validity(span, expected):
    intervals = pd.DataFrame(
        {"ticker": ["X"], "start": [T("2005-01-03")], "end": [T("2013-07-09")]}
    )
    spans = {"X": span}
    v = price_validity(intervals, spans, window_start=T("2009-01-01"), today=T("2026-11-30"))
    assert v.loc[0, "price_status"] == expected


def test_yahoo_client_caches_no_data_answers(tmp_path):
    import responses

    from qcs.config import YahooConfig
    from qcs.data.yahoo_client import CHART_URL, YahooClient

    cfg = YahooConfig(
        max_requests_per_second=1,
        timeout_seconds=5,
        max_retries=1,
        backoff_base_seconds=0.1,
        history_start=dt.date(2008, 1, 1),
    )
    with responses.RequestsMock() as rsps:
        rsps.get(CHART_URL.format(ticker="GONE"), status=404, json={"chart": {"result": None}})
        client = YahooClient(
            tmp_path, cfg, sleep=lambda s: None, today=lambda: dt.date(2026, 11, 30)
        )
        assert parse_chart(client.chart("GONE")).empty
        assert parse_chart(client.chart("gone")).empty  # 2e appel : cache, ticker normalisé
        assert len(rsps.calls) == 1
    assert client.cache.meta("chart/GONE.json")["status"] == 404


def test_flag_illiquid_downgrades_implausible_series():
    validity = pd.DataFrame(
        {
            "ticker": ["BIG", "JUNK"],
            "start": [T("2010-01-04")] * 2,
            "end": [T("2010-01-08")] * 2,
            "price_status": ["ok", "ok"],
        }
    )
    dates = pd.bdate_range("2010-01-04", "2010-01-07")
    daily = pd.concat(
        [
            pd.DataFrame({"ticker": "BIG", "date": dates, "close_raw": 50.0, "volume_raw": 1e6}),
            pd.DataFrame({"ticker": "JUNK", "date": dates, "close_raw": 0.05, "volume_raw": 1e4}),
        ]
    )
    out = flag_illiquid(validity, daily, window_start=T("2009-01-01"), today=T("2026-11-30"))
    assert list(out["price_status"]) == ["ok", "suspect_illiquid"]
    assert out.loc[0, "median_dollar_volume"] == 5e7


def test_price_overrides_require_source_and_known_status():
    from qcs.data.prices import apply_price_overrides

    validity = pd.DataFrame(
        {
            "ticker": ["DD"],
            "start": [T("1996-01-02")],
            "end": [T("2017-09-01")],
            "price_status": ["ok"],
        }
    )
    ov = pd.DataFrame(
        {
            "ticker": ["DD"],
            "start": [T("1996-01-02")],
            "price_status": ["other_company"],
            "source": ["Dow"],
        }
    )
    out = apply_price_overrides(validity, ov)
    assert out.loc[0, "price_status"] == "other_company"
    with pytest.raises(ValueError, match="source"):
        apply_price_overrides(validity, ov.assign(source=""))
    with pytest.raises(ValueError, match="inconnus"):
        apply_price_overrides(validity, ov.assign(price_status="bof"))
    with pytest.raises(ValueError, match="sans intervalle"):
        apply_price_overrides(validity, ov.assign(ticker="ZZZ"))

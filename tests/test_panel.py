import numpy as np
import pandas as pd
import pytest

from qcs.data.fundamentals import available_dates
from qcs.features.accounting import accounting_features, clean_shares
from qcs.features.market import momentum_12_1, monthly_returns, volatility
from qcs.features.panel import (
    PanelInputs,
    build_monthly_panel,
    entity_ciks,
    entity_facts,
    formation_dates,
    monthly_features,
    truncation_check,
)

T = pd.Timestamp
CAL = pd.bdate_range("2014-01-01", "2016-03-31")


# ---------------------------------------------------------------------- marché


def _daily(ticker, rets, cal=CAL, price0=100.0):
    rets = np.asarray(rets, dtype=float)
    close = price0 * np.cumprod(1 + np.nan_to_num(rets))
    return pd.DataFrame(
        {"ticker": ticker, "date": cal[: len(rets)], "ret": rets, "close": close,
         "close_raw": close, "open": close, "high": close, "low": close, "volume_raw": 1e6}
    )  # fmt: skip


def test_monthly_return_requires_every_session():
    rets = np.full(len(CAL), 0.001)
    rets[0] = np.nan  # premier jour sans rendement : janvier 2014 incomplet
    m = monthly_returns(_daily("A", rets), CAL)
    assert np.isnan(m.reindex([T("2014-01-31")]).loc[T("2014-01-31"), "A"])
    feb = CAL[(CAL >= "2014-02-01") & (CAL <= "2014-02-28")]
    assert m.loc[T("2014-02-28"), "A"] == pytest.approx(1.001 ** len(feb) - 1)


def test_momentum_skips_most_recent_month():
    idx = pd.DatetimeIndex([T(f"2015-{m:02d}-28") for m in range(1, 13)])
    mret = pd.DataFrame({"A": [0.01] * 11 + [0.50]}, index=idx)
    mom = momentum_12_1(mret)
    # À fin décembre : mois de janvier à novembre (11 mois), décembre (+50 %) exclu.
    assert mom.loc[idx[-1], "A"] == pytest.approx(1.01**11 - 1)
    assert np.isnan(mom.loc[idx[-2], "A"])  # seulement 10 mois disponibles


def test_volatility_uses_past_only():
    rets = np.where(np.arange(len(CAL)) % 2 == 0, 0.01, -0.01)
    d = _daily("A", rets)
    t = CAL[100]
    v1 = volatility(d, pd.DatetimeIndex([t])).loc[t, "A"]
    d2 = d.copy()
    d2.loc[d2["date"] > t, "ret"] = 0.5  # le futur change
    assert volatility(d2, pd.DatetimeIndex([t])).loc[t, "A"] == v1


# ---------------------------------------------------------------------- comptabilité


def test_clean_shares_rejects_placeholders_and_unit_errors():
    s = pd.DataFrame(
        {"cik": 1, "end": pd.date_range("2010-03-31", periods=6, freq="QE"),
         "val": [5e8, 5.1e8, 5.1e14, 5.2e8, 100.0, 5.3e8]}
    )  # fmt: skip
    assert clean_shares(s).loc[1] == 5.3e8
    assert clean_shares(s.iloc[:5]).loc[1] == 5.2e8  # 100 actions : valeur fictive rejetée


def test_clean_shares_recovers_when_first_values_are_wrong():
    # Cas Sempra : la première déclaration est fausse (×1e6), les suivantes sont justes.
    s = pd.DataFrame(
        {"cik": 1, "end": pd.date_range("2009-09-30", periods=3, freq="QE"),
         "val": [2.46e14, 2.47e8, 2.475e8]}
    )  # fmt: skip
    assert clean_shares(s).loc[1] == 2.475e8


def _known(rows):
    df = pd.DataFrame(rows, columns=["cik", "concept", "start", "end", "val"])
    df["start"] = pd.to_datetime(df["start"])
    df["end"] = pd.to_datetime(df["end"])
    return df


def test_accounting_features_definitions():
    k = _known(
        [
            (1, "revenue", "2014-01-01", "2014-12-31", 1000.0),
            (1, "cost_of_revenue", "2014-01-01", "2014-12-31", 600.0),
            (1, "sga", "2014-01-01", "2014-12-31", 100.0),
            (1, "net_income", "2014-01-01", "2014-12-31", 150.0),
            (1, "operating_cash_flow", "2014-01-01", "2014-12-31", 100.0),
            (1, "book_equity", None, "2014-12-31", 500.0),
            (1, "total_assets", None, "2014-12-31", 2200.0),
            (1, "total_assets", None, "2013-12-31", 1800.0),
            (1, "book_equity", None, "2015-03-31", 520.0),
            (1, "shares_outstanding", None, "2015-04-20", 1e7),
        ]
    )
    f = accounting_features(k).loc[1]
    assert f["op_profitability"] == pytest.approx((1000 - 600 - 100) / 500)  # BE fin d'exercice
    assert f["book_equity_latest"] == 520  # bilan le plus récent (10-Q)
    assert f["asset_growth"] == pytest.approx(2200 / 1800 - 1)
    assert f["accruals"] == pytest.approx((150 - 100) / 2000)


def test_profitability_needs_cost_of_revenue_or_operating_income():
    base = [
        (1, "revenue", "2014-01-01", "2014-12-31", 1000.0),
        (1, "sga", "2014-01-01", "2014-12-31", 50.0),  # seul poste étiqueté : piège Exxon
        (1, "book_equity", None, "2014-12-31", 500.0),
    ]
    assert np.isnan(accounting_features(_known(base)).loc[1, "op_profitability"])
    with_oi = [*base, (1, "operating_income", "2014-01-01", "2014-12-31", 200.0)]
    assert accounting_features(_known(with_oi)).loc[1, "op_profitability"] == pytest.approx(0.4)


def test_negative_book_equity_gives_missing_ratio():
    k = _known(
        [
            (1, "revenue", "2014-01-01", "2014-12-31", 1000.0),
            (1, "cost_of_revenue", "2014-01-01", "2014-12-31", 600.0),
            (1, "book_equity", None, "2014-12-31", -10.0),
        ]
    )
    assert np.isnan(accounting_features(k).loc[1, "op_profitability"])


def test_predecessor_filings_after_succession_are_dropped():
    mapping = pd.DataFrame(
        {"ticker": ["MDT", "MDT"], "start": [T("2010-01-04"), T("2015-01-27")],
         "end": [T("2015-01-27"), pd.NaT], "cik": pd.array([64670, 1613103], dtype="Int64"),
         "status": ["succession", "succession"], "source": ["s", "s"]}
    )  # fmt: skip
    chain = entity_ciks(mapping, "MDT", T("2015-06-30"))
    assert chain == [(1613103, None), (64670, T("2015-01-27"))]
    facts = pd.DataFrame(
        {"cik": [64670, 64670], "filed": [T("2014-11-26"), T("2015-02-27")], "val": [1.4e9, 100.0]}
    )
    ef = entity_facts(facts, {"MDT": chain})
    assert list(ef["val"]) == [1.4e9]  # le dépôt de filiale (100 actions) est exclu
    assert set(ef["cik"]) == {1613103}


# ---------------------------------------------------------------------- panel complet


def _facts(cik, rows, cal):
    df = pd.DataFrame(rows, columns=["concept", "start", "end", "val", "filed"])
    df["cik"] = cik
    df["tag"], df["priority"], df["unit"], df["accn"], df["form"] = (
        "t",
        0,
        "USD",
        df["filed"],
        "10-K",
    )
    for c in ("start", "end", "filed"):
        df[c] = pd.to_datetime(df[c])
    df["duration_days"] = (df["end"] - df["start"]).dt.days
    df["available"] = available_dates(df["filed"], cal)
    return df


@pytest.fixture
def inputs():
    rng = np.random.default_rng(0)
    n = len(CAL)
    daily = pd.concat(
        [_daily(t, rng.normal(0.0005, 0.01, n)) for t in ("AAA", "BBB", "CCC")], ignore_index=True
    )
    # CCC entre dans l'indice le 2015-06-15.
    snapshots = pd.DataFrame(
        {"date": [T("2014-01-02")] * 2 + [T("2015-06-15")] * 3,
         "ticker": ["AAA", "BBB", "AAA", "BBB", "CCC"]}
    )  # fmt: skip
    mapping = pd.DataFrame(
        {"ticker": ["AAA", "BBB", "CCC"], "start": [T("2014-01-02")] * 2 + [T("2015-06-15")],
         "end": [pd.NaT] * 3, "cik": pd.array([1, 2, 3], dtype="Int64"),
         "status": "sec_current", "source": ""}
    )  # fmt: skip
    validity = mapping[["ticker", "start", "end"]].assign(price_status="ok")
    facts = pd.concat(
        [
            _facts(1, [("book_equity", None, "2014-12-31", 5e9, "2015-02-20"),
                       ("shares_outstanding", None, "2015-02-10", 1e8, "2015-02-20"),
                       ("revenue", "2014-01-01", "2014-12-31", 9e9, "2015-02-20"),
                       ("cost_of_revenue", "2014-01-01", "2014-12-31", 5e9, "2015-02-20"),
                       # Dépôt du 2015-07-31 (dernière séance de juillet) : utilisable en août.
                       ("book_equity", None, "2015-06-30", 6e9, "2015-07-31")], CAL),
            _facts(2, [("book_equity", None, "2014-12-31", 1e9, "2015-03-02"),
                       ("shares_outstanding", None, "2015-02-25", 5e7, "2015-03-02")], CAL),
        ],
        ignore_index=True,
    )  # fmt: skip
    return PanelInputs(snapshots, mapping, validity, daily, facts, CAL, pd.Series({1: 3571.0}))


def test_filing_on_formation_day_is_not_used(inputs):
    dates = formation_dates(CAL, T("2015-07-01"), T("2015-08-31"))
    f = monthly_features(inputs, dates).set_index(["date", "ticker"])
    assert f.loc[(T("2015-07-31"), "AAA"), "book_equity_latest"] == 5e9
    assert f.loc[(T("2015-08-31"), "AAA"), "book_equity_latest"] == 6e9


def test_index_membership_change(inputs):
    dates = formation_dates(CAL, T("2015-05-01"), T("2015-06-30"))
    f = monthly_features(inputs, dates)
    assert set(f.loc[f["date"] == T("2015-05-29"), "ticker"]) == {"AAA", "BBB"}
    assert set(f.loc[f["date"] == T("2015-06-30"), "ticker"]) == {"AAA", "BBB", "CCC"}


def test_targets_are_next_month(inputs):
    ff = pd.DataFrame(
        {"date": pd.date_range("2014-01-31", "2016-03-31", freq="ME"), "rf": 0.001, "mkt_rf": 0.01}
    )
    dates = formation_dates(CAL, T("2015-03-01"), T("2015-04-30"))
    p = build_monthly_panel(inputs, dates, ff).set_index(["date", "ticker"])
    mret = monthly_returns(inputs.daily, CAL)
    assert p.loc[(T("2015-03-31"), "AAA"), "target_ret"] == pytest.approx(
        mret.loc[T("2015-04-30"), "AAA"]
    )
    assert p.loc[(T("2015-03-31"), "AAA"), "target_ret_excess"] == pytest.approx(
        mret.loc[T("2015-04-30"), "AAA"] - 0.001
    )


def test_truncation_no_leak(inputs):
    dates = formation_dates(CAL, T("2015-01-01"), T("2016-02-29"))
    res = truncation_check(inputs, dates)
    assert res["same_rows"].all()
    assert (res["n_diff"] == 0).all()

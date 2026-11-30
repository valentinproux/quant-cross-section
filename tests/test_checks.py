import numpy as np
import pandas as pd

from qcs.data.check_panels import (
    check_coverage,
    check_daily_vs_monthly,
    check_jumps,
    check_market_tracking,
    check_no_future_accounting,
    classify_jumps,
)

T = pd.Timestamp
CAL = pd.bdate_range("2015-01-01", "2015-06-30")


def test_no_future_accounting_detects_violation():
    m = pd.DataFrame(
        {"date": [T("2015-01-30"), T("2015-02-27")],
         "acct_last_available": [T("2015-01-29"), T("2015-03-02")]}
    )  # fmt: skip
    r = check_no_future_accounting(m)
    assert r["violations"] == 1 and not r["ok"]


def _jump_inputs(rets, volumes):
    dates = CAL[: len(rets)]
    daily = pd.DataFrame({"ticker": "A", "date": dates, "ret": rets})
    vol = pd.DataFrame({"ticker": "A", "date": dates, "volume_raw": volumes})
    return daily, vol


def test_jump_classification():
    n = 60
    base_v = np.full(n, 1e6)
    # Vrai événement : +60 % avec un volume 8× la normale.
    r = np.full(n, 0.001)
    r[40] = 0.60
    v = base_v.copy()
    v[40] = 8e6
    assert classify_jumps(*_jump_inputs(r, v))["diagnosis"].tolist() == ["explained"]
    # Aller-retour : +100 % puis −50 % → erreur de données.
    r2 = np.full(n, 0.001)
    r2[40], r2[41] = 1.0, -0.5
    diag = classify_jumps(*_jump_inputs(r2, base_v))["diagnosis"].tolist()
    assert diag[0] == "spike"
    # Split oublié : −50 % sans volume anormal.
    r3 = np.full(n, 0.001)
    r3[40] = -0.5
    assert classify_jumps(*_jump_inputs(r3, base_v))["diagnosis"].tolist() == ["split_like"]
    assert not check_jumps(classify_jumps(*_jump_inputs(r3, base_v)))["ok"]


def test_daily_vs_monthly_consistency():
    rets = np.full(len(CAL), 0.001)
    daily = pd.DataFrame({"ticker": "A", "date": CAL, "ret": rets})
    feb = CAL[(CAL >= "2015-02-01") & (CAL <= "2015-02-28")]
    monthly = pd.DataFrame(
        {"date": [feb[-1]], "ticker": ["A"], "reversal_1m": [1.001 ** len(feb) - 1]}
    )
    r = check_daily_vs_monthly(monthly, daily, CAL)
    assert r["rows_compared"] == 1 and r["ok"]
    r_bad = check_daily_vs_monthly(monthly.assign(reversal_1m=0.5), daily, CAL)
    assert not r_bad["ok"]


def test_market_tracking_perfect_case():
    dates = pd.date_range("2015-01-31", periods=24, freq="ME")
    rng = np.random.default_rng(1)
    mkt = rng.normal(0.01, 0.04, 25)
    # Deux actions de même taille, dont la moyenne = le marché du mois suivant.
    rows = []
    for i, d in enumerate(dates):
        rows += [(d, "A", 10.0, mkt[i + 1] + 0.01), (d, "B", 10.0, mkt[i + 1] - 0.01)]
    m = pd.DataFrame(rows, columns=["date", "ticker", "size", "target_ret"])
    ff = pd.DataFrame(
        {"date": pd.date_range("2015-01-31", periods=25, freq="ME"), "mkt_rf": mkt, "rf": 0.0}
    )
    r = check_market_tracking(m, ff, T("2015-01-01"))
    assert r["value_weighted"]["correlation"] > 0.999 and r["ok"]


def test_coverage_thresholds():
    dates = pd.date_range("2015-01-31", periods=2, freq="ME")
    m = pd.DataFrame(
        {"date": np.repeat(dates, 400), "ticker": np.tile(np.arange(400), 2),
         "size": 1.0, "momentum_12_1": 1.0, "volatility_3m": 1.0}
    )  # fmt: skip
    feats = ["size", "momentum_12_1", "volatility_3m"]
    assert check_coverage(m, feats, T("2015-01-01"))["ok"]
    m.loc[m.index[:200], "size"] = np.nan  # 50 % de taille manquante le premier mois
    r = check_coverage(m, feats, T("2015-01-01"))
    assert not r["ok"] and any("size" in f for f in r["failures"])

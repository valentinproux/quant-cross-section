import numpy as np
import pandas as pd
import pytest

from qcs.backtest.engine import execution_dates, holding_returns, quantile_weights, run_backtest
from qcs.backtest.metrics import (
    deflated_sharpe,
    ff_alpha,
    ic_series,
    max_drawdown,
    newey_west_mean,
    sharpe,
)
from qcs.backtest.registry import Registry
from qcs.features.market import month_end_dates, monthly_returns
from qcs.features.preprocess import cross_sectional_rank, signed

T = pd.Timestamp
CAL = pd.bdate_range("2015-01-01", "2015-12-31")


# ---------------------------------------------------------------------- préparation


def test_rank_is_centered_symmetric_and_per_date():
    p = pd.DataFrame(
        {"date": [T("2015-01-30")] * 4 + [T("2015-02-27")] * 2,
         "ticker": list("ABCD") + list("AB"), "x": [1.0, 2.0, 3.0, np.nan, 100.0, -5.0]}
    )  # fmt: skip
    r = cross_sectional_rank(p, ["x"])
    jan = r[r["date"] == T("2015-01-30")]
    assert jan["x"].tolist() == pytest.approx([-1 / 3, 0.0, 1 / 3, 0.0])
    assert jan["x_missing"].tolist() == [0, 0, 0, 1]
    feb = r[r["date"] == T("2015-02-27")]
    assert feb["x"].tolist() == pytest.approx([0.25, -0.25])  # 100 > -5, rang du mois seul


def test_signed_rejects_bad_sign():
    r = pd.DataFrame({"x": [0.1]})
    assert signed(r, {"x": -1})["x"].iloc[0] == -0.1
    with pytest.raises(ValueError):
        signed(r, {"x": 2})


# ---------------------------------------------------------------------- registre


def test_registry_is_append_only_and_requires_registration(tmp_path):
    reg = Registry(tmp_path / "r.jsonl")
    reg.register("t1", "single", "momentum", {"w": "equal"})
    with pytest.raises(ValueError, match="déjà inscrit"):
        reg.register("t1", "single", "momentum", {})
    with pytest.raises(ValueError, match="non inscrit"):
        reg.record_result("t2", {"sharpe": 1.0})
    reg.record_result("t1", {"sharpe": 0.4})
    assert reg.n_trials() == 1
    assert reg.results().loc[0, "sharpe"] == 0.4
    assert len((tmp_path / "r.jsonl").read_text().splitlines()) == 2


# ---------------------------------------------------------------------- moteur


def _signals(values, date=None):
    date = date if date is not None else T("2015-01-30")
    return pd.DataFrame(
        {"date": date, "ticker": [f"S{i}" for i in range(len(values))], "sig": values,
         "mcap": np.arange(1, len(values) + 1, dtype=float)}
    )  # fmt: skip


def test_quantile_weights_equal_and_value():
    s = _signals(np.arange(20, dtype=float))
    w = quantile_weights(s, "sig", n_bins=10).set_index("ticker")["weight"]
    assert w.sum() == pytest.approx(0.0) and w[w > 0].sum() == pytest.approx(1.0)
    assert set(w[w > 0].index) == {"S18", "S19"} and set(w[w < 0].index) == {"S0", "S1"}
    wv = quantile_weights(s, "sig", n_bins=10, weighting="value").set_index("ticker")["weight"]
    assert wv["S19"] == pytest.approx(20 / 39)  # capitalisations 19 et 20 dans la jambe longue


def test_holding_returns_match_monthly_returns():
    rng = np.random.default_rng(0)
    daily = pd.DataFrame({"ticker": "A", "date": CAL, "ret": rng.normal(0, 0.01, len(CAL))})
    ends = month_end_dates(CAL)
    hr = holding_returns(daily, execution_dates(ends, CAL, lag=0), CAL).set_index("formation_date")
    mret = monthly_returns(daily, CAL)["A"]
    # Formation fin janvier → rendement de février.
    assert hr.loc[T("2015-01-30"), "hold_ret"] == pytest.approx(mret.loc[T("2015-02-27")])


def test_execution_lag_shifts_holding_window():
    ret = np.zeros(len(CAL))
    first_feb = CAL.get_loc(T("2015-02-02"))
    ret[first_feb] = 0.10  # +10 % le premier jour de février
    daily = pd.DataFrame({"ticker": "A", "date": CAL, "ret": ret})
    ends = month_end_dates(CAL)[:-1]  # la dernière formation doit avoir une séance suivante
    std = holding_returns(daily, execution_dates(ends, CAL, 0), CAL).set_index("formation_date")
    lag = holding_returns(daily, execution_dates(ends, CAL, 1), CAL).set_index("formation_date")
    assert std.loc[T("2015-01-30"), "hold_ret"] == pytest.approx(0.10)
    assert lag.loc[T("2015-01-30"), "hold_ret"] == pytest.approx(0.0)  # on a raté le +10 %


def test_turnover_and_costs():
    d1, d2 = T("2015-01-30"), T("2015-02-27")
    w = pd.DataFrame(
        {"date": [d1, d1, d2, d2], "ticker": ["A", "B", "A", "C"], "weight": [1.0, -1.0, 1.0, -1.0]}
    )
    r = pd.DataFrame(
        {"formation_date": [d1, d1, d2, d2], "ticker": ["A", "B", "A", "C"],
         "hold_ret": [0.0, 0.0, 0.02, 0.01]}
    )  # fmt: skip
    bt = run_backtest(w, r, cost_bps=[0, 10])
    assert bt.loc[d1, "traded"] == pytest.approx(2.0)  # mise en place
    assert bt.loc[d2, "traded"] == pytest.approx(2.0)  # B racheté (1) + C vendu (1)
    assert bt.loc[d2, "gross"] == pytest.approx(0.02 - 0.01)
    assert bt.loc[d2, "net_10bps"] == pytest.approx(0.01 - 2.0 * 0.001)


# ---------------------------------------------------------------------- métriques


def test_ic_series_perfect_ranking():
    p = pd.DataFrame(
        {"date": T("2015-01-30"), "sig": [1, 2, 3, 4], "target_ret": [0.01, 0.02, 0.05, 0.10]}
    )
    assert ic_series(p, "sig").iloc[0] == pytest.approx(1.0)


def test_basic_metrics():
    r = pd.Series([0.01, -0.02, 0.03, 0.01])
    m, t = newey_west_mean(r)
    assert m == pytest.approx(r.mean())
    assert sharpe(r) == pytest.approx(r.mean() / r.std() * np.sqrt(12))
    assert max_drawdown(pd.Series([0.10, -0.50, 0.20])) == pytest.approx(-0.5)


def test_ff_alpha_recovers_known_alpha():
    rng = np.random.default_rng(3)
    n = 240
    dates = pd.date_range("2000-01-31", periods=n + 1, freq="ME")
    ff = pd.DataFrame({"date": dates, **{f: rng.normal(0, 0.03, n + 1) for f in
                       ["mkt_rf", "smb", "hml", "rmw", "cma", "mom"]}})  # fmt: skip
    # r_t (formation t) = 0,005 + 0,8 × marché du mois t+1 + bruit
    r = pd.Series(
        0.005 + 0.8 * ff["mkt_rf"].to_numpy()[1:] + rng.normal(0, 0.001, n), index=dates[:-1]
    )
    a = ff_alpha(r, ff)
    assert a["alpha_annual"] == pytest.approx(0.06, abs=0.005)
    assert a["beta_mkt_rf"] == pytest.approx(0.8, abs=0.02)


def test_deflated_sharpe_penalizes_many_trials():
    one = deflated_sharpe(0.2, 180, 0.0, 3.0, n_trials=1, var_trials_sr=0.01)
    many = deflated_sharpe(0.2, 180, 0.0, 3.0, n_trials=100, var_trials_sr=0.01)
    assert one > 0.99 and many < one
    fat = deflated_sharpe(0.2, 180, -1.0, 10.0, n_trials=1, var_trials_sr=0.01)
    assert fat < one  # asymétrie négative et queues épaisses : moins crédible

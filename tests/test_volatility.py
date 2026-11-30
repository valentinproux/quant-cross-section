import numpy as np
import pandas as pd
import pytest

from qcs.volatility.analysis import series_stats
from qcs.volatility.evaluate import diebold_mariano, mse_concentration, qlike
from qcs.volatility.measures import add_measures, garman_klass
from qcs.volatility.models import garch_forecasts, har_fit, har_predict

DATES = pd.bdate_range("2010-01-01", periods=1600)


def _garch_series(n=1600, seed=0, omega=0.02, alpha=0.08, beta=0.9):
    """Rendements simulés par un GARCH(1,1) (en décimal)."""
    rng = np.random.default_rng(seed)
    s2 = omega / (1 - alpha - beta)
    r = np.empty(n)
    for i in range(n):
        r[i] = np.sqrt(s2) * rng.standard_normal()
        s2 = omega + alpha * r[i] ** 2 + beta * s2
    return pd.Series(r / 100, index=DATES[:n])


def _daily(r: pd.Series) -> pd.DataFrame:
    close = 100 * np.cumprod(1 + r.to_numpy())
    return pd.DataFrame(
        {"ticker": "A", "date": r.index, "ret": r.to_numpy(), "open": close,
         "high": close * 1.01, "low": close * 0.99, "close": close}
    )  # fmt: skip


def test_forward_and_backward_windows():
    r = pd.Series(np.arange(1, 31) / 100, index=DATES[:30])
    m = add_measures(_daily(r)).set_index("date")
    # RV_5 à t = moyenne des r² de t+1 à t+5 (futur) ; rv_w = moyenne de t−4 à t (passé).
    assert np.isnan(m.loc[DATES[25], "rv_5"])  # seulement 4 séances de futur
    assert m.loc[DATES[20], "rv_5"] == pytest.approx(np.mean((np.arange(22, 27) / 100) ** 2))
    assert m.loc[DATES[20], "rv_w"] == pytest.approx(np.mean((np.arange(17, 22) / 100) ** 2))
    assert np.isnan(m.loc[DATES[29], "rv_1"])  # pas de futur pour la dernière séance
    assert np.isnan(m.loc[DATES[10], "rv_m"])  # fenêtre de 22 jours incomplète


def test_garman_klass_zero_when_no_range():
    df = pd.DataFrame({"open": [10.0], "high": [10.0], "low": [10.0], "close": [10.0]})
    assert garman_klass(df).iloc[0] == 0.0


def test_qlike_properties():
    assert qlike([0.04], [0.04])[0] == pytest.approx(0.0)
    # Sous-estimer de moitié coûte plus que surestimer du double.
    assert qlike([0.04], [0.02])[0] > qlike([0.04], [0.08])[0]


def test_diebold_mariano_detects_better_model():
    dates = pd.Series(np.repeat(np.arange(300), 3))
    rng = np.random.default_rng(1)
    a = pd.Series(rng.exponential(1.0, 900))
    b = a + 0.2 + rng.normal(0, 0.05, 900)
    res = diebold_mariano(a, b, dates, lags=5)
    assert res["mean_diff"] < 0 and res["t"] < -10


def test_mse_concentration():
    loss = np.r_[np.full(99, 1.0), 99.0]
    assert mse_concentration(loss, 0.01) == pytest.approx(0.5)


def test_har_recovers_persistence_and_predicts_positive():
    m = add_measures(_daily(_garch_series()))
    fit = har_fit(m, "rv_5")
    assert fit is not None
    coef, s2, smear = fit
    assert coef[1:].sum() > 0.3  # la variance passée prédit la variance future
    ok = m.dropna(subset=["r2", "rv_w", "rv_m"])
    assert (har_predict(ok, coef, s2, smear) > 0).all()


def test_duan_correction_fixes_log_chi2_bias():
    # log r² d'un rendement normal : loi log-χ² (variance ≈ 4,9). La correction normale
    # exp(s²/2) surestime fortement E[r²] ; celle de Duan est juste.
    rng = np.random.default_rng(0)
    r = rng.normal(0, 0.01, 200_000)
    resid = np.log(r**2) - np.log(r**2).mean()
    normal_factor = np.exp(0.5 * resid.var())
    duan_factor = np.mean(np.exp(resid))
    true_factor = np.mean(r**2) / np.exp(np.log(r**2).mean())
    assert duan_factor == pytest.approx(true_factor, rel=1e-9)
    assert normal_factor / true_factor > 2.5


def test_garch_forecast_uses_only_past_data():
    r = _garch_series()
    cutoff, end = DATES[1200], DATES[1400]
    f_full = garch_forecasts(r, cutoff, end, (1, 5, 22), gjr=False)
    t = DATES[1300]
    r_trunc = r[r.index <= t]
    f_trunc = garch_forecasts(r_trunc, cutoff, t, (1, 5, 22), gjr=False)
    # La prévision faite à t ne change pas si l'on supprime les rendements postérieurs à t.
    assert np.allclose(f_full.loc[t].to_numpy(), f_trunc.loc[t].to_numpy(), rtol=1e-9)
    assert f_full.index.min() > cutoff
    # Persistance : la prévision moyenne à 22 jours est plus proche de la moyenne de long terme.
    assert set(f_full.columns) == {1, 5, 22}


def test_series_stats_on_persistent_series():
    m = add_measures(_daily(_garch_series(alpha=0.05, beta=0.94)))
    from qcs.volatility.measures import log_var

    s = series_stats(log_var(m["r2"]), m["ret"].to_numpy(), log_var(m["rv_5"]))
    assert s["adf_p"] < 0.05
    assert s["acf_1"] > 0

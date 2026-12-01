import numpy as np
import pandas as pd
import pytest

from qcs.portfolio.optimizer import grinold_alpha, optimize
from qcs.portfolio.risk import FactorRisk, factor_risk_model, ledoit_wolf_cov


def _simulated(n_stocks=60, n_days=252, seed=0):
    rng = np.random.default_rng(seed)
    f = pd.DataFrame(rng.normal(0, 0.01, (n_days, 2)), columns=["mkt", "smb"])
    true_b = np.column_stack([rng.uniform(0.5, 1.5, n_stocks), rng.uniform(-0.5, 0.5, n_stocks)])
    eps = rng.normal(0, 0.015, (n_days, n_stocks))
    r = pd.DataFrame(f.to_numpy() @ true_b.T + eps, columns=[f"S{i}" for i in range(n_stocks)])
    return r, f, true_b


def test_factor_model_recovers_exposures_and_specific_risk():
    r, f, true_b = _simulated()
    risk = factor_risk_model(r, f)
    # Erreur-type d'un bêta ≈ 0,015 / (0,01 × √252) ≈ 0,1 : on teste l'erreur moyenne.
    assert np.abs(risk.B - true_b).mean() < 0.1
    assert np.allclose(np.sqrt(risk.d / 21), 0.015, atol=0.002)
    assert np.allclose(risk.beta_mkt, risk.B[:, 0])


def test_factor_model_excludes_short_histories():
    r, f, _ = _simulated()
    r.iloc[:100, 0] = np.nan  # 152 observations < 200
    risk = factor_risk_model(r, f)
    assert "S0" not in risk.tickers and len(risk.tickers) == r.shape[1] - 1


def test_portfolio_vol_matches_full_covariance():
    r, f, _ = _simulated()
    risk = factor_risk_model(r, f)
    w = np.random.default_rng(1).normal(0, 0.02, len(risk.tickers))
    full = risk.B @ risk.F @ risk.B.T + np.diag(risk.d)
    assert risk.portfolio_vol(w) == pytest.approx(np.sqrt(w @ full @ w))


def test_ledoit_wolf_shape_and_symmetry():
    r, _, _ = _simulated(n_stocks=20)
    cols, cov = ledoit_wolf_cov(r)
    assert len(cols) == 20 and cov.shape == (20, 20) and np.allclose(cov, cov.T)


def test_grinold_alpha_is_monotonic_and_scaled():
    sig = pd.Series(np.arange(100, dtype=float), index=[f"S{i}" for i in range(100)])
    vol = pd.Series(0.05, index=sig.index)
    a = grinold_alpha(sig, vol)
    assert a.is_monotonic_increasing
    assert a.std() == pytest.approx(0.02 * 0.05, rel=1e-6)


def _setup():
    r, f, _ = _simulated()
    risk = factor_risk_model(r, f)
    sig = pd.Series(np.linspace(-1, 1, len(risk.tickers)), index=risk.tickers)
    alpha = grinold_alpha(sig, pd.Series(np.sqrt(risk.d), index=risk.tickers))
    return risk, alpha


def test_optimizer_respects_all_constraints():
    risk, alpha = _setup()
    w, info = optimize(alpha, risk, pd.Series(dtype=float), kappa=1.0)
    assert info["status"] == "optimal"
    assert abs(w.sum()) < 1e-6
    assert abs(info["ex_ante_beta"]) < 1e-6
    assert w.abs().max() <= 0.02 + 1e-6
    assert w.abs().sum() <= 2.0 + 1e-6
    assert info["ex_ante_vol_month"] <= 0.10 / np.sqrt(12) + 1e-6
    # Le portefeuille est long les alphas élevés.
    assert np.corrcoef(w.to_numpy(), alpha.reindex(w.index).to_numpy())[0, 1] > 0.5


def test_turnover_penalty_reduces_trading():
    risk, alpha = _setup()
    w1, _ = optimize(alpha, risk, pd.Series(dtype=float))
    # Signal légèrement modifié : avec une forte pénalité, on bouge beaucoup moins.
    alpha2 = alpha * (1 + 0.3 * np.random.default_rng(2).normal(size=len(alpha)))
    w_low, _ = optimize(alpha2, risk, w1, kappa=0.1)
    w_high, _ = optimize(alpha2, risk, w1, kappa=20.0)
    traded_low = (w_low - w1.reindex(w_low.index).fillna(0)).abs().sum()
    traded_high = (w_high - w1.reindex(w_high.index).fillna(0)).abs().sum()
    assert traded_high < traded_low / 2


def test_factorrisk_portfolio_vol_zero_for_zero_weights():
    risk = FactorRisk(pd.Index(["A"]), np.zeros((1, 1)), np.eye(1), np.ones(1), np.zeros(1))
    assert risk.portfolio_vol(np.zeros(1)) == 0.0


def test_adjust_specific_risk_scales_bounds_and_falls_back():
    from qcs.portfolio.risk import adjust_specific_risk

    tickers = pd.Index(["A", "B", "C", "D"])
    risk = FactorRisk(tickers, np.ones((4, 1)), np.eye(1), np.full(4, 0.01), np.ones(4))
    forecast = pd.Series({"A": 2e-4, "B": 1e-2, "C": np.nan})  # D absente
    trailing = pd.Series({"A": 1e-4, "B": 1e-4, "C": 1e-4, "D": 1e-4})
    adj, share = adjust_specific_risk(risk, forecast, trailing)
    # A : ratio 2 ; B : ratio 100 borné à 4 ; C et D : pas de prévision → ratio 1.
    assert np.allclose(adj.d, [0.02, 0.04, 0.01, 0.01])
    assert share == 0.5
    assert np.array_equal(adj.B, risk.B) and np.array_equal(adj.F, risk.F)
    assert np.array_equal(adj.beta_mkt, risk.beta_mkt)

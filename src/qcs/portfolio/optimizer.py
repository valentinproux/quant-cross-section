"""Construction de portefeuille optimisée (moyenne-variance sous contraintes).

1. **Rendement attendu (règle de Grinold)** : α_i = IC × σ_i × z_i.
   z_i : score normal du rang du signal (une loi normale centrée réduite) ;
   σ_i : volatilité propre mensuelle de l'action ; IC : corrélation supposée entre le
   signal et le rendement futur. Idée : un signal informatif à IC près « vaut » d'autant
   plus que l'action bouge beaucoup par elle-même.
2. **Optimisation** : maximiser αᵀw − κ·c·Σ|w − w̃|, où w̃ sont les poids précédents après
   dérive et c le coût par dollar échangé. La pénalité fait que l'optimiseur ne trade que
   si le gain attendu dépasse le coût. Contraintes : autofinancé, bêta marché nul, poids
   individuels bornés, levier brut borné, volatilité ex ante plafonnée.
"""

from __future__ import annotations

import cvxpy as cp
import numpy as np
import pandas as pd
from scipy import stats

from qcs.portfolio.risk import FactorRisk

IC = 0.02
COST = 0.0020  # 20 pb par dollar échangé
MAX_WEIGHT = 0.02
MAX_GROSS = 2.0
VOL_TARGET_ANNUAL = 0.10


def grinold_alpha(signal: pd.Series, specific_vol: pd.Series, ic: float = IC) -> pd.Series:
    """α = IC × σ × z, avec z le score normal du rang du signal (centré, réduit)."""
    r = signal.rank(pct=True, method="average")
    z = pd.Series(stats.norm.ppf(r - 0.5 / len(r)), index=signal.index)
    z = (z - z.mean()) / z.std()
    return ic * specific_vol.reindex(signal.index) * z


def optimize(
    alpha: pd.Series,
    risk: FactorRisk,
    w_prev: pd.Series,
    *,
    kappa: float = 1.0,
    cost: float = COST,
    max_weight: float = MAX_WEIGHT,
    max_gross: float = MAX_GROSS,
    vol_target_annual: float = VOL_TARGET_ANNUAL,
) -> tuple[pd.Series, dict]:
    """Poids optimaux sur les actions communes à `alpha` et au modèle de risque.

    w_prev : poids précédents après dérive (indexés par ticker, 0 si absents). Les actions
    sorties de l'univers sont vendues : leur coût est payé mais ne dépend pas de la solution.
    """
    tickers = risk.tickers.intersection(alpha.dropna().index)
    idx = risk.tickers.get_indexer(tickers)
    B, d, beta = risk.B[idx], risk.d[idx], risk.beta_mkt[idx]
    a = alpha.reindex(tickers).to_numpy()
    w0 = w_prev.reindex(tickers).fillna(0.0).to_numpy()
    sigma = vol_target_annual / np.sqrt(12)

    w = cp.Variable(len(tickers))
    y = B.T @ w
    risk_expr = cp.quad_form(y, cp.psd_wrap(risk.F)) + cp.sum(cp.multiply(d, cp.square(w)))
    objective = cp.Maximize(a @ w - kappa * cost * cp.norm1(w - w0))
    constraints = [
        cp.sum(w) == 0,
        beta @ w == 0,
        cp.abs(w) <= max_weight,
        cp.norm1(w) <= max_gross,
        risk_expr <= sigma**2,
    ]
    prob = cp.Problem(objective, constraints)
    try:
        prob.solve(solver=cp.CLARABEL)
    except cp.SolverError:
        prob.solve(solver=cp.SCS)
    if w.value is None:
        raise RuntimeError(f"Optimisation impossible : {prob.status}")
    weights = pd.Series(np.where(np.abs(w.value) < 1e-6, 0.0, w.value), index=tickers)
    sub = FactorRisk(tickers, B, risk.F, d, beta)
    info = {
        "status": prob.status,
        "n_assets": len(tickers),
        "ex_ante_vol_month": sub.portfolio_vol(weights.to_numpy()),
        "ex_ante_beta": float(beta @ weights.to_numpy()),
        "gross": float(weights.abs().sum()),
    }
    return weights, info

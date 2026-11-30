"""Mesures de performance d'un signal et d'une stratégie (fréquence mensuelle).

- IC de rang : corrélation de Spearman, à chaque date, entre le signal et le rendement
  du mois suivant. Mesure la capacité à *classer*, indépendamment de toute construction
  de portefeuille.
- t de Newey-West : t de Student d'une moyenne, corrigé de l'autocorrélation et de
  l'hétéroscédasticité des observations (les IC d'un mois à l'autre ne sont pas indépendants).
- Sharpe annualisé, perte maximale, rotation.
- Alpha Fama-French : constante de la régression du rendement sur les 5 facteurs + momentum.
- Sharpe dégonflé (Bailey et López de Prado, 2014) : probabilité que le vrai Sharpe soit
  positif, compte tenu du nombre d'essais, de la longueur de l'échantillon et de la forme
  de la distribution (asymétrie, queues épaisses).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

NW_LAGS = 6
EULER_GAMMA = 0.5772156649015329
FACTORS = ["mkt_rf", "smb", "hml", "rmw", "cma", "mom"]


def ic_series(panel: pd.DataFrame, signal_col: str, target_col: str = "target_ret") -> pd.Series:
    """IC de rang par date de formation."""
    d = panel.dropna(subset=[signal_col, target_col])
    return d.groupby("date").apply(
        lambda g: g[signal_col].corr(g[target_col], method="spearman"), include_groups=False
    )


def newey_west_mean(x: pd.Series, lags: int = NW_LAGS) -> tuple[float, float]:
    """Moyenne et t de Newey-West."""
    x = x.dropna().to_numpy(dtype=float)
    res = sm.OLS(x, np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(res.params[0]), float(res.tvalues[0])


def sharpe(r: pd.Series, periods: int = 12) -> float:
    r = r.dropna()
    return float(r.mean() / r.std() * np.sqrt(periods)) if r.std() > 0 else np.nan


def max_drawdown(r: pd.Series) -> float:
    """Plus forte baisse, de sommet à creux, de la valeur cumulée (négative)."""
    wealth = (1 + r.fillna(0)).cumprod()
    return float((wealth / wealth.cummax() - 1).min())


def ff_alpha(r: pd.Series, ff_monthly: pd.DataFrame, lags: int = NW_LAGS) -> dict[str, float]:
    """Alpha Fama-French 5 facteurs + momentum d'un long-short (autofinancé : pas de rf à retirer).

    r est indexé par date de formation t ; son rendement porte sur le mois t+1, aligné
    sur les facteurs du mois t+1.
    """
    ff = ff_monthly.set_index(ff_monthly["date"].dt.to_period("M"))[FACTORS]
    x = ff.reindex(r.index.to_period("M") + 1)
    x.index = r.index
    d = pd.concat([r.rename("r"), x], axis=1).dropna()
    res = sm.OLS(d["r"], sm.add_constant(d[FACTORS])).fit(
        cov_type="HAC", cov_kwds={"maxlags": lags}
    )
    out = {"alpha_annual": float(res.params["const"] * 12), "alpha_t": float(res.tvalues["const"])}
    out.update({f"beta_{f}": float(res.params[f]) for f in FACTORS})
    out["r2"] = float(res.rsquared)
    return out


def deflated_sharpe(
    sr: float, n_obs: int, skew: float, kurt: float, n_trials: int, var_trials_sr: float
) -> float:
    """Sharpe dégonflé : P(vrai Sharpe > SR0), où SR0 est le Sharpe maximal attendu par
    hasard parmi `n_trials` essais sans talent.

    sr, var_trials_sr : Sharpe *par période* (non annualisé) et variance des Sharpe des essais.
    kurt : kurtosis « brute » (3 pour une loi normale).
    """
    if n_trials > 1:
        sr0 = np.sqrt(var_trials_sr) * (
            (1 - EULER_GAMMA) * stats.norm.ppf(1 - 1 / n_trials)
            + EULER_GAMMA * stats.norm.ppf(1 - 1 / (n_trials * np.e))
        )
    else:
        sr0 = 0.0
    denom = np.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr**2)
    return float(stats.norm.cdf((sr - sr0) * np.sqrt(n_obs - 1) / denom))


def summarize(bt: pd.DataFrame, ret_col: str = "gross") -> dict[str, float]:
    r = bt[ret_col]
    mean, t = newey_west_mean(r)
    return {
        "months": int(r.notna().sum()),
        "mean_annual": mean * 12,
        "mean_t": t,
        "vol_annual": float(r.std() * np.sqrt(12)),
        "sharpe": sharpe(r),
        "max_drawdown": max_drawdown(r),
        "traded_mean": float(bt["traded"].iloc[1:].mean()) if len(bt) > 1 else np.nan,
    }

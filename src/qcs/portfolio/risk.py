"""Modèles de risque : covariance des rendements des actions, estimée sur le passé seul.

Pourquoi un modèle de risque : avec ~450 actions et 252 séances, la covariance empirique
a ~100 000 paramètres pour ~110 000 observations. Elle est très bruitée, et un optimiseur
exploite ce bruit (il croit avoir trouvé des combinaisons sans risque qui n'en sont pas).

Deux approches :
- **Modèle factoriel** : chaque action = expositions à quelques facteurs + risque propre.
  Σ = B F Bᵀ + D, avec B (N × K) les expositions, F (K × K) la covariance des facteurs et
  D la diagonale des variances propres. On n'estime plus que N × K + K² + N paramètres.
- **Ledoit-Wolf** : la covariance empirique « rétrécie » vers une cible simple (matrice
  diagonale à variance commune), avec une intensité de rétrécissement optimale calculée
  analytiquement.

Toutes les estimations utilisent les séances jusqu'à la date de formation incluse : pas
de fuite.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

WINDOW = 252
MIN_OBS = 200
DAYS_PER_MONTH = 21


@dataclass
class FactorRisk:
    tickers: pd.Index
    B: np.ndarray  # (N, K) expositions
    F: np.ndarray  # (K, K) covariance des facteurs, mensuelle
    d: np.ndarray  # (N,) variances propres, mensuelles
    beta_mkt: np.ndarray  # (N,) exposition au marché (première colonne des facteurs)

    @property
    def specific_vol(self) -> np.ndarray:
        return np.sqrt(self.d)

    def portfolio_vol(self, w: np.ndarray) -> float:
        """Volatilité mensuelle ex ante d'un portefeuille (poids alignés sur `tickers`)."""
        y = self.B.T @ w
        return float(np.sqrt(y @ self.F @ y + np.sum(self.d * w**2)))


def factor_risk_model(
    stock_ex: pd.DataFrame, factors: pd.DataFrame, min_obs: int = MIN_OBS
) -> FactorRisk:
    """Estime le modèle factoriel sur une fenêtre (séances × actions).

    stock_ex : rendements quotidiens en excès (NaN autorisés).
    factors  : rendements quotidiens des facteurs, mêmes séances, sans NaN ; la première
               colonne doit être le marché.
    Les actions avec moins de `min_obs` observations sont exclues.
    """
    X = np.column_stack([np.ones(len(factors)), factors.to_numpy()])
    keep, betas, resid_var = [], [], []
    for t in stock_ex.columns:
        y = stock_ex[t].to_numpy()
        ok = ~np.isnan(y)
        if ok.sum() < min_obs:
            continue
        coef, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None)
        resid = y[ok] - X[ok] @ coef
        keep.append(t)
        betas.append(coef[1:])
        resid_var.append(resid.var(ddof=X.shape[1]))
    B = np.array(betas).reshape(len(keep), factors.shape[1])
    F = np.cov(factors.to_numpy(), rowvar=False) * DAYS_PER_MONTH
    F = (F + F.T) / 2 + 1e-12 * np.eye(F.shape[0])  # symétrique, définie positive
    d = np.array(resid_var) * DAYS_PER_MONTH
    return FactorRisk(pd.Index(keep), B, F, d, B[:, 0] if len(keep) else np.array([]))


def ledoit_wolf_cov(stock_ex: pd.DataFrame, min_obs: int = MIN_OBS) -> tuple[pd.Index, np.ndarray]:
    """Covariance Ledoit-Wolf mensuelle des actions ayant au moins `min_obs` observations.

    Les jours manquants sont remplacés par la moyenne de l'action (approximation : ils
    n'apportent alors aucune covariance).
    """
    cols = stock_ex.columns[stock_ex.notna().sum() >= min_obs]
    x = stock_ex[cols]
    x = x.fillna(x.mean())
    cov = LedoitWolf().fit(x.to_numpy()).covariance_ * DAYS_PER_MONTH
    return cols, cov


RATIO_BOUNDS = (0.25, 4.0)


def adjust_specific_risk(
    risk: FactorRisk, forecast_var: pd.Series, trailing_var: pd.Series
) -> tuple[FactorRisk, float]:
    """Phase 3C : variance propre d_i × ratio_i, avec
    ratio_i = variance prévue (moyenne quotidienne sur 22 séances) / variance réalisée
    (moyenne quotidienne de r² sur 252 séances), borné à RATIO_BOUNDS.

    Sans prévision ou sans historique pour une action, ratio = 1 (variance propre inchangée).
    Les expositions B et la covariance des facteurs F ne changent pas.
    Renvoie aussi la part des actions effectivement ajustées.
    """
    ratio = (forecast_var.reindex(risk.tickers) / trailing_var.reindex(risk.tickers)).to_numpy()
    has = np.isfinite(ratio) & (ratio > 0)
    ratio = np.where(has, np.clip(ratio, *RATIO_BOUNDS), 1.0)
    return FactorRisk(risk.tickers, risk.B, risk.F, risk.d * ratio, risk.beta_mkt), float(
        has.mean()
    )

"""Évaluation des prévisions de variance.

- QLIKE(RV, F) = RV/F − log(RV/F) − 1 : nulle si F = RV, asymétrique (sous-estimer coûte
  plus que surestimer). Patton (2011) montre que QLIKE et la MSE sont les deux pertes qui
  classent correctement les modèles même quand RV n'est qu'une mesure bruitée de la vraie
  variance ; QLIKE est en outre peu sensible aux valeurs extrêmes.
- Test de Diebold-Mariano : les pertes de deux modèles ont-elles la même espérance ?
  On moyenne la différence de pertes en coupe transversale chaque jour, puis on teste la
  moyenne de cette série journalière avec un t de Newey-West (les prévisions à h jours se
  chevauchent : autocorrélation jusqu'à h−1 retards au moins).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from qcs.backtest.metrics import newey_west_mean
from qcs.volatility.measures import VAR_FLOOR


def qlike(rv: np.ndarray | pd.Series, f: np.ndarray | pd.Series) -> np.ndarray:
    ratio = np.maximum(np.asarray(rv, float), VAR_FLOOR) / np.maximum(
        np.asarray(f, float), VAR_FLOOR
    )
    return ratio - np.log(ratio) - 1


def mse(rv, f) -> np.ndarray:
    return (np.asarray(rv, float) - np.asarray(f, float)) ** 2


def diebold_mariano(loss_a: pd.Series, loss_b: pd.Series, dates: pd.Series, lags: int) -> dict:
    """DM de A contre B. Différence moyenne (A − B) < 0 et t < −2 → A significativement meilleur."""
    d = (loss_a - loss_b).groupby(dates).mean()
    mean, t = newey_west_mean(d, lags=lags)
    return {"mean_diff": mean, "t": t, "days": int(d.notna().sum())}


def mse_concentration(loss: np.ndarray, top: float = 0.01) -> float:
    """Part de la MSE totale due au `top` des pires observations."""
    x = np.sort(np.asarray(loss, float)[np.isfinite(loss)])[::-1]
    k = max(1, int(len(x) * top))
    return float(x[:k].sum() / x.sum())

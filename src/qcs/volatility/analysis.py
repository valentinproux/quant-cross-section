"""Analyse préalable des séries de volatilité (par action).

- ADF (Dickey-Fuller augmenté) : H0 = racine unitaire (la série dérive comme une marche
  aléatoire). Rejeter H0 → la série revient vers une moyenne.
- KPSS : H0 = stationnarité. Rejeter H0 → la série n'est pas stationnaire « courte ».
  Une série à mémoire longue fait souvent rejeter *les deux* : elle revient vers sa
  moyenne, mais si lentement qu'elle ne ressemble pas à un processus à mémoire courte.
- Autocorrélation de log RV aux retards 1, 5, 22, 66.
- Mémoire longue : si l'autocorrélation décroît comme k^(2d−1) (hyperbolique), la pente
  du log de l'ACF contre log k donne d. d ∈ ]0 ; 0,5[ = mémoire longue stationnaire.
- Effet de levier : corrélation entre le rendement du jour et la variance future.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import acf, adfuller, kpss

from qcs.volatility.measures import log_var

LAGS = (1, 5, 22, 66)
MIN_OBS = 1000


def series_stats(log_rv: np.ndarray, ret: np.ndarray, log_rv5_fwd: np.ndarray) -> dict:
    """Statistiques d'une série (log RV_1, rendements, log RV_5 futur)."""
    x = log_rv[np.isfinite(log_rv)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # avertissements KPSS sur les bornes de p-valeur
        adf_p = adfuller(x, autolag="AIC")[1]
        kpss_p = kpss(x, regression="c", nlags="auto")[1]
    ac = acf(x, nlags=max(LAGS), fft=True)
    k = np.arange(1, max(LAGS) + 1)
    pos = ac[1:] > 0
    slope = np.polyfit(np.log(k[pos]), np.log(ac[1:][pos]), 1)[0] if pos.sum() > 10 else np.nan
    ok = np.isfinite(ret) & np.isfinite(log_rv5_fwd)
    return {
        "n": len(x),
        "adf_p": adf_p,
        "kpss_p": kpss_p,
        **{f"acf_{lag}": ac[lag] for lag in LAGS},
        "acf_slope": slope,
        "d_long_memory": (slope + 1) / 2 if np.isfinite(slope) else np.nan,
        "leverage_corr": float(np.corrcoef(ret[ok], log_rv5_fwd[ok])[0, 1]),
    }


def analyze(measures: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Une ligne par action ayant au moins MIN_OBS séances sur [start, end]."""
    m = measures[(measures["date"] >= start) & (measures["date"] <= end)]
    rows = []
    for ticker, g in m.groupby("ticker"):
        if len(g) < MIN_OBS:
            continue
        rows.append(
            {"ticker": ticker,
             **series_stats(log_var(g["r2"]), g["ret"].to_numpy(), log_var(g["rv_5"]))}
        )  # fmt: skip
    return pd.DataFrame(rows)

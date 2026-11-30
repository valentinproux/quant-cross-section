"""Mesures de variance quotidienne, cibles futures et variables HAR passées.

Conventions (pré-inscrites, docs/journal.md phase 3A) :
- r : rendement quotidien total, close à close.
- Variance réalisée future sur h séances, à l'origine t :
      RV_h(t) = (1/h) Σ_{i=1..h} r²_{t+i}       (connue à la clôture de t+h)
- Variables HAR passées, à t (connues à la clôture de t) :
      RV_d(t) = r²_t ; RV_w(t) = moyenne de r² sur t−4..t ; RV_m(t) = moyenne sur t−21..t
- Garman-Klass (proxy de robustesse, à partir de l'OHLC du jour) :
      σ²_GK = ½ [ln(H/L)]² − (2 ln 2 − 1) [ln(C/O)]²

Précision d'implémentation (non prévue dans la pré-inscription, sans effet sur le fond) :
un rendement nul donne r² = 0, dont le logarithme est −∞. Les variances sont donc
planchées à VAR_FLOOR = 1e-8 (une volatilité quotidienne de 0,01 %) avant tout
logarithme et dans la QLIKE.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

VAR_FLOOR = 1e-8
HORIZONS = (1, 5, 22)


def garman_klass(df: pd.DataFrame) -> pd.Series:
    """Variance quotidienne de Garman-Klass (open, high, low, close du même jour)."""
    hl = np.log(df["high"] / df["low"])
    co = np.log(df["close"] / df["open"])
    return (0.5 * hl**2 - (2 * np.log(2) - 1) * co**2).clip(lower=0)


def add_measures(daily: pd.DataFrame, horizons=HORIZONS) -> pd.DataFrame:
    """Ajoute, par action et dans l'ordre chronologique : r2, gk, rv_w, rv_m (passés) et
    rv_<h>, gk_<h> (futurs). `daily` : ticker, date, ret, open, high, low, close.

    Les fenêtres n'utilisent que des séances consécutives de la série de l'action : une
    valeur est manquante si la fenêtre n'est pas complète.
    """
    d = daily.sort_values(["ticker", "date"]).copy()
    d["r2"] = d["ret"] ** 2
    d["gk"] = garman_klass(d)
    g = d.groupby("ticker", sort=False)
    d["rv_w"] = g["r2"].transform(lambda s: s.rolling(5, min_periods=5).mean())
    d["rv_m"] = g["r2"].transform(lambda s: s.rolling(22, min_periods=22).mean())
    for h in horizons:
        # Moyenne des h valeurs suivantes : fenêtre glissante décalée de −h.
        fwd = g["r2"].transform(lambda s, h=h: s.rolling(h, min_periods=h).mean().shift(-h))
        d[f"rv_{h}"] = fwd
        d[f"gk_{h}"] = g["gk"].transform(
            lambda s, h=h: s.rolling(h, min_periods=h).mean().shift(-h)
        )
    return d


def log_var(x: pd.Series | np.ndarray) -> np.ndarray:
    return np.log(np.maximum(np.asarray(x, dtype=float), VAR_FLOOR))

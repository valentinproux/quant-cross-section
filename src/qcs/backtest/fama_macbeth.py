"""Régression de Fama-MacBeth : effet marginal d'une variable, les autres étant données.

À chaque date, on régresse la cible sur toutes les variables ; on moyenne ensuite les
coefficients dans le temps, avec un t de Newey-West.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from qcs.backtest.metrics import newey_west_mean


def monthly_coefficients(data: pd.DataFrame, target: str, features: list[str]) -> pd.DataFrame:
    """Coefficients par date. Les variables constantes à une date y sont ignorées."""
    out = {}
    for date, g in data.dropna(subset=[target, *features]).groupby("date"):
        cols = [c for c in features if g[c].nunique() > 1]
        if len(g) < 2 * (len(cols) + 1):
            continue
        X = np.column_stack([np.ones(len(g)), g[cols].to_numpy(dtype=float)])
        coef, *_ = np.linalg.lstsq(X, g[target].to_numpy(dtype=float), rcond=None)
        out[date] = pd.Series(coef[1:], index=cols)
    return pd.DataFrame(out).T.reindex(columns=features)


def fama_macbeth(data: pd.DataFrame, target: str, features: list[str]) -> pd.DataFrame:
    """Moyenne, t de Newey-West et nombre de mois de chaque coefficient."""
    c = monthly_coefficients(data, target, features)
    rows = {}
    for f in features:
        if c[f].notna().sum() < 2:  # variable constante tous les mois : jamais estimée
            rows[f] = {"mean": np.nan, "t": np.nan, "months": int(c[f].notna().sum())}
            continue
        mean, t = newey_west_mean(c[f].dropna())
        rows[f] = {"mean": mean, "t": t, "months": int(c[f].notna().sum())}
    return pd.DataFrame(rows).T

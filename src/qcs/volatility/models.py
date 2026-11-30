"""Modèles de référence de prévision de variance (benchmarks économétriques).

- HAR-log (Corsi 2009, en logarithmes) : la variance future dépend de la variance du
  jour, de la semaine et du mois passés. Trois horizons de mémoire suffisent à imiter la
  mémoire longue. Estimé par action, ou groupé sur toutes les actions.
- GARCH(1,1) : σ²_t = ω + α ε²_{t−1} + β σ²_{t−1}. La variance réagit aux chocs (α) et
  persiste (β).
- GJR-GARCH(1,1) : ajoute γ ε²_{t−1} quand ε_{t−1} < 0. Un choc négatif augmente plus la
  variance qu'un choc positif (effet de levier).
- Naïf : la variance des 22 dernières séances continue.

Retour en variance d'une prévision faite en log : si log RV = μ + e avec e de variance
s², alors E[RV] = exp(μ + s²/2) (correction de Jensen, sous hypothèse normale). C'est la
correction pré-inscrite. Elle est fausse quand e n'est pas normale : à h = 1, log r² suit
une loi log-χ² très asymétrique (variance ≈ 4,9), et exp(s²/2) ≈ 11,8 surestime le
facteur correct (≈ 3,6) d'un facteur ≈ 3. Amendement post-hoc (2026-11-30) : correction
de Duan (« smearing »), E[RV] = exp(μ) × moyenne(exp(e)), valable quelle que soit la loi.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from arch import arch_model

from qcs.volatility.measures import log_var

HAR_MIN_OBS = 500
GARCH_WINDOW = 1000


def har_design(df: pd.DataFrame) -> np.ndarray:
    return np.column_stack(
        [np.ones(len(df)), log_var(df["r2"]), log_var(df["rv_w"]), log_var(df["rv_m"])]
    )


def har_fit(train: pd.DataFrame, target: str) -> tuple[np.ndarray, float, float] | None:
    """OLS de log RV_h sur les variables HAR.

    Renvoie (coefficients, variance résiduelle, facteur de Duan = moyenne de exp(résidus)).
    """
    t = train.dropna(subset=["r2", "rv_w", "rv_m", target])
    if len(t) < HAR_MIN_OBS:
        return None
    X, y = har_design(t), log_var(t[target])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    return coef, float(resid.var(ddof=X.shape[1])), float(np.mean(np.exp(resid)))


def har_predict(
    df: pd.DataFrame, coef: np.ndarray, resid_var: float, smear: float, correction: str = "normal"
) -> np.ndarray:
    """Prévision en variance. correction = "normal" (pré-inscrite) ou "duan" (amendement)."""
    mu = har_design(df) @ coef
    if correction == "normal":
        return np.exp(mu + 0.5 * resid_var)
    if correction == "duan":
        return np.exp(mu) * smear
    raise ValueError(f"Correction inconnue : {correction}")


def garch_forecasts(
    returns: pd.Series,
    cutoff: pd.Timestamp,
    test_end: pd.Timestamp,
    horizons: tuple[int, ...],
    gjr: bool,
) -> pd.DataFrame:
    """Prévisions de variance moyenne sur h séances (une colonne par h), pour chaque
    origine de (cutoff, test_end].

    Paramètres estimés sur les GARCH_WINDOW dernières séances ≤ cutoff, puis fixés ; la
    variance conditionnelle est mise à jour chaque jour avec les rendements observés
    (la prévision à l'origine t n'utilise que les rendements ≤ t). Une seule estimation
    sert à tous les horizons.
    """
    r = returns.dropna()
    hist = r[r.index <= cutoff].iloc[-GARCH_WINDOW:]
    if len(hist) < HAR_MIN_OBS or (r.index > cutoff).sum() == 0:
        return pd.DataFrame(columns=list(horizons), dtype=float)
    data = r[(r.index >= hist.index[0]) & (r.index <= test_end)] * 100  # en %
    model = arch_model(data, mean="Constant", vol="GARCH", p=1, o=1 if gjr else 0, q=1, dist="t")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = model.fit(last_obs=hist.index[-1], disp="off", show_warning=False)
        fc = res.forecast(horizon=max(horizons), start=hist.index[-1], reindex=False)
    var = fc.variance / 1e4  # en décimal²
    out = pd.DataFrame({h: var.iloc[:, :h].mean(axis=1) for h in horizons})
    return out[out.index > cutoff]

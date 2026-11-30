"""Features de marché, calculées uniquement à partir des prix connus à la date de formation.

Conventions :
- la **date de formation** du mois t est la dernière séance du mois (calendrier de SPY) ;
- un **rendement mensuel** est le produit des rendements quotidiens totaux du mois. Il
  n'est défini que si le titre a un rendement **chaque séance** du mois : un mois
  incomplet (introduction en bourse, trou de données) donne une valeur manquante plutôt
  qu'un rendement partiel trompeur.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MOMENTUM_MONTHS = 11  # de t-11 à t-1 inclus : « 12-1 », on saute le mois t
VOL_WINDOW = 63  # ≈ 3 mois de séances
VOL_MIN_OBS = 50


def month_end_dates(calendar: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Dernière séance de chaque mois du calendrier."""
    s = pd.Series(calendar.sort_values(), index=calendar.sort_values())
    return pd.DatetimeIndex(s.groupby(s.index.to_period("M")).max().to_numpy())


def monthly_returns(daily: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """Matrice (fin de mois × ticker) des rendements mensuels totaux.

    `daily` : colonnes ticker, date, ret (rendement total quotidien).
    """
    cal = pd.Series(1, index=calendar.sort_values())
    sessions = cal.groupby(cal.index.to_period("M")).size()
    d = daily.dropna(subset=["ret"]).assign(
        month=lambda x: x["date"].dt.to_period("M"), lr=lambda x: np.log1p(x["ret"])
    )
    g = d.groupby(["month", "ticker"])["lr"]
    out = pd.DataFrame({"r": np.expm1(g.sum()), "n": g.size()}).reset_index()
    out = out[out["n"].to_numpy() == out["month"].map(sessions).to_numpy()]
    wide = out.pivot(index="month", columns="ticker", values="r")
    ends = month_end_dates(calendar)
    wide.index = pd.DatetimeIndex(
        [ends[ends.to_period("M") == m][0] for m in wide.index], name="date"
    )
    return wide.sort_index()


def momentum_12_1(mret: pd.DataFrame) -> pd.DataFrame:
    """Rendement composé des mois t-11 à t-1 (on saute le mois t, sujet au reversal).

    Exige les 11 mois : sinon valeur manquante.
    """
    lagged = np.log1p(mret.shift(1))
    total = lagged.rolling(MOMENTUM_MONTHS, min_periods=MOMENTUM_MONTHS).sum()
    return np.expm1(total)


def reversal_1m(mret: pd.DataFrame) -> pd.DataFrame:
    """Rendement du mois t (le plus récent)."""
    return mret.copy()


def volatility(daily: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Écart-type des rendements quotidiens sur les 63 dernières séances jusqu'à t incluse
    (au moins 50 observations). Non annualisé."""
    wide = daily.pivot(index="date", columns="ticker", values="ret").sort_index()
    vol = wide.rolling(VOL_WINDOW, min_periods=VOL_MIN_OBS).std()
    return vol.reindex(dates)

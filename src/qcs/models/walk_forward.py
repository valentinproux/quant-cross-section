"""Découpage temporel walk-forward, avec embargo et purge.

Pourquoi pas un découpage aléatoire (train/test split classique) : les données sont
temporelles. Mélanger des mois futurs dans l'entraînement ferait apprendre au modèle des
régularités qu'il ne pouvait pas connaître.

Règles (cible = rendement du mois t+1, connu seulement à la fin du mois t+1) :
- Année de test Y : dates de formation de janvier à décembre Y.
- Entraînement : dates s ≤ décembre(Y−1) − 1 mois (la cible de s doit être connue à la
  date d'entraînement, fin décembre Y−1) − `embargo` mois. Avec embargo = 1 : s ≤ octobre Y−1.
- Validation interne (choix des hyperparamètres) : les `val_months` derniers mois de la
  fenêtre d'entraînement. Sous-fenêtre d'apprentissage : s ≤ premier mois de validation
  − 2 mois. Cette **purge** évite que la cible d'une date d'apprentissage (rendement du
  mois s+1) soit aussi une feature d'une date de validation (le reversal à s+1 est
  exactement ce rendement).
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Split:
    test_year: int
    train_dates: pd.DatetimeIndex
    test_dates: pd.DatetimeIndex
    fit_dates: pd.DatetimeIndex  # sous-fenêtre d'apprentissage (validation interne)
    val_dates: pd.DatetimeIndex


def _months_before(dates: pd.DatetimeIndex, period: pd.Period) -> pd.DatetimeIndex:
    return dates[dates.to_period("M") <= period]


def annual_splits(
    dates: pd.DatetimeIndex,
    first_test_year: int,
    last_test_date: pd.Timestamp,
    *,
    embargo: int = 1,
    val_months: int = 24,
) -> list[Split]:
    dates = pd.DatetimeIndex(sorted(dates))
    splits = []
    for year in range(first_test_year, last_test_date.year + 1):
        test = dates[(dates.year == year) & (dates <= last_test_date)]
        if test.empty:
            continue
        last_train = pd.Period(f"{year - 1}-12", "M") - 1 - embargo
        train = _months_before(dates, last_train)
        val = train[-val_months:]
        fit = _months_before(train, val[0].to_period("M") - 2)
        if len(fit) == 0:
            raise ValueError(f"Fenêtre d'entraînement trop courte pour l'année {year}")
        splits.append(Split(year, train, test, fit, val))
    return splits

"""Modèles de prédiction du rang transversal du rendement du mois suivant.

Interface commune : fit(X, y) puis predict(X). X = rangs signés + indicateurs de valeur
manquante ; y = rang centré du rendement du mois suivant.
"""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


class Composite:
    """Moyenne des rangs signés, sans apprentissage : la référence à battre."""

    def __init__(self, features: list[str]) -> None:
        self.features = features

    def fit(self, X: pd.DataFrame, y: pd.Series) -> Composite:
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X[self.features].mean(axis=1).to_numpy()


class RidgeModel:
    """Régression linéaire pénalisée (L2). La pénalité α réduit les coefficients vers 0 :
    utile quand le signal est faible et le bruit fort."""

    def __init__(self, alpha: float) -> None:
        self.alpha = alpha
        self.model = Ridge(alpha=alpha)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> RidgeModel:
        self.model.fit(X.to_numpy(), y.to_numpy())
        self.columns = list(X.columns)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X[self.columns].to_numpy())

    def coefficients(self) -> pd.Series:
        return pd.Series(self.model.coef_, index=self.columns)


class LGBModel:
    """Arbres de décision boostés (LightGBM), réglés pour être déterministes."""

    BASE = {
        "objective": "regression",
        "learning_rate": 0.02,
        "min_child_samples": 200,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "random_state": 42,
        "deterministic": True,
        "force_row_wise": True,
        "n_jobs": 1,
        "verbose": -1,
    }

    def __init__(self, num_leaves: int, n_estimators: int) -> None:
        self.params: dict[str, Any] = {
            **self.BASE, "num_leaves": num_leaves, "n_estimators": n_estimators
        }  # fmt: skip
        self.model = lgb.LGBMRegressor(**self.params)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> LGBModel:
        self.model.fit(X, y)
        self.columns = list(X.columns)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X[self.columns])

    def importances(self) -> pd.Series:
        gain = self.model.booster_.feature_importance(importance_type="gain")
        return pd.Series(gain / gain.sum(), index=self.columns)


# Grilles pré-inscrites (docs/journal.md, phase 2B).
RIDGE_GRID = [{"alpha": a} for a in (1.0, 10.0, 100.0, 1_000.0, 10_000.0)]
LGB_GRID = [{"num_leaves": nl, "n_estimators": ne} for nl in (7, 15) for ne in (200, 500)]

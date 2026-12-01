"""LightGBM global de prévision de log-volatilité (phase 3B).

Ne jamais importer ce module dans un processus qui utilise PyTorch : LightGBM et PyTorch
embarquent chacun leur runtime OpenMP, et PyTorch se bloque une fois LightGBM chargé
(constaté le 2026-11-30). Les étapes LightGBM et réseaux tournent dans des processus séparés.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

SEED = 42
N_THREADS = 8

LGB_PARAMS = {
    "objective": "regression",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 1000,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "seed": SEED,
    "deterministic": True,
    "force_row_wise": True,
    "num_threads": N_THREADS,
    "verbose": -1,
}


def fit_lgb(fit: pd.DataFrame, val: pd.DataFrame, features: list[str], target: str):
    """Arbres boostés avec arrêt précoce sur la validation. Renvoie (modèle, facteur de Duan)."""
    dtr = lgb.Dataset(fit[features], fit[target])
    dva = lgb.Dataset(val[features], val[target], reference=dtr)
    model = lgb.train(
        LGB_PARAMS, dtr, num_boost_round=2000, valid_sets=[dva],
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )  # fmt: skip
    resid = fit[target].to_numpy() - model.predict(
        fit[features], num_iteration=model.best_iteration
    )
    return model, float(np.mean(np.exp(resid)))

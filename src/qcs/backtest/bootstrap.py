"""Bootstrap par blocs mobiles : intervalles de confiance pour des séries mensuelles.

Des blocs de 12 mois consécutifs sont tirés avec remise jusqu'à reconstituer la longueur
de la série. Les blocs préservent les liens entre mois voisins, qu'un tirage mois par mois
détruirait. Pour comparer deux séries, on tire les **mêmes** mois dans les deux (bootstrap
apparié) : leur dépendance commune au marché est ainsi prise en compte.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

BLOCK = 12
N_BOOT = 2000
SEED = 42


def block_indices(n: int, block: int = BLOCK, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """(n_boot, n) indices de mois tirés par blocs mobiles."""
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    return (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n]


def ann_sharpe(x: np.ndarray) -> np.ndarray:
    return x.mean(axis=-1) / x.std(axis=-1, ddof=1) * np.sqrt(12)


def mean(x: np.ndarray) -> np.ndarray:
    return x.mean(axis=-1)


def interval(a: pd.Series, stat: Callable, b: pd.Series | None = None) -> dict[str, float]:
    """Estimation et intervalle à 95 % de stat(a), ou de stat(a) − stat(b) sur mois communs."""
    d = pd.concat([a, b] if b is not None else [a], axis=1).dropna().to_numpy(dtype=float)
    idx = block_indices(len(d))
    point, boot = stat(d[:, 0]), stat(d[:, 0][idx])
    if b is not None:
        point, boot = point - stat(d[:, 1]), boot - stat(d[:, 1][idx])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"estimate": float(point), "lo": float(lo), "hi": float(hi), "n": len(d)}

"""Séquences pour les réseaux (phase 3B), en numpy pur (aucune dépendance à PyTorch).

Pour une origine t, la séquence = les SEQ_LEN dernières lignes de la même action jusqu'à t
incluse (jamais le futur, jamais une autre action). Les variables sont standardisées avec
la moyenne et l'écart-type de lignes d'entraînement uniquement.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

SEQ_LEN = 66


@dataclass
class SequenceData:
    """Variables standardisées, alignées sur la table triée par (ticker, date)."""

    seq: np.ndarray  # (N, n_seq)
    static: np.ndarray  # (N, n_static)
    y: np.ndarray  # (N, n_targets), NaN si inconnue
    valid_start: np.ndarray  # (N,) bool : au moins SEQ_LEN lignes de la même action jusqu'à i

    def batch(self, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(séquences (B, SEQ_LEN, n_seq), statiques (B, n_static)) des lignes `idx`."""
        window = idx[:, None] - np.arange(SEQ_LEN - 1, -1, -1)[None, :]
        return self.seq[window], self.static[idx]


def make_sequences(
    table: pd.DataFrame,
    seq_cols: list[str],
    static_cols: list[str],
    targets: list[str],
    stats_rows: np.ndarray,
) -> SequenceData:
    """`table` triée par (ticker, date). `stats_rows` : lignes servant à la standardisation."""

    def standardize(cols):
        x = table[cols].to_numpy(dtype=np.float64)
        mu, sd = np.nanmean(x[stats_rows], axis=0), np.nanstd(x[stats_rows], axis=0)
        z = (x - mu) / np.where(sd > 0, sd, 1.0)
        return np.nan_to_num(z, nan=0.0).astype(np.float32)

    pos = table.groupby("ticker", sort=False).cumcount().to_numpy()
    return SequenceData(
        seq=standardize(seq_cols),
        static=standardize(static_cols),
        y=table[targets].to_numpy(dtype=np.float32),
        valid_start=pos >= SEQ_LEN - 1,
    )

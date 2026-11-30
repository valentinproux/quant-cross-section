"""Préparation des features en coupe transversale (mois par mois).

Chaque feature est transformée, à chaque date, en rang centré dans [-0,5 ; +0,5] parmi
les actions de cette date. Une valeur manquante devient 0 (la médiane du mois) et une
colonne `<feature>_missing` le signale.

Pourquoi des rangs :
- ils neutralisent les valeurs extrêmes sans seuil arbitraire (rentabilité à 7,5 pour une
  société aux capitaux propres minuscules → simplement « la plus haute du mois ») ;
- ils rendent les features comparables entre elles et entre les années.

Pourquoi c'est sans fuite : chaque date n'utilise que ses propres lignes. Une moyenne ou
un écart-type calculé sur toute la période mélangerait le futur dans le passé.
"""

from __future__ import annotations

import pandas as pd


def cross_sectional_rank(panel: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Rangs centrés par date. Renvoie date, ticker, <features>, <features>_missing."""
    out = panel[["date", "ticker"]].copy()
    g = panel.groupby("date")
    for c in features:
        r = g[c].rank(pct=True, method="average")
        n = g[c].transform("count")
        # Rang centré : ((rang - 0,5) / n) - 0,5 ramené à [-0,5 ; +0,5] ; pct=True donne rang/n.
        centered = r - (0.5 / n) - 0.5
        out[f"{c}_missing"] = panel[c].isna().astype("int8")
        out[c] = centered.fillna(0.0)
    return out


def signed(ranks: pd.DataFrame, signs: dict[str, int]) -> pd.DataFrame:
    """Applique le signe attendu par la littérature (+1 : long le haut du rang)."""
    out = ranks.copy()
    for c, s in signs.items():
        if s not in (-1, 1):
            raise ValueError(f"Signe invalide pour {c} : {s}")
        out[c] = out[c] * s
    return out


# Signes de la littérature (pré-inscrits dans docs/journal.md, phase 2A).
LITERATURE_SIGNS = {
    "size": -1,  # petites capitalisations
    "book_to_market": 1,  # value
    "op_profitability": 1,  # rentabilité
    "asset_growth": -1,  # faible investissement
    "accruals": -1,  # faibles accruals
    "momentum_12_1": 1,  # gagnantes
    "reversal_1m": -1,  # perdantes du dernier mois
    "volatility_3m": -1,  # faible volatilité
}

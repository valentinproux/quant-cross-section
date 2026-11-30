"""Contrôles automatiques de qualité des prix quotidiens.

Les prix gratuits ont des défauts connus : splits mal ajustés, jours manquants, cours
figés, valeurs aberrantes. Ils pèsent surtout sur la volatilité (un faux saut de prix
crée une fausse volatilité). Chaque contrôle renvoie un compte par ticker. On signale
sans corriger : la correction éventuelle se décide au cas par cas et se documente.
"""

from __future__ import annotations

import pandas as pd

EXTREME_RETURN = 0.5  # |rendement journalier| > 50 % : à vérifier (split oublié ?)
STALE_RUN = 5  # cours identique ≥ 5 séances d'affilée : cotation figée ?
ADJ_TOLERANCE = 1e-3  # écart toléré entre notre rendement total et celui d'adjclose


def trading_calendar(reference: pd.DataFrame) -> pd.DatetimeIndex:
    """Calendrier des séances, déduit d'une série de référence très liquide (SPY)."""
    return pd.DatetimeIndex(reference["date"]).sort_values()


def _longest_run(values: pd.Series) -> int:
    if values.empty:
        return 0
    groups = (values != values.shift()).cumsum()
    return int(groups.value_counts().max())


def quality_report(df: pd.DataFrame, calendar: pd.DatetimeIndex) -> dict[str, float]:
    """Indicateurs de qualité d'une série (après `prices.add_derived`)."""
    if df.empty:
        return {"n_days": 0}
    first, last = df["date"].min(), df["date"].max()
    expected = calendar[(calendar >= first) & (calendar <= last)]
    present = pd.DatetimeIndex(df["date"])
    ret = df["ret"]
    eps = 1e-6
    lo_bad = df["low"] > df[["open", "close"]].min(axis=1) + eps
    hi_bad = df["high"] < df[["open", "close"]].max(axis=1) - eps
    diff = (df["ret"] - df["ret_adj"]).abs()
    return {
        "n_days": len(df),
        "first": first,
        "last": last,
        "missing_days": int((~expected.isin(present)).sum()),
        "extra_days": int((~present.isin(expected)).sum()),
        "extreme_returns": int((ret.abs() > EXTREME_RETURN).sum()),
        "extreme_on_split_day": int(
            ((ret.abs() > EXTREME_RETURN) & (df["split_ratio"] != 1)).sum()
        ),
        "nonpositive_close": int((df["close"] <= 0).sum()),
        "ohlc_inconsistent": int((lo_bad | hi_bad).sum()),
        "longest_stale_run": _longest_run(df["close"]),
        "adj_mismatch_days": int((diff > ADJ_TOLERANCE).sum()),
        "n_splits": int((df["split_ratio"] != 1).sum()),
        "n_dividends": int((df["dividend"] > 0).sum()),
        "orphan_events": int(df.attrs.get("orphan_events", 0)),
    }

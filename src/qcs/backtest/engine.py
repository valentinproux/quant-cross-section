"""Moteur de backtest mensuel : poids → rendements, rotation, coûts.

Conventions
-----------
- À chaque date de formation t, le portefeuille est défini par des poids w_t (somme des
  longs = +1, somme des shorts = −1 pour un long-short : levier brut de 2).
- Les poids sont **exécutés** à une date d'exécution e_t : la clôture de t (cas standard)
  ou la clôture de la séance suivante (robustesse : on ne peut pas toujours trader au
  cours qui sert à calculer le signal).
- Rendement de détention de l'action i : produit des rendements quotidiens sur
  (e_t, e_{t+1}]. Il n'est défini que si l'action a un rendement chaque séance.
- **Rotation** : montant échangé Σ|w_t − w̃_{t−1}|, où w̃_{t−1} sont les poids précédents
  après dérive (ils ont bougé avec les prix pendant la détention). Remplacer entièrement
  un long-short à levier 2 correspond à une rotation de 4.
- **Coûts** = rotation × c, avec c en points de base par dollar échangé.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------- portefeuilles


def quantile_weights(
    signals: pd.DataFrame,
    signal_col: str,
    *,
    n_bins: int = 10,
    weighting: str = "equal",
    long_bins: tuple[int, ...] | None = None,
    short_bins: tuple[int, ...] | None = None,
    mcap_col: str = "mcap",
) -> pd.DataFrame:
    """Long-short par quantiles du signal, à chaque date.

    Par défaut : long le quantile le plus haut, short le plus bas. Chaque jambe pèse 1
    (pondération égale ou par capitalisation au sein de la jambe).
    Renvoie date, ticker, weight.
    """
    if weighting not in ("equal", "value"):
        raise ValueError("weighting doit être 'equal' ou 'value'")
    long_bins = long_bins or (n_bins - 1,)
    short_bins = short_bins or (0,)
    d = signals.dropna(subset=[signal_col]).copy()
    if weighting == "value":
        d = d.dropna(subset=[mcap_col])
    d["bin"] = d.groupby("date")[signal_col].transform(
        lambda s: pd.qcut(s.rank(method="first"), n_bins, labels=False)
    )
    d["side"] = np.select([d["bin"].isin(long_bins), d["bin"].isin(short_bins)], [1.0, -1.0], 0.0)
    d = d[d["side"] != 0]
    base = d[mcap_col] if weighting == "value" else pd.Series(1.0, index=d.index)
    leg_total = base.groupby([d["date"], d["side"]]).transform("sum")
    d["weight"] = d["side"] * base / leg_total
    return d[["date", "ticker", "weight"]].reset_index(drop=True)


# ---------------------------------------------------------------------- rendements


def execution_dates(
    formation: pd.DatetimeIndex, calendar: pd.DatetimeIndex, lag: int = 0
) -> pd.Series:
    """Date d'exécution de chaque date de formation : la séance située `lag` séances après."""
    cal = calendar.sort_values()
    pos = cal.searchsorted(formation) + lag
    if (pos >= len(cal)).any():
        raise ValueError("Calendrier trop court pour le décalage demandé")
    return pd.Series(cal[pos], index=formation)


def holding_returns(
    daily: pd.DataFrame, exec_dates: pd.Series, calendar: pd.DatetimeIndex
) -> pd.DataFrame:
    """Rendement de chaque action entre deux exécutions consécutives : (e_t, e_{t+1}].

    daily : ticker, date, ret (rendement total quotidien).
    Renvoie formation_date, ticker, hold_ret (manquant si une séance manque).
    """
    e = exec_dates.sort_index()
    cal = calendar.sort_values()
    starts, ends = e.to_numpy()[:-1], e.to_numpy()[1:]
    # Numéro de période de chaque séance : séances de (e_k, e_{k+1}] → période k.
    period_of_session = pd.Series(np.searchsorted(starts, cal, side="left") - 1, index=cal)
    period_of_session[(cal <= starts[0]) | (cal > ends[-1])] = -1
    n_sessions = period_of_session[period_of_session >= 0].value_counts()

    d = daily.dropna(subset=["ret"])[["ticker", "date", "ret"]]
    d = d.assign(period=d["date"].map(period_of_session), lr=np.log1p(d["ret"]))
    d = d[d["period"] >= 0]
    g = d.groupby(["period", "ticker"])["lr"]
    out = pd.DataFrame({"lr": g.sum(), "n": g.size()}).reset_index()
    out = out[out["n"].to_numpy() == out["period"].map(n_sessions).to_numpy()]
    out["hold_ret"] = np.expm1(out["lr"])
    out["formation_date"] = out["period"].map(dict(enumerate(e.index[:-1])))
    return out[["formation_date", "ticker", "hold_ret"]]


def run_backtest(
    weights: pd.DataFrame, returns: pd.DataFrame, cost_bps: float | list[float] = 0.0
) -> pd.DataFrame:
    """Rendements mensuels du portefeuille.

    weights : date, ticker, weight.  returns : formation_date, ticker, hold_ret.
    Une action sans rendement de détention compte pour 0 (et est comptée dans `n_missing`).
    Renvoie, par date de formation : gross, traded (rotation), n_long, n_short, n_missing,
    et net_<c>bps pour chaque coût demandé.
    """
    costs = [cost_bps] if np.isscalar(cost_bps) else list(cost_bps)
    r = returns.rename(columns={"formation_date": "date"})
    w = weights.merge(r, on=["date", "ticker"], how="left")
    w["n_missing"] = w["hold_ret"].isna()
    w["hold_ret"] = w["hold_ret"].fillna(0.0)
    w["contrib"] = w["weight"] * w["hold_ret"]

    rows = []
    prev: pd.Series | None = None
    for date, g in w.groupby("date", sort=True):
        cur = g.set_index("ticker")["weight"]
        if prev is None:
            traded = cur.abs().sum()
        else:
            all_t = cur.index.union(prev.index)
            traded = (
                (cur.reindex(all_t, fill_value=0) - prev.reindex(all_t, fill_value=0)).abs().sum()
            )
        # Poids après dérive pendant la détention (base de la prochaine rotation).
        prev = g.set_index("ticker")["weight"] * (1 + g.set_index("ticker")["hold_ret"])
        rows.append(
            {
                "date": date,
                "gross": g["contrib"].sum(),
                "traded": traded,
                "n_long": int((g["weight"] > 0).sum()),
                "n_short": int((g["weight"] < 0).sum()),
                "n_missing": int(g["n_missing"].sum()),
            }
        )
    out = pd.DataFrame(rows).set_index("date")
    for c in costs:
        out[f"net_{c:g}bps"] = out["gross"] - out["traded"] * c / 1e4
    return out

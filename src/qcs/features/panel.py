"""Assemblage des panels quotidien et mensuel.

Toutes les entrées sont réunies dans `PanelInputs`. `truncate(inputs, t)` supprime ce qui
n'était pas connu à t : c'est la base du test de non-fuite (les features à t calculées
avec les entrées complètes ou tronquées doivent être identiques).

Ce qui n'est PAS tronqué, volontairement :
- `mapping` (ticker → CIK) et `validity` (statut des séries de prix) servent à *identifier*
  les sociétés et la provenance des données, pas à prédire. Ils utilisent pourtant de
  l'information postérieure (correspondance SEC actuelle, historique Yahoo effacé à la
  radiation). Ce n'est pas une fuite dans les features, mais c'est une **sélection de
  l'échantillon** : le biais de survie, mesuré dans docs/biais.md.
- `sic` (secteur) : la valeur actuelle est appliquée à tout l'historique (approximation).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from qcs.data.prices import USABLE_STATUS
from qcs.data.universe import members_on
from qcs.features.accounting import accounting_features, known_periods
from qcs.features.market import (
    momentum_12_1,
    month_end_dates,
    monthly_returns,
    reversal_1m,
    volatility,
)

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class PanelInputs:
    snapshots: pd.DataFrame  # date, ticker (composition de l'indice)
    mapping: pd.DataFrame  # ticker, start, end, cik, status, source
    validity: pd.DataFrame  # ticker, start, end, price_status
    daily: pd.DataFrame  # ticker, date, open, high, low, close, close_raw, volume_raw, ret
    facts: pd.DataFrame  # table longue des fondamentaux (avec `available`)
    calendar: pd.DatetimeIndex  # séances de bourse
    sic: pd.Series  # cik → code SIC


def truncate(inputs: PanelInputs, date: pd.Timestamp) -> PanelInputs:
    """Entrées réduites à ce qui était connu à la clôture du jour `date`."""
    return replace(
        inputs,
        snapshots=inputs.snapshots[inputs.snapshots["date"] <= date],
        daily=inputs.daily[inputs.daily["date"] <= date],
        facts=inputs.facts[inputs.facts["available"] <= date],
        calendar=inputs.calendar[inputs.calendar <= date],
    )


# ---------------------------------------------------------------------- appartenance


def _interval_join(rows: pd.DataFrame, intervals: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Rattache à chaque (ticker, date) les colonnes `cols` de l'intervalle [start, end)
    qui contient la date. Les lignes hors de tout intervalle sont retirées."""
    j = rows.merge(intervals[["ticker", "start", "end", *cols]], on="ticker", how="inner")
    inside = (j["date"] >= j["start"]) & (j["end"].isna() | (j["date"] < j["end"]))
    return j[inside].drop(columns=["start", "end"])


def usable_intervals(inputs: PanelInputs) -> pd.DataFrame:
    return inputs.validity[inputs.validity["price_status"].isin(USABLE_STATUS)]


def entity_ciks(
    mapping: pd.DataFrame, ticker: str, date: pd.Timestamp
) -> list[tuple[int, pd.Timestamp | None]]:
    """CIK en vigueur pour `ticker` à `date`, puis ses prédécesseurs (successions), chacun
    avec la date limite de ses dépôts utilisables.

    Les dépôts d'un prédécesseur ne sont retenus que s'ils sont **antérieurs à la date de
    succession** : après, il continue souvent de déposer comme filiale (Medtronic Inc :
    100 actions en 2015), et ses chiffres ne décrivent plus la société cotée.
    Renvoie [(cik_courant, None), (prédécesseur, date_de_succession), ...].
    """
    m = mapping[(mapping["ticker"] == ticker) & mapping["cik"].notna() & (mapping["start"] <= date)]
    current = m[m["end"].isna() | (date < m["end"])]
    if current.empty:
        return []
    cur = current.iloc[-1]
    chain: list[tuple[int, pd.Timestamp | None]] = [(int(cur["cik"]), None)]
    if cur["status"] == "succession":
        earlier = m[(m["status"] == "succession") & (m["end"] <= cur["start"])].sort_values("start")
        # On remonte la chaîne contiguë (fin d'un morceau = début du suivant).
        start = cur["start"]
        for r in earlier[::-1].itertuples():
            if r.end == start:
                chain.append((int(r.cik), r.end))
                start = r.start
    return chain


def entity_facts(facts: pd.DataFrame, chains: dict[str, list]) -> pd.DataFrame:
    """Faits de chaque entreprise sous son CIK courant : union des CIK de sa chaîne, en ne
    gardant pour un prédécesseur que les dépôts antérieurs à sa date de succession."""
    parts = []
    seen = set()
    for chain in chains.values():
        if not chain or chain[0][0] in seen:
            continue
        head = chain[0][0]
        seen.add(head)
        for cik, until in chain:
            sub = facts[facts["cik"] == cik]
            if until is not None:
                sub = sub[sub["filed"] < until]
            parts.append(sub.assign(cik=head))
    if not parts:
        return facts.iloc[0:0]
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------------- panel quotidien


def build_daily_panel(inputs: PanelInputs, rf_daily: pd.Series) -> pd.DataFrame:
    """Une ligne par (séance, ticker) pour les membres de l'indice avec des prix valides.

    rf_daily : taux sans risque quotidien indexé par date (rf_precise).
    """
    membership = inputs.snapshots  # (date de snapshot, ticker)
    d = inputs.daily
    # Membre à la date : dernier snapshot ≤ date contient le ticker.
    snap_dates = pd.DatetimeIndex(sorted(membership["date"].unique()))
    idx = snap_dates.searchsorted(d["date"].to_numpy(), side="right") - 1
    d = d.assign(snap_date=np.where(idx >= 0, snap_dates[np.clip(idx, 0, None)], pd.NaT))
    d = d.merge(
        membership.rename(columns={"date": "snap_date"}), on=["snap_date", "ticker"], how="inner"
    ).drop(columns="snap_date")
    d = _interval_join(d, usable_intervals(inputs), [])
    # Tous les intervalles de la table d'identifiants, y compris sans CIK (non résolus) :
    # un membre sans CIK garde ses prix, avec un CIK manquant.
    d = _interval_join(d, inputs.mapping, ["cik"]).astype({"cik": "Int64"})
    d["sic"] = d["cik"].map(inputs.sic)
    d["dollar_volume"] = d["close_raw"] * d["volume_raw"]
    d["ret_excess"] = d["ret"] - d["date"].map(rf_daily)
    cols = ["date", "ticker", "cik", "sic", "open", "high", "low", "close", "close_raw",
            "volume_raw", "dollar_volume", "ret", "ret_excess"]  # fmt: skip
    return d[cols].sort_values(["date", "ticker"]).reset_index(drop=True)


# ---------------------------------------------------------------------- panel mensuel

MIN_MARKET_CAP = 2e8  # 200 M$
MAX_MARKET_CAP = 5e12  # 5 000 Md$ : au-delà, erreur d'unité résiduelle sur le nombre d'actions

FEATURES = [
    "size", "book_to_market", "op_profitability", "asset_growth", "accruals",
    "momentum_12_1", "reversal_1m", "volatility_3m",
]  # fmt: skip


def monthly_features(inputs: PanelInputs, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Features à chaque date de formation `dates` (dernières séances de mois).

    Une ligne par (date, ticker) : membres de l'indice à la date, avec un intervalle de
    prix utilisable et un cours ce jour-là.
    """
    mret = monthly_returns(inputs.daily, inputs.calendar)
    mom = momentum_12_1(mret)
    rev = reversal_1m(mret)
    vol = volatility(inputs.daily, dates)
    close_raw = inputs.daily.pivot(index="date", columns="ticker", values="close_raw")
    usable = usable_intervals(inputs)
    facts = inputs.facts

    rows = []
    for i, t in enumerate(dates, 1):
        if i % 12 == 0:
            log.info("features : %d / %d mois", i, len(dates))
        members = pd.DataFrame({"ticker": members_on(inputs.snapshots, t), "date": t})
        members = _interval_join(members, usable, [])
        if t not in close_raw.index:
            continue
        price = close_raw.loc[t].reindex(members["ticker"]).to_numpy()
        members = members.assign(price=price).dropna(subset=["price"])
        if members.empty:
            continue

        # Fondamentaux : chaque entreprise sous son CIK en vigueur, prédécesseurs inclus.
        chains = {tk: entity_ciks(inputs.mapping, tk, t) for tk in members["ticker"]}
        acc = accounting_features(known_periods(entity_facts(facts, chains), t))

        members["cik"] = [ch[0][0] if ch else np.nan for ch in chains.values()]
        members = members.join(acc, on="cik")
        mcap = members["price"] * members["shares_outstanding"]
        # Capitalisation invraisemblable pour un membre du S&P 500 : nombre d'actions d'une
        # seule classe (Berkshire : actions A × cours de l'action B) ou erreur d'unité
        # résiduelle (quand les premières déclarations d'une entreprise sont fausses).
        mcap = mcap.where((mcap >= MIN_MARKET_CAP) & (mcap <= MAX_MARKET_CAP))
        members["size"] = np.log(mcap.where(mcap > 0))
        members["book_to_market"] = members["book_equity_latest"].where(
            members["book_equity_latest"] > 0
        ) / mcap.where(mcap > 0)
        for name, wide in (("momentum_12_1", mom), ("reversal_1m", rev), ("volatility_3m", vol)):
            members[name] = (
                wide.loc[t].reindex(members["ticker"]).to_numpy() if t in wide.index else np.nan
            )
        members["sic"] = members["cik"].map(inputs.sic)
        rows.append(members)

    out = pd.concat(rows, ignore_index=True)
    cols = ["date", "ticker", "cik", "sic", "price", "shares_outstanding", "book_equity_latest",
            "fy_end", "acct_last_available", *FEATURES]  # fmt: skip
    return out[cols].sort_values(["date", "ticker"]).reset_index(drop=True)


def monthly_targets(
    inputs: PanelInputs, dates: pd.DatetimeIndex, ff_monthly: pd.DataFrame
) -> pd.DataFrame:
    """Cibles du mois t+1 pour chaque (date de formation t, ticker).

    target_ret : rendement total du mois suivant (manquant si le titre n'a pas un
    rendement chaque séance du mois suivant, typiquement une radiation en cours de mois).
    """
    mret = monthly_returns(inputs.daily, inputs.calendar)
    nxt = mret.shift(-1)  # à la date t : rendement du mois t+1
    long = nxt.stack(future_stack=True).rename("target_ret").reset_index()
    long = long[long["date"].isin(dates)]
    ff = ff_monthly.assign(month=ff_monthly["date"].dt.to_period("M"))
    nxt_month = long["date"].dt.to_period("M") + 1
    rf = nxt_month.map(ff.set_index("month")["rf"])
    mkt = nxt_month.map(ff.set_index("month")["mkt_rf"]) + rf
    long["target_ret_excess"] = long["target_ret"] - rf
    long["target_ret_mkt"] = long["target_ret"] - mkt
    return long


def build_monthly_panel(
    inputs: PanelInputs, dates: pd.DatetimeIndex, ff_monthly: pd.DataFrame
) -> pd.DataFrame:
    feats = monthly_features(inputs, dates)
    targets = monthly_targets(inputs, dates, ff_monthly)
    panel = feats.merge(targets, on=["date", "ticker"], how="left")
    panel["target_rank"] = panel.groupby("date")["target_ret"].rank(pct=True)
    return panel


def formation_dates(
    calendar: pd.DatetimeIndex, first: pd.Timestamp, last: pd.Timestamp
) -> pd.DatetimeIndex:
    ends = month_end_dates(calendar)
    return ends[(ends >= first) & (ends <= last)]


def truncation_check(inputs: PanelInputs, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Test de non-fuite : pour chaque date t, compare les features calculées avec toutes
    les entrées et avec les entrées tronquées à t. Renvoie, par date, le nombre de lignes
    et le nombre de valeurs différentes (doit être 0)."""
    cols = ["ticker", "cik", "price", "shares_outstanding", "book_equity_latest", *FEATURES]
    full = monthly_features(inputs, dates).set_index(["date", "ticker"])
    rows = []
    for t in dates:
        trunc = monthly_features(truncate(inputs, t), pd.DatetimeIndex([t])).set_index(
            ["date", "ticker"]
        )
        a = full.loc[[t]].sort_index()
        b = trunc.sort_index()
        same_index = a.index.equals(b.index)
        n_diff = (
            int(
                (
                    ~np.isclose(
                        a[cols[2:]].astype(float),
                        b[cols[2:]].astype(float),
                        equal_nan=True,
                        rtol=0,
                        atol=0,
                    )
                ).sum()
            )
            if same_index
            else -1
        )
        rows.append({"date": t, "rows": len(a), "same_rows": same_index, "n_diff": n_diff})
    return pd.DataFrame(rows)

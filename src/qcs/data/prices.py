"""Prix quotidiens : lecture des réponses Yahoo, rendements totaux, contrôle d'identité.

Conventions Yahoo (vérifiées sur AAPL autour du split 4:1 du 31/08/2020) :
- `close`, `open`, `high`, `low`, `volume` et le montant des dividendes sont **ajustés des
  splits** (rétroactivement, à la date du téléchargement), mais pas des dividendes ;
- `adjclose` est ajusté des splits **et** des dividendes.

Ce qu'on en tire :
- rendement total du jour t : r_t = (close_t + dividende_t) / close_{t-1} - 1.
  Les splits sont neutres, puisque close et dividendes sont dans la même unité ajustée.
  On le recoupe avec la variation d'adjclose ;
- cours **réel d'époque** (`close_raw`) : close × produit des ratios des splits
  postérieurs à t. Indispensable pour la taille (cours × nombre d'actions SEC) : avec le
  close ajusté, la capitalisation d'Apple en 2019 serait divisée par 4. Ce serait une
  fuite subtile, car l'ajustement utilise un split qui n'avait pas encore eu lieu.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

PRICE_COLUMNS = [
    "date",
    "open",
    "high",
    "low",
    "close",
    "adjclose",
    "volume",
    "dividend",
    "split_ratio",
]


def _empty() -> pd.DataFrame:
    df = pd.DataFrame({c: pd.Series(dtype="float64") for c in PRICE_COLUMNS})
    df["date"] = pd.Series(dtype="datetime64[ns]")
    df.attrs["orphan_events"] = 0
    return df


def _local_dates(timestamps: Any, tz: str) -> pd.DatetimeIndex:
    """Horodatages Unix (UTC) → date de séance dans le fuseau de la bourse.

    Yahoo horodate chaque séance à l'ouverture (9h30 à New York = 13h30 ou 14h30 UTC) :
    la date UTC et la date locale coïncident ici, mais convertir explicitement évite une
    erreur d'un jour sur d'autres places ou d'autres conventions.
    """
    idx = pd.to_datetime(pd.Series(timestamps, dtype="int64"), unit="s", utc=True)
    return pd.DatetimeIndex(idx.dt.tz_convert(tz).dt.tz_localize(None).dt.normalize())


def _events(events: dict, kind: str, tz: str, value) -> pd.Series:
    """Événements (dividendes ou splits) indexés par date de séance locale."""
    items = list((events.get(kind) or {}).values())
    if not items:
        return pd.Series(dtype="float64")
    dates = _local_dates([int(v["date"]) for v in items], tz)
    return pd.Series([float(value(v)) for v in items], index=dates, dtype="float64")


def parse_chart(payload: dict[str, Any]) -> pd.DataFrame:
    """Réponse brute de l'API chart → une ligne par séance (colonnes PRICE_COLUMNS).

    Renvoie un tableau vide si Yahoo n'a pas de données (titre radié, ticker inconnu).
    """
    result = (payload.get("chart") or {}).get("result")
    if not result or not result[0].get("timestamp"):
        return _empty()
    r = result[0]
    tz = r["meta"].get("exchangeTimezoneName", "America/New_York")
    quote = r["indicators"]["quote"][0]
    adj = (r["indicators"].get("adjclose") or [{}])[0].get("adjclose")

    df = pd.DataFrame(
        {
            "date": _local_dates(r["timestamp"], tz),
            "open": quote.get("open"),
            "high": quote.get("high"),
            "low": quote.get("low"),
            "close": quote.get("close"),
            "adjclose": adj if adj is not None else np.nan,
            "volume": quote.get("volume"),
        }
    ).astype({c: "float64" for c in ["open", "high", "low", "close", "adjclose", "volume"]})
    # Lignes vides (séance sans cotation renvoyée à null) et doublons de date.
    df = df.dropna(subset=["close"]).drop_duplicates("date", keep="last")
    df = df.sort_values("date").reset_index(drop=True)

    events = r.get("events") or {}
    div = _events(events, "dividends", tz, lambda v: v["amount"])
    spl = _events(events, "splits", tz, lambda v: v["numerator"] / v["denominator"])
    div = div.groupby(level=0).sum()
    spl = spl.groupby(level=0).prod()
    dates = pd.DatetimeIndex(df["date"])
    df["dividend"] = div.reindex(dates).fillna(0.0).to_numpy()
    df["split_ratio"] = spl.reindex(dates).fillna(1.0).to_numpy()
    out = df[PRICE_COLUMNS].copy()
    # Événement daté d'un jour sans séance : compté, pour contrôle.
    out.attrs["orphan_events"] = int(
        (~div.index.isin(dates)).sum() + (~spl.index.isin(dates)).sum()
    )
    return out


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute ret (rendement total), ret_adj (recoupement via adjclose), close_raw, volume_raw."""
    out = df.copy()
    prev = out["close"].shift(1)
    out["ret"] = (out["close"] + out["dividend"]) / prev - 1
    out["ret_adj"] = out["adjclose"] / out["adjclose"].shift(1) - 1
    # Produit des ratios des splits strictement postérieurs à chaque date.
    ratios = out["split_ratio"].to_numpy()
    after = np.ones(len(out))
    if len(out) > 1:
        after[:-1] = np.cumprod(ratios[::-1])[::-1][1:]
    out["close_raw"] = out["close"] * after
    out["volume_raw"] = out["volume"] / after
    return out


# ---------------------------------------------------------------------- identité

# Marge pour comparer le début/fin de la série aux bornes de l'intervalle (jours fériés,
# première cotation quelques jours après l'entrée dans l'indice…).
IDENTITY_TOLERANCE = pd.Timedelta(days=10)
# Série de moins d'un mois pour un intervalle plus long : Yahoo a effacé l'historique
# d'un titre radié et n'a gardé que les dernières séances.
PURGED_MAX_SPAN = pd.Timedelta(days=30)
# Volume médian en dollars sous lequel un « membre du S&P 500 » est invraisemblable.
# Mesuré le 2026-11-30 : les vrais membres sont presque tous au-dessus de 10 M$/jour ;
# les séries sous 5 M$ étaient toutes des titres de gré à gré qui ont repris un ticker
# libéré (CPWR, EP, GR, GENZ, KG, BBT) ou une série corrompue (PARA).
MIN_MEDIAN_DOLLAR_VOLUME = 5e6


def price_validity(
    intervals: pd.DataFrame,
    spans: dict[str, tuple[pd.Timestamp, pd.Timestamp] | None],
    window_start: pd.Timestamp,
    today: pd.Timestamp,
    tolerance: pd.Timedelta = IDENTITY_TOLERANCE,
) -> pd.DataFrame:
    """Statut de la série de prix d'un ticker pour chaque intervalle d'appartenance,
    d'après les seules dates de début et de fin de la série.

    spans : {ticker: (première date, dernière date)} de la série Yahoo, None si absente.

    price_status :
      - "ok"            : la série couvre l'intervalle (à `tolerance` près) ;
      - "no_data"       : Yahoo n'a rien (titre radié) ;
      - "purged"        : Yahoo ne garde que quelques séances (historique effacé à la radiation) ;
      - "other_company" : la série commence après la fin de l'intervalle → ticker réutilisé,
                          ces prix sont ceux d'une autre société ;
      - "late_start"    : la série commence pendant l'intervalle → probablement une autre
                          société (ticker repris, ex. FOX) : rejeté par prudence ;
      - "early_end"     : la série s'arrête avant la fin de l'intervalle (accepté, signalé).
    """
    rows = []
    for iv in intervals.itertuples(index=False):
        a = max(iv.start, window_start)
        b = today if pd.isna(iv.end) else iv.end - pd.Timedelta(days=1)
        span = spans.get(iv.ticker)
        if span is None:
            status = "no_data"
        else:
            first, last = span
            if last - first < PURGED_MAX_SPAN and b - a > PURGED_MAX_SPAN:
                status = "purged"
            elif first > b:
                status = "other_company"
            elif first > a + tolerance:
                status = "late_start"
            elif last < b - tolerance:
                status = "early_end"
            else:
                status = "ok"
        rows.append((iv.ticker, iv.start, iv.end, status))
    return pd.DataFrame(rows, columns=["ticker", "start", "end", "price_status"])


def flag_illiquid(
    validity: pd.DataFrame,
    daily: pd.DataFrame,
    window_start: pd.Timestamp,
    today: pd.Timestamp,
    min_median_dollar_volume: float = MIN_MEDIAN_DOLLAR_VOLUME,
) -> pd.DataFrame:
    """Second contrôle d'identité, par la liquidité : déclasse en "suspect_illiquid" les
    intervalles utilisables dont le volume médian en dollars (cours réel × volume réel,
    pendant l'intervalle) est invraisemblable pour un membre du S&P 500.

    Les dates seules ne suffisent pas : un titre de gré à gré qui a repris un ticker peut
    avoir un historique qui couvre toute la période (cas GENZ : 13-33 $ en 2009-2010,
    alors que Genzyme cotait 50-70 $).
    """
    out = validity.copy()
    out["median_dollar_volume"] = np.nan
    by_ticker = {t: g for t, g in daily.groupby("ticker")}
    for i, iv in out.iterrows():
        if iv["price_status"] not in USABLE_STATUS or iv["ticker"] not in by_ticker:
            continue
        g = by_ticker[iv["ticker"]]
        end = today if pd.isna(iv["end"]) else iv["end"]
        s = g[(g["date"] >= max(iv["start"], window_start)) & (g["date"] < end)]
        mdv = float((s["close_raw"] * s["volume_raw"]).median()) if len(s) else 0.0
        out.at[i, "median_dollar_volume"] = mdv
        if mdv < min_median_dollar_volume:
            out.at[i, "price_status"] = "suspect_illiquid"
    return out


USABLE_STATUS = frozenset({"ok", "early_end"})
PRICE_STATUSES = frozenset(
    {"ok", "early_end", "no_data", "purged", "other_company", "late_start", "suspect_illiquid"}
)


def apply_price_overrides(validity: pd.DataFrame, overrides: pd.DataFrame) -> pd.DataFrame:
    """Corrections manuelles du statut (configs/price_overrides.csv), quand les contrôles
    automatiques ne suffisent pas (cas DD : Yahoo a gardé l'historique de Dow Chemical)."""
    if overrides["source"].isna().any() or (overrides["source"].str.strip() == "").any():
        raise ValueError("Chaque correction de prix doit citer une source")
    bad = set(overrides["price_status"]) - PRICE_STATUSES
    if bad:
        raise ValueError(f"Statuts inconnus : {bad}")
    out = validity.copy()
    out["price_override"] = ""
    for r in overrides.itertuples():
        hit = (out["ticker"] == r.ticker) & (out["start"] == r.start)
        if not hit.any():
            raise ValueError(
                f"Correction de prix sans intervalle correspondant : {r.ticker} {r.start}"
            )
        out.loc[hit, "price_status"] = r.price_status
        out.loc[hit, "price_override"] = r.source
    return out


def load_price_overrides(path) -> pd.DataFrame:
    df = pd.read_csv(path, comment="#", dtype={"ticker": str, "price_status": str, "source": str})
    df["start"] = pd.to_datetime(df["start"], format="%Y-%m-%d")
    return df

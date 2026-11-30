"""Table de correspondance ticker → CIK dans le temps, pour les membres du S&P 500.

Problème : l'univers et les prix sont indexés par ticker, les fondamentaux SEC par CIK.
Le ticker est une mauvaise clé : il change (FB → META), il est réutilisé par une autre
société, et son format varie selon la source (BRK.B / BRK-B). Le CIK, lui, est fixe.

La SEC ne publie que la correspondance *actuelle* (company_tickers.json). On construit
donc, pour chaque intervalle d'appartenance à l'indice (ticker, start, end) :

1. une correction manuelle si elle existe (configs/ticker_overrides.csv, sourcée) ;
1 bis. une succession de CIK si le ticker en a (configs/cik_successions.csv) : même action,
   nouvelle entité juridique (Google → Alphabet). L'intervalle est découpé à chaque date
   de succession, et chaque morceau reçoit le CIK alors en vigueur ;
2. sinon, le CIK qui porte ce ticker aujourd'hui, **à condition** que cette entreprise
   ait déposé des rapports périodiques (10-K / 10-Q) **au début ET à la fin** de
   l'intervalle. Ce contrôle rejette les tickers réutilisés : si « XYZ » appartenait à
   une autre société en 2012, la société qui porte « XYZ » aujourd'hui n'a en général
   rien déposé à cette époque. Vérifier les deux bouts est indispensable : pour un
   intervalle qui court jusqu'à aujourd'hui, un seul dépôt récent ne prouve rien
   (cas réel : IR = Ingersoll-Rand plc jusqu'en 2020, puis l'ex-Gardner Denver) ;
3. sinon, l'intervalle reste « unresolved ». Il n'est **jamais supprimé** : il est
   compté dans le rapport de couverture (docs/biais.md).

Point de vigilance (biais de survie) : la correspondance actuelle sert uniquement à
*identifier* les entreprises, jamais à choisir l'univers.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable, Iterable
from pathlib import Path

import pandas as pd

from qcs.data.universe import normalize_ticker

# Rapports périodiques : la preuve qu'une société était cotée et active à une date.
PERIODIC_FORMS = frozenset({"10-K", "10-K405", "10-KSB", "10-KT", "10-Q", "10-QSB", "20-F", "40-F"})
# Une société cotée dépose un rapport périodique environ tous les 3 mois (10-Q jusqu'à
# ~45 jours après le trimestre, 10-K jusqu'à ~90 jours après l'exercice). Si elle existe
# à une date, on trouve donc un dépôt à moins de 120 jours de cette date.
FILING_MARGIN = pd.Timedelta(days=120)

OVERRIDE_COLUMNS = ["ticker", "start", "cik", "source"]
SUCCESSION_COLUMNS = ["ticker", "predecessor_cik", "successor_cik", "effective_date", "source"]
MAP_COLUMNS = ["ticker", "start", "end", "cik", "status", "source"]


# ---------------------------------------------------------------------- SEC → données simples


def current_ticker_map(company_tickers: dict) -> dict[str, int]:
    """{ticker normalisé: CIK} à partir de company_tickers.json.

    Lève une erreur si un même ticker pointe vers deux CIK : on ne choisit jamais en silence.
    """
    out: dict[str, int] = {}
    for row in company_tickers.values():
        t, cik = normalize_ticker(row["ticker"]), int(row["cik_str"])
        if out.get(t, cik) != cik:
            raise ValueError(f"Ticker {t} associé à deux CIK : {out[t]} et {cik}")
        out[t] = cik
    return out


def periodic_filing_dates(submission_blocks: Iterable[dict]) -> list[dt.date]:
    """Dates de dépôt des rapports périodiques (amendements « /A » inclus).

    `submission_blocks` : le bloc `filings.recent` de submissions et/ou des pages
    supplémentaires (même structure : colonnes parallèles `form`, `filingDate`).
    """
    dates = []
    for block in submission_blocks:
        for form, filed in zip(block["form"], block["filingDate"], strict=True):
            if form.removesuffix("/A") in PERIODIC_FORMS:
                dates.append(dt.date.fromisoformat(filed))
    return sorted(dates)


def active_at(filing_dates: list[dt.date], date: pd.Timestamp) -> bool:
    """Vrai si un rapport périodique a été déposé à moins de FILING_MARGIN de `date`."""
    return any(abs(pd.Timestamp(d) - date) <= FILING_MARGIN for d in filing_dates)


def active_over(
    filing_dates: list[dt.date],
    start: pd.Timestamp,
    end: pd.Timestamp,
    today: pd.Timestamp,
    window_start: pd.Timestamp,
) -> bool:
    """Vrai si la société était active au début ET à la fin de l'intervalle.

    Le début est ramené à `window_start` : on ne vérifie que la partie de l'intervalle
    utile à l'étude (et pour laquelle on a téléchargé l'historique des dépôts).
    `end` est exclu, donc le dernier jour de l'intervalle est end - 1 jour.
    """
    first_day = max(start, window_start)
    last_day = today if pd.isna(end) else end - pd.Timedelta(days=1)
    return active_at(filing_dates, first_day) and active_at(filing_dates, last_day)


# ---------------------------------------------------------------------- corrections manuelles


def load_overrides(path: Path) -> pd.DataFrame:
    """Corrections manuelles : un intervalle (ticker, start) → CIK, avec sa source.

    Chaque ligne doit citer une source vérifiable (URL EDGAR, communiqué…).
    """
    df = pd.read_csv(path, comment="#", dtype={"ticker": str, "cik": "Int64", "source": str})
    if list(df.columns) != OVERRIDE_COLUMNS:
        raise ValueError(f"Colonnes attendues {OVERRIDE_COLUMNS}, reçu {list(df.columns)}")
    if df["source"].isna().any() or (df["source"].str.strip() == "").any():
        raise ValueError("Chaque correction manuelle doit citer une source")
    df["ticker"] = df["ticker"].map(normalize_ticker)
    df["start"] = pd.to_datetime(df["start"], format="%Y-%m-%d")
    if df.duplicated(["ticker", "start"]).any():
        raise ValueError("Correction en double pour un même (ticker, start)")
    return df


def load_successions(path: Path) -> pd.DataFrame:
    """Successions de CIK (prédécesseur → successeur à une date), sourcées.

    Pour un même ticker, les successions doivent former une chaîne : le successeur de
    l'une est le prédécesseur de la suivante (Avago → Broadcom Ltd → Broadcom Inc).
    """
    df = pd.read_csv(
        path,
        comment="#",
        dtype={"ticker": str, "predecessor_cik": int, "successor_cik": int, "source": str},
    )
    if list(df.columns) != SUCCESSION_COLUMNS:
        raise ValueError(f"Colonnes attendues {SUCCESSION_COLUMNS}, reçu {list(df.columns)}")
    if df["source"].isna().any() or (df["source"].str.strip() == "").any():
        raise ValueError("Chaque succession doit citer une source")
    df["ticker"] = df["ticker"].map(normalize_ticker)
    df["effective_date"] = pd.to_datetime(df["effective_date"], format="%Y-%m-%d")
    df = df.sort_values(["ticker", "effective_date"]).reset_index(drop=True)
    for ticker, g in df.groupby("ticker"):
        if (
            g["successor_cik"].iloc[:-1].to_numpy() != g["predecessor_cik"].iloc[1:].to_numpy()
        ).any():
            raise ValueError(f"Successions non chaînées pour {ticker}")
    return df


def succession_segments(
    start: pd.Timestamp, end: pd.Timestamp, chain: pd.DataFrame
) -> list[tuple[pd.Timestamp, pd.Timestamp, int]]:
    """Découpe [start, end) aux dates de succession ; chaque morceau reçoit le CIK en vigueur.

    `chain` : les successions d'un ticker, triées par date.
    """
    dates = [d for d in chain["effective_date"] if d > start and (pd.isna(end) or d < end)]
    bounds = [start, *dates, end]
    segments = []
    for seg_start, seg_end in zip(bounds[:-1], bounds[1:], strict=True):
        later = chain[chain["effective_date"] > seg_start]
        cik = (
            int(later["predecessor_cik"].iloc[0])
            if len(later)
            else int(chain["successor_cik"].iloc[-1])
        )
        segments.append((seg_start, seg_end, cik))
    return segments


# ---------------------------------------------------------------------- construction


def build_ticker_cik_map(
    intervals: pd.DataFrame,
    current_map: dict[str, int],
    filing_dates_for: Callable[[int], list[dt.date]],
    overrides: pd.DataFrame,
    today: pd.Timestamp,
    window_start: pd.Timestamp,
    successions: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Associe un CIK à chaque intervalle (ticker, start, end).

    status :
      - "override"   : correction manuelle ;
      - "succession" : morceau d'un intervalle découpé par une succession de CIK, chaque
                       CIK étant validé par des dépôts au début et à la fin de son morceau ;
      - "sec_current": ticker actuel de la SEC, validé par des dépôts au début et à la fin ;
      - "rejected"   : ticker actuel trouvé mais société inactive au début ou à la fin
                       de l'intervalle (ticker réutilisé ou repris) → cik vide ;
      - "unresolved" : ticker inconnu de la SEC aujourd'hui → cik vide.
    """
    ov = {(r.ticker, r.start): (int(r.cik), r.source) for r in overrides.itertuples()}
    chains = {} if successions is None else dict(tuple(successions.groupby("ticker")))
    rows = []
    for iv in intervals.itertuples(index=False):
        key = (iv.ticker, iv.start)
        if key in ov:
            cik, src = ov[key]
            rows.append((iv.ticker, iv.start, iv.end, cik, "override", src))
            continue
        if iv.ticker in chains:
            chain = chains[iv.ticker]
            segments = succession_segments(iv.start, iv.end, chain)
            ok = all(
                active_over(filing_dates_for(c), a, b, today, window_start)
                for a, b, c in segments
                if pd.isna(b) or b > window_start  # morceau utile à l'étude
            )
            if ok:
                src = " / ".join(chain["source"])
                rows.extend((iv.ticker, a, b, c, "succession", src) for a, b, c in segments)
                continue
        cik = current_map.get(iv.ticker)
        if cik is None:
            rows.append((iv.ticker, iv.start, iv.end, pd.NA, "unresolved", ""))
        elif active_over(filing_dates_for(cik), iv.start, iv.end, today, window_start):
            rows.append((iv.ticker, iv.start, iv.end, cik, "sec_current", "company_tickers.json"))
        else:
            rows.append((iv.ticker, iv.start, iv.end, pd.NA, "rejected", f"cik actuel {cik}"))

    out = pd.DataFrame(rows, columns=MAP_COLUMNS).astype({"cik": "Int64"})
    _check_no_overlap(out)
    return out


def _check_no_overlap(mapping: pd.DataFrame) -> None:
    """Un ticker ne peut pas désigner deux entreprises sur des périodes qui se chevauchent."""
    for ticker, g in mapping.sort_values("start").groupby("ticker"):
        next_starts = g["start"].iloc[1:].to_numpy()
        prev_ends = g["end"].iloc[:-1]
        # Un intervalle encore ouvert (end vide) suivi d'un autre = chevauchement.
        if (prev_ends.isna().to_numpy() | (next_starts < prev_ends.to_numpy())).any():
            raise ValueError(f"Intervalles qui se chevauchent pour {ticker}")


def ticker_to_cik(mapping: pd.DataFrame, ticker: str, date: dt.date | str) -> int | None:
    """CIK désigné par `ticker` à `date`, ou None si non résolu / hors indice."""
    ts, t = pd.Timestamp(date), normalize_ticker(ticker)
    m = mapping[
        (mapping["ticker"] == t)
        & (mapping["start"] <= ts)
        & (mapping["end"].isna() | (ts < mapping["end"]))
    ]
    if len(m) > 1:
        raise ValueError(f"{t} ambigu au {ts.date()}")
    if m.empty or pd.isna(m["cik"].iloc[0]):
        return None
    return int(m["cik"].iloc[0])


def coverage_by_year(mapping: pd.DataFrame, snapshots: pd.DataFrame) -> pd.DataFrame:
    """Part des membres résolus en CIK, au dernier snapshot de chaque année."""
    rows = []
    for year, g in snapshots.groupby(snapshots["date"].dt.year):
        d = g["date"].max()
        members = g.loc[g["date"] == d, "ticker"]
        resolved = sum(ticker_to_cik(mapping, t, d) is not None for t in members)
        rows.append((year, d.date(), len(members), resolved))
    df = pd.DataFrame(rows, columns=["year", "as_of", "members", "resolved"])
    df["coverage"] = (df["resolved"] / df["members"]).round(3)
    return df

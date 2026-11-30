"""Univers d'investissement : composition historique du S&P 500, en point-in-time.

Source : dépôt GitHub fja05680/sp500 (licence MIT), figé à un commit (configs/base.yaml).
Le fichier contient une ligne par date de changement de composition :
    date, "AAPL,ABT,..."   ← tickers *en vigueur à cette date*

Conventions
-----------
- Les tickers sont normalisés au format SEC / Yahoo : séparateur de classe « - »
  (BRK.B → BRK-B).
- Un intervalle d'appartenance est semi-ouvert [start, end) : la société est membre
  à partir de `start` inclus et jusqu'à `end` exclu. `end` vide = encore membre à la
  dernière date du fichier.

Pourquoi on recalcule les intervalles nous-mêmes au lieu d'utiliser
`sp500_ticker_start_end.csv` du même dépôt : ce fichier est dérivé ; partir de la donnée
la plus brute et tester la transformation évite d'hériter d'une erreur invisible.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests

from qcs.config import UniverseConfig
from qcs.io import write_once

RAW_FILENAME = "sp500_historical_components.csv"


def normalize_ticker(ticker: str) -> str:
    """Format commun à toutes les sources : majuscules, classe d'action séparée par « - »."""
    t = ticker.strip().upper()
    if not t:
        raise ValueError("ticker vide")
    return t.replace(".", "-").replace("/", "-")


# ---------------------------------------------------------------------- téléchargement


def source_url(cfg: UniverseConfig) -> str:
    return f"https://raw.githubusercontent.com/{cfg.repo}/{cfg.commit}/{quote(cfg.file)}"


def raw_path(raw_dir: Path, cfg: UniverseConfig) -> Path:
    return Path(raw_dir) / "sp500" / cfg.commit / RAW_FILENAME


def download_sp500_history(
    raw_dir: Path, cfg: UniverseConfig, session: requests.Session | None = None
) -> Path:
    """Télécharge le fichier au commit figé (une seule fois) et renvoie son chemin local."""
    path = raw_path(raw_dir, cfg)
    if path.exists():
        return path
    url = source_url(cfg)
    resp = (session or requests.Session()).get(url, timeout=60)
    resp.raise_for_status()
    content = resp.content
    meta = {
        "url": url,
        "repo": cfg.repo,
        "commit": cfg.commit,
        "fetched_at_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "sha256": hashlib.sha256(content).hexdigest(),
        "bytes": len(content),
    }
    write_once(path, content)
    write_once(path.with_name(path.name + ".meta.json"), json.dumps(meta, indent=2).encode())
    return path


# ---------------------------------------------------------------------- lecture


def load_snapshots(path: Path) -> pd.DataFrame:
    """Format long : une ligne par (date, ticker). Trié, sans doublon."""
    wide = pd.read_csv(path, dtype={"tickers": str})
    if list(wide.columns) != ["date", "tickers"]:
        raise ValueError(f"Colonnes inattendues : {list(wide.columns)}")
    wide["date"] = pd.to_datetime(wide["date"], format="%Y-%m-%d")
    if wide["date"].duplicated().any():
        raise ValueError("Dates de snapshot dupliquées dans la source")

    long = (
        wide.assign(ticker=wide["tickers"].str.split(","))
        .explode("ticker")
        .dropna(subset=["ticker"])
        .assign(ticker=lambda d: d["ticker"].map(normalize_ticker))[["date", "ticker"]]
        .drop_duplicates()
        .sort_values(["date", "ticker"])
        .reset_index(drop=True)
    )
    return long


def membership_intervals(snapshots: pd.DataFrame) -> pd.DataFrame:
    """Intervalles [start, end) d'appartenance de chaque ticker à l'indice.

    Un ticker qui sort puis revient a plusieurs intervalles.
    `end` = première date de snapshot où le ticker est absent (NaT s'il est encore membre).
    """
    dates = pd.DatetimeIndex(sorted(snapshots["date"].unique()))

    rows = []
    for ticker, group in snapshots.groupby("ticker", sort=True):
        present = set(group["date"])
        start = None
        for d in dates:
            if d in present and start is None:
                start = d
            elif d not in present and start is not None:
                rows.append((ticker, start, d))
                start = None
        if start is not None:
            rows.append((ticker, start, pd.NaT))
    out = pd.DataFrame(rows, columns=["ticker", "start", "end"])
    return out


def members_on(snapshots: pd.DataFrame, date: dt.date | str | pd.Timestamp) -> list[str]:
    """Composition en vigueur à `date` : dernier snapshot daté au plus tard `date`.

    Pas de fuite : on n'utilise jamais un snapshot postérieur à `date`. Les changements
    d'indice sont annoncés environ une semaine avant leur prise d'effet : connaître la
    composition le jour même est donc réaliste.
    """
    ts = pd.Timestamp(date)
    eligible = snapshots.loc[snapshots["date"] <= ts, "date"]
    if eligible.empty:
        raise ValueError(f"Aucun snapshot avant le {ts.date()}")
    snap = eligible.max()
    return sorted(snapshots.loc[snapshots["date"] == snap, "ticker"])

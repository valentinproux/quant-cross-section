"""Étapes 3 + 5 de la phase 1 : univers S&P 500 historique et table ticker → CIK.

Usage :
    python -m qcs.data.build_identifiers

Sorties (data/interim, régénérables à partir de data/raw) :
    universe/sp500_snapshots.parquet      (date, ticker)
    universe/sp500_intervals.parquet      (ticker, start, end)
    identifiers/sp500_ticker_cik.parquet  (ticker, start, end, cik, status, source)
    identifiers/coverage_by_year.csv
    identifiers/unresolved.csv            intervalles à corriger à la main
"""

from __future__ import annotations

import datetime as dt
import logging

import pandas as pd

from qcs.config import PROJECT_ROOT, Config, load_config
from qcs.data.identifiers import (
    build_ticker_cik_map,
    coverage_by_year,
    current_ticker_map,
    load_overrides,
    load_successions,
    periodic_filing_dates,
)
from qcs.data.sec_client import SecClient
from qcs.data.universe import download_sp500_history, load_snapshots, membership_intervals

log = logging.getLogger(__name__)

OVERRIDES_PATH = PROJECT_ROOT / "configs" / "ticker_overrides.csv"
SUCCESSIONS_PATH = PROJECT_ROOT / "configs" / "cik_successions.csv"
# Historique nécessaire avant le début de la période (momentum 12-1, volatilité 1 an).
LOOKBACK = pd.DateOffset(years=1)


def study_window(cfg: Config) -> tuple[pd.Timestamp, pd.Timestamp]:
    return pd.Timestamp(cfg.period.start) - LOOKBACK, pd.Timestamp(cfg.period.end)


def intervals_in_window(
    intervals: pd.DataFrame, lo: pd.Timestamp, hi: pd.Timestamp
) -> pd.DataFrame:
    """Intervalles qui recoupent [lo, hi]."""
    keep = (intervals["start"] <= hi) & (intervals["end"].isna() | (intervals["end"] > lo))
    return intervals[keep].reset_index(drop=True)


def make_filing_dates_fetcher(client: SecClient, since: pd.Timestamp):
    """Dates de rapports périodiques d'un CIK, en ne lisant que les pages utiles."""

    def fetch(cik: int) -> list[dt.date]:
        sub = client.submissions(cik)
        blocks = [sub["filings"]["recent"]]
        for page in sub["filings"].get("files", []):
            if pd.Timestamp(page["filingTo"]) >= since - pd.DateOffset(years=1):
                blocks.append(client.submissions_page(page["name"]))
        return periodic_filing_dates(blocks)

    return fetch


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config()
    interim = cfg.paths.interim
    (interim / "universe").mkdir(parents=True, exist_ok=True)
    (interim / "identifiers").mkdir(parents=True, exist_ok=True)

    # Univers
    raw_csv = download_sp500_history(cfg.paths.raw, cfg.universe)
    snapshots = load_snapshots(raw_csv)
    intervals = membership_intervals(snapshots)
    snapshots.to_parquet(interim / "universe" / "sp500_snapshots.parquet", index=False)
    intervals.to_parquet(interim / "universe" / "sp500_intervals.parquet", index=False)

    lo, hi = study_window(cfg)
    window = intervals_in_window(intervals, lo, hi)
    log.info(
        "Univers : %d intervalles, %d recoupent %s → %s",
        len(intervals),
        len(window),
        lo.date(),
        hi.date(),
    )

    # Identifiants
    client = SecClient.from_env()
    mapping = build_ticker_cik_map(
        window,
        current_ticker_map(client.company_tickers()),
        make_filing_dates_fetcher(client, lo),
        load_overrides(OVERRIDES_PATH),
        today=pd.Timestamp(dt.datetime.now(dt.UTC).date()),
        window_start=lo,
        successions=load_successions(SUCCESSIONS_PATH),
    )
    mapping.to_parquet(interim / "identifiers" / "sp500_ticker_cik.parquet", index=False)

    win_snap = snapshots[(snapshots["date"] >= lo) & (snapshots["date"] <= hi)]
    cov = coverage_by_year(mapping, win_snap)
    cov.to_csv(interim / "identifiers" / "coverage_by_year.csv", index=False)

    todo = mapping[mapping["status"].isin(["unresolved", "rejected"])]
    todo.to_csv(interim / "identifiers" / "unresolved.csv", index=False)

    log.info("Statuts :\n%s", mapping["status"].value_counts().to_string())
    log.info("Couverture par année :\n%s", cov.to_string(index=False))


if __name__ == "__main__":
    main()

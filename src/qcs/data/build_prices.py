"""Étape 6 de la phase 1 : prix quotidiens Yahoo, contrôle d'identité, qualité, couverture.

Usage :
    python -m qcs.data.build_prices

Prérequis : `python -m qcs.data.build_identifiers` (univers et intervalles).

Sorties (data/interim/prices, régénérables à partir de data/raw/yahoo) :
    daily.parquet           une ligne par (ticker, date) : OHLC, volume, dividende, split,
                            ret (rendement total), ret_adj, close_raw, volume_raw
    validity.parquet        statut de la série de prix pour chaque intervalle d'appartenance
    quality.csv             indicateurs de qualité par ticker
    coverage_by_year.csv    part des membres de l'indice avec un prix utilisable
"""

from __future__ import annotations

import datetime as dt
import logging

import pandas as pd

from qcs.config import PROJECT_ROOT, load_config
from qcs.data.build_identifiers import intervals_in_window, study_window
from qcs.data.price_quality import quality_report, trading_calendar
from qcs.data.prices import (
    USABLE_STATUS,
    add_derived,
    apply_price_overrides,
    flag_illiquid,
    load_price_overrides,
    parse_chart,
    price_validity,
)
from qcs.data.yahoo_client import YahooClient

log = logging.getLogger(__name__)

# Référence pour le calendrier des séances (et, plus tard, proxy du marché).
REFERENCE_TICKER = "SPY"
PRICE_OVERRIDES_PATH = PROJECT_ROOT / "configs" / "price_overrides.csv"


def coverage_by_year(
    validity: pd.DataFrame,
    spans: dict[str, tuple[pd.Timestamp, pd.Timestamp] | None],
    snapshots: pd.DataFrame,
) -> pd.DataFrame:
    """Part des membres (dernier snapshot de chaque année) avec un prix utilisable ce jour-là."""
    usable = validity[validity["price_status"].isin(USABLE_STATUS)]
    rows = []
    for year, g in snapshots.groupby(snapshots["date"].dt.year):
        d = g["date"].max()
        members = set(g.loc[g["date"] == d, "ticker"])
        ok = 0
        for t in members:
            iv = usable[
                (usable["ticker"] == t)
                & (usable["start"] <= d)
                & (usable["end"].isna() | (d < usable["end"]))
            ]
            span = spans.get(t)
            if not iv.empty and span is not None and span[0] <= d <= span[1]:
                ok += 1
        rows.append((year, d.date(), len(members), ok))
    df = pd.DataFrame(rows, columns=["year", "as_of", "members", "with_prices"])
    df["coverage"] = (df["with_prices"] / df["members"]).round(3)
    return df


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config()
    out_dir = cfg.paths.interim / "prices"
    out_dir.mkdir(parents=True, exist_ok=True)

    intervals = pd.read_parquet(cfg.paths.interim / "universe" / "sp500_intervals.parquet")
    snapshots = pd.read_parquet(cfg.paths.interim / "universe" / "sp500_snapshots.parquet")
    lo, hi = study_window(cfg)
    window = intervals_in_window(intervals, lo, hi)
    tickers = sorted(set(window["ticker"]) | {REFERENCE_TICKER})
    log.info(
        "%d tickers à charger (≈ %d min au premier lancement)", len(tickers), len(tickers) // 60
    )

    client = YahooClient.from_config()
    frames, spans = {}, {}
    for i, t in enumerate(tickers, 1):
        df = add_derived(parse_chart(client.chart(t)))
        frames[t] = df
        spans[t] = None if df.empty else (df["date"].min(), df["date"].max())
        if i % 100 == 0:
            log.info("%d / %d", i, len(tickers))

    calendar = trading_calendar(frames[REFERENCE_TICKER])
    today = pd.Timestamp(dt.datetime.now(dt.UTC).date())

    quality = pd.DataFrame(
        [{"ticker": t, **quality_report(df, calendar)} for t, df in frames.items()]
    )
    quality.to_csv(out_dir / "quality.csv", index=False)

    daily = pd.concat(
        [df.assign(ticker=t) for t, df in frames.items() if not df.empty], ignore_index=True
    )
    daily = daily[["ticker", *[c for c in daily.columns if c != "ticker"]]]
    daily.to_parquet(out_dir / "daily.parquet", index=False)

    validity = price_validity(window, spans, window_start=lo, today=today)
    validity = flag_illiquid(validity, daily, window_start=lo, today=today)
    validity = apply_price_overrides(validity, load_price_overrides(PRICE_OVERRIDES_PATH))
    validity.to_parquet(out_dir / "validity.parquet", index=False)

    win_snap = snapshots[(snapshots["date"] >= lo) & (snapshots["date"] <= hi)]
    cov = coverage_by_year(validity, spans, win_snap)
    cov.to_csv(out_dir / "coverage_by_year.csv", index=False)

    log.info(
        "Lignes quotidiennes : %d, tickers avec données : %d", len(daily), daily.ticker.nunique()
    )
    log.info("Statuts des intervalles :\n%s", validity["price_status"].value_counts().to_string())
    log.info("Couverture par année :\n%s", cov.to_string(index=False))


if __name__ == "__main__":
    main()

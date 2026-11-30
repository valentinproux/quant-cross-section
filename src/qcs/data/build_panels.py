"""Étape 8 de la phase 1 : panels quotidien et mensuel.

Usage :
    python -m qcs.data.build_panels

Prérequis : build_identifiers, build_prices, build_factors, build_fundamentals.

Sorties (data/processed) :
    panel_daily.parquet      (séance, ticker) : membres de l'indice avec prix valides
    panel_monthly.parquet    (fin de mois, ticker) : features à t, cibles du mois t+1
    panel_coverage.csv       couverture des features et des cibles par année
    truncation_check.csv     test de non-fuite sur des dates tirées au hasard
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from qcs.config import load_config
from qcs.data.build_identifiers import study_window
from qcs.data.sec_client import SecClient
from qcs.features.panel import (
    FEATURES,
    PanelInputs,
    build_daily_panel,
    build_monthly_panel,
    formation_dates,
    truncation_check,
)

log = logging.getLogger(__name__)
N_TRUNCATION_DATES = 24


def load_inputs(cfg) -> PanelInputs:
    i = cfg.paths.interim
    daily = pd.read_parquet(
        i / "prices" / "daily.parquet",
        columns=[
            "ticker",
            "date",
            "open",
            "high",
            "low",
            "close",
            "close_raw",
            "volume_raw",
            "ret",
        ],
    )
    mapping = pd.read_parquet(i / "identifiers" / "sp500_ticker_cik.parquet")
    client = SecClient.from_env()
    sic = {}
    for cik in mapping["cik"].dropna().unique():
        code = client.submissions(int(cik)).get("sic")
        sic[int(cik)] = float(code) if code not in (None, "") else np.nan
    return PanelInputs(
        snapshots=pd.read_parquet(i / "universe" / "sp500_snapshots.parquet"),
        mapping=mapping,
        validity=pd.read_parquet(i / "prices" / "validity.parquet"),
        daily=daily,
        facts=pd.read_parquet(i / "fundamentals" / "facts_long.parquet"),
        calendar=pd.DatetimeIndex(daily.loc[daily["ticker"] == "SPY", "date"]).sort_values(),
        sic=pd.Series(sic, dtype="float64"),
    )


def coverage(panel: pd.DataFrame) -> pd.DataFrame:
    g = panel.groupby(panel["date"].dt.year)
    out = pd.DataFrame({"rows_per_month": g.size() / g["date"].nunique()})
    for c in FEATURES:
        out[c] = g[c].apply(lambda s: s.notna().mean())
    out["all_features"] = g.apply(
        lambda d: d[FEATURES].notna().all(axis=1).mean(), include_groups=False
    )
    out["target_ret"] = g["target_ret"].apply(lambda s: s.notna().mean())
    return out.round(3)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config()
    out_dir = cfg.paths.processed
    out_dir.mkdir(parents=True, exist_ok=True)
    inputs = load_inputs(cfg)

    ff_daily = pd.read_parquet(cfg.paths.interim / "factors" / "ff_daily.parquet")
    ff_monthly = pd.read_parquet(cfg.paths.interim / "factors" / "ff_monthly.parquet")

    lo, hi = study_window(cfg)
    # Dates de formation : de fin décembre de l'année précédant la période (cible = janvier)
    # à l'avant-dernier mois de la période (cible = dernier mois).
    first = pd.Timestamp(cfg.period.start) - pd.offsets.MonthBegin(1)
    last = pd.Timestamp(cfg.period.end) - pd.offsets.MonthEnd(1)
    dates = formation_dates(inputs.calendar, first, last)
    log.info(
        "%d dates de formation : %s → %s (≈ 20 min)", len(dates), dates[0].date(), dates[-1].date()
    )

    monthly = build_monthly_panel(inputs, dates, ff_monthly)
    monthly.to_parquet(out_dir / "panel_monthly.parquet", index=False)
    cov = coverage(monthly)
    cov.to_csv(out_dir / "panel_coverage.csv")

    rf_daily = ff_daily.set_index("date")["rf_precise"]
    daily = build_daily_panel(inputs, rf_daily)
    daily = daily[(daily["date"] >= lo) & (daily["date"] <= hi)]
    daily.to_parquet(out_dir / "panel_daily.parquet", index=False)

    rng = np.random.default_rng(cfg.seed)
    sample = pd.DatetimeIndex(sorted(rng.choice(dates, size=N_TRUNCATION_DATES, replace=False)))
    trunc = truncation_check(inputs, sample)
    trunc.to_csv(out_dir / "truncation_check.csv", index=False)

    log.info("Panel mensuel : %d lignes ; panel quotidien : %d lignes", len(monthly), len(daily))
    log.info("Couverture :\n%s", cov.to_string())
    log.info("Test de troncature :\n%s", trunc.to_string(index=False))
    if (trunc["n_diff"] != 0).any():
        raise RuntimeError("FUITE : des features changent quand on retire les données futures")


if __name__ == "__main__":
    main()

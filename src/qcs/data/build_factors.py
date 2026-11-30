"""Étape 7 de la phase 1 : facteurs Fama-French (5 facteurs + momentum), quotidiens et mensuels.

Usage :
    python -m qcs.data.build_factors

Prérequis (pour le recoupement avec SPY) : `python -m qcs.data.build_prices`.

Sorties (data/interim/factors) :
    ff_daily.parquet     date, mkt_rf, smb, hml, rmw, cma, rf, mom, rf_precise (décimales)
    ff_monthly.parquet   idem, date = dernier jour du mois
    checks.json          versions CRSP et contrôles de cohérence
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from qcs.config import load_config
from qcs.data.build_identifiers import study_window
from qcs.data.french import FrenchClient, precise_daily_rf

log = logging.getLogger(__name__)


def compounding_gap(daily: pd.DataFrame, monthly: pd.DataFrame, column: str) -> pd.Series:
    """Écart mensuel entre le rendement composé des jours et le chiffre mensuel publié.

    Valable pour un rendement « total » (marché = mkt_rf + rf, ou rf) : pour un facteur
    long-short, composer la différence n'est qu'une approximation.
    """
    d = daily.set_index("date")[column]
    composed = (1 + d).groupby(d.index.to_period("M")).prod() - 1
    m = monthly.set_index(monthly["date"].dt.to_period("M"))[column]
    return (composed - m).dropna()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config()
    out_dir = cfg.paths.interim / "factors"
    out_dir.mkdir(parents=True, exist_ok=True)

    client = FrenchClient(cfg.paths.raw / "french")
    daily, v_daily = client.factors("daily")
    monthly, v_monthly = client.factors("monthly")
    daily["rf_precise"] = precise_daily_rf(daily, monthly)
    daily.to_parquet(out_dir / "ff_daily.parquet", index=False)
    monthly.to_parquet(out_dir / "ff_monthly.parquet", index=False)

    lo, hi = study_window(cfg)
    checks: dict = {"vintages": {**v_daily, **v_monthly}}

    # 1. Couverture de la période d'étude.
    for name, df in (("daily", daily), ("monthly", monthly)):
        w = df[(df["date"] >= lo) & (df["date"] <= hi)]
        checks[f"{name}_coverage"] = {
            "first": str(df["date"].min().date()),
            "last": str(df["date"].max().date()),
            "covers_study_window": bool(df["date"].min() <= lo and df["date"].max() >= hi),
            "missing_values_in_window": int(w.drop(columns="date").isna().sum().sum()),
        }

    # 2. Composition quotidien → mensuel (rendement total du marché, et taux sans risque).
    daily_tot = daily.assign(mkt=daily["mkt_rf"] + daily["rf"])
    monthly_tot = monthly.assign(mkt=monthly["mkt_rf"] + monthly["rf"], rf_precise=monthly["rf"])
    for col in ("mkt", "rf", "rf_precise"):
        gap = compounding_gap(daily_tot, monthly_tot, col)
        gap = gap[(gap.index >= lo.to_period("M")) & (gap.index <= hi.to_period("M"))]
        checks[f"compounding_gap_{col}"] = {
            "max_abs": float(gap.abs().max()),
            "mean_abs": float(gap.abs().mean()),
        }

    # 3. Recoupement avec SPY (panel de prix de l'étape 6).
    prices = cfg.paths.interim / "prices" / "daily.parquet"
    if prices.exists():
        spy = pd.read_parquet(prices, filters=[("ticker", "==", "SPY")])
        f = daily_tot[(daily_tot["date"] >= lo) & (daily_tot["date"] <= hi)]
        j = f.merge(spy[["date", "ret"]], on="date", how="inner").dropna(subset=["ret"])
        diff = j["ret"] - j["mkt"]
        checks["spy_vs_french_market"] = {
            "n_days_common": int(len(j)),
            "factor_days_without_spy": int((~f["date"].isin(spy["date"])).sum()),
            "correlation": float(j["ret"].corr(j["mkt"])),
            "mean_diff_annualized": float(diff.mean() * 252),
            "tracking_error_annualized": float(diff.std() * np.sqrt(252)),
        }

    (out_dir / "checks.json").write_text(json.dumps(checks, indent=2))
    log.info("Contrôles :\n%s", json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()

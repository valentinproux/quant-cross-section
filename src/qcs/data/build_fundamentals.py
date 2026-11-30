"""Étape 4 de la phase 1 : fondamentaux SEC XBRL en point-in-time.

Usage :
    python -m qcs.data.build_fundamentals

Prérequis : build_identifiers (CIK) et build_prices (calendrier des séances, via SPY).

Sorties (data/interim/fundamentals) :
    facts_long.parquet        toutes les versions de chaque chiffre, avec leur date de disponibilité
    restatements.csv          ampleur des révisions par concept
    coverage_by_year.csv      part des membres (résolus en CIK) ayant chaque concept, par année
    missing_companyfacts.csv  CIK sans données XBRL
"""

from __future__ import annotations

import logging

import pandas as pd

from qcs.config import PROJECT_ROOT, load_config
from qcs.data.build_identifiers import study_window
from qcs.data.fundamentals import (
    ANNUAL_MAX_DAYS,
    as_of,
    available_dates,
    extract_facts,
    load_concepts,
    restatement_stats,
)
from qcs.data.identifiers import ticker_to_cik
from qcs.data.sec_client import SecClient, SecNotFoundError

log = logging.getLogger(__name__)

CONCEPTS_PATH = PROJECT_ROOT / "configs" / "xbrl_concepts.yaml"
# Âge maximal d'une donnée pour la compter comme « disponible » dans la couverture :
# un exercice clos il y a plus de 18 mois signale un trou (dépôt manquant, étiquette absente).
MAX_AGE = pd.Timedelta(days=548)


def coverage_by_year(
    facts: pd.DataFrame, mapping: pd.DataFrame, snapshots: pd.DataFrame, concepts: list[str]
) -> pd.DataFrame:
    """Au dernier snapshot de chaque année : parmi les membres résolus en CIK, part ayant
    une valeur récente (< 18 mois) de chaque concept, connue à cette date."""
    rows = []
    for year, g in snapshots.groupby(snapshots["date"].dt.year):
        d = g["date"].max()
        members = g.loc[g["date"] == d, "ticker"]
        ciks = {c for t in members if (c := ticker_to_cik(mapping, t, d)) is not None}
        known = as_of(facts[facts["cik"].isin(ciks)], d)
        known = known[known["end"] >= d - MAX_AGE]
        row = {"year": year, "as_of": d.date(), "members": len(members), "with_cik": len(ciks)}
        for c in concepts:
            n = known.loc[known["concept"] == c, "cik"].nunique()
            row[c] = round(n / len(ciks), 3) if ciks else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config()
    out_dir = cfg.paths.interim / "fundamentals"
    out_dir.mkdir(parents=True, exist_ok=True)

    concepts = load_concepts(CONCEPTS_PATH)
    mapping = pd.read_parquet(cfg.paths.interim / "identifiers" / "sp500_ticker_cik.parquet")
    snapshots = pd.read_parquet(cfg.paths.interim / "universe" / "sp500_snapshots.parquet")
    spy = pd.read_parquet(
        cfg.paths.interim / "prices" / "daily.parquet", filters=[("ticker", "==", "SPY")]
    )
    calendar = pd.DatetimeIndex(spy["date"]).sort_values()

    ciks = sorted(int(c) for c in mapping["cik"].dropna().unique())
    log.info("%d CIK à charger", len(ciks))
    client = SecClient.from_env()
    frames, missing = [], []
    for i, cik in enumerate(ciks, 1):
        try:
            frames.append(extract_facts(client.companyfacts(cik), cik, concepts))
        except SecNotFoundError:
            missing.append(cik)
        if i % 100 == 0:
            log.info("%d / %d", i, len(ciks))

    facts = pd.concat(frames, ignore_index=True)
    facts["available"] = available_dates(facts["filed"], calendar)
    facts.to_parquet(out_dir / "facts_long.parquet", index=False)
    pd.DataFrame({"cik": missing}).to_csv(out_dir / "missing_companyfacts.csv", index=False)

    rs = restatement_stats(facts)
    rs.to_csv(out_dir / "restatements.csv", index=False)

    lo, hi = study_window(cfg)
    win_snap = snapshots[(snapshots["date"] >= lo) & (snapshots["date"] <= hi)]
    cov = coverage_by_year(facts, mapping, win_snap, [c.name for c in concepts])
    cov.to_csv(out_dir / "coverage_by_year.csv", index=False)

    annual = facts["duration_days"].between(350, ANNUAL_MAX_DAYS).sum()
    log.info(
        "Lignes : %d (dont %d flux annuels), CIK sans XBRL : %d", len(facts), annual, len(missing)
    )
    log.info("Retraitements :\n%s", rs.to_string(index=False))
    log.info("Couverture :\n%s", cov.to_string(index=False))


if __name__ == "__main__":
    main()

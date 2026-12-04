"""Phase 5 : inventaire et téléchargement des 10-K utiles.

Un 10-K est utile s'il a été déposé entre 27 mois avant la première présence de
l'entreprise dans le panel d'évaluation et sa dernière présence. Les CIK prédécesseurs
(successions) sont rattachés à leur entité : leurs dépôts antérieurs à la succession.

Usage : python -m qcs.text.filings   (≈ 7 000 documents, ≈ 2 Go compressés)
"""

from __future__ import annotations

import logging
import shutil

import pandas as pd

from qcs.config import load_config
from qcs.data.fundamentals import available_dates
from qcs.data.http import HttpError
from qcs.data.sec_client import SecClient
from qcs.features.panel import entity_ciks

log = logging.getLogger(__name__)

LOOKBACK = pd.DateOffset(months=27)
MIN_FREE_BYTES = 1.5e9  # arrêt du téléchargement avant de saturer le disque
FIRST_FORMATION = pd.Timestamp("2010-12-01")


def list_10k(client: SecClient, cik: int, since: str = "2008-01-01") -> pd.DataFrame:
    """10-K d'un CIK (formulaire exact « 10-K ») : filed, accn, doc."""
    sub = client.submissions(cik)
    blocks = [sub["filings"]["recent"]]
    for page in sub["filings"].get("files", []):
        if page["filingTo"] >= since:
            blocks.append(client.submissions_page(page["name"]))
    rows = [
        (cik, d, a, doc)
        for b in blocks
        for f, d, a, doc in zip(
            b["form"], b["filingDate"], b["accessionNumber"], b["primaryDocument"], strict=True
        )
        if f == "10-K" and d >= since and doc
    ]
    df = pd.DataFrame(rows, columns=["cik", "filed", "accn", "doc"]).drop_duplicates("accn")
    df["filed"] = pd.to_datetime(df["filed"])
    return df


def entity_table(panel: pd.DataFrame, mapping: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par (entité, cik membre de sa chaîne) : until = dépôts utilisables avant.

    entity = CIK en vigueur ; first / last = présence dans le panel.
    """
    p = panel.dropna(subset=["cik"]).astype({"cik": "int64"})
    span = p.groupby("cik")["date"].agg(["min", "max"])
    last = p.sort_values("date").drop_duplicates("cik", keep="last").set_index("cik")["ticker"]
    rows = []
    for cik, (first, end) in span.iterrows():
        for member, until in entity_ciks(mapping, last[cik], end):
            rows.append((cik, member, until, first, end))
    return pd.DataFrame(rows, columns=["entity", "cik", "until", "first", "last"])


def inventory(cfg, client: SecClient) -> pd.DataFrame:
    """10-K utiles par entité, avec date de disponibilité (séance suivant le dépôt)."""
    panel = pd.read_parquet(
        cfg.paths.processed / "panel_monthly.parquet", columns=["date", "ticker", "cik"]
    )
    mapping = pd.read_parquet(cfg.paths.interim / "identifiers" / "sp500_ticker_cik.parquet")
    prices = pd.read_parquet(
        cfg.paths.interim / "prices" / "daily.parquet", filters=[("ticker", "==", "SPY")]
    )
    ent = entity_table(panel[panel["date"] >= FIRST_FORMATION], mapping)
    parts = []
    for r in ent.itertuples():
        f = list_10k(client, r.cik)
        ok = (f["filed"] >= r.first - LOOKBACK) & (f["filed"] <= r.last)
        if pd.notna(r.until):
            ok &= f["filed"] < r.until
        parts.append(f[ok].assign(entity=r.entity))
    inv = pd.concat(parts, ignore_index=True).sort_values(["entity", "filed", "accn"])
    inv = inv.reset_index(drop=True)
    inv["available"] = available_dates(inv["filed"], pd.DatetimeIndex(prices["date"]))
    return inv


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config()
    client = SecClient.from_env()
    out = cfg.paths.interim / "text"
    out.mkdir(parents=True, exist_ok=True)
    inv = inventory(cfg, client)
    docs = inv.drop_duplicates("accn")
    log.info("%d 10-K pour %d entités", len(docs), inv["entity"].nunique())
    errors = []
    for i, r in enumerate(docs.itertuples(), 1):
        if shutil.disk_usage(out).free < MIN_FREE_BYTES:
            raise RuntimeError(
                f"Disque presque plein, arrêt à {i} / {len(docs)} (reprise possible)"
            )
        try:
            client.document(r.cik, r.accn, r.doc)
        except HttpError as e:
            errors.append((r.accn, str(e)))
        if i % 250 == 0:
            log.info("%d / %d (échecs : %d)", i, len(docs), len(errors))
    inv.to_parquet(out / "inventory.parquet", index=False)
    pd.DataFrame(errors, columns=["accn", "error"]).to_csv(out / "errors.csv", index=False)
    log.info("Terminé, %d échecs", len(errors))


if __name__ == "__main__":
    main()

"""Phase 5 : paires de 10-K successifs et signaux de similarité.

Étapes (processus séparés) :
    python -m qcs.text.signals --stage parse    # nettoyage, comptages, sections
    python -m qcs.text.signals --stage lexical  # T1
    python -m qcs.text.signals --stage embed    # T2 (PyTorch)
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from qcs.config import load_config
from qcs.data.http import CacheMissError, SnapshotCache
from qcs.text.parse import SECTIONS, chunks, cosine_counts, parse

log = logging.getLogger(__name__)

GAP_DAYS = (250, 480)
MAX_AGE = pd.Timedelta(days=425)
MIN_DOC_WORDS = 5_000  # en dessous : document illisible ou simple renvoi (compté)
CHUNK_LIMIT = 60
TIME_BUDGET_HOURS = 3.0


def pair_filings(inv: pd.DataFrame) -> pd.DataFrame:
    """Rattache chaque 10-K au précédent de la même entité, déposé 250 à 480 jours avant
    (le plus récent dans cette fenêtre). prev_accn manquant sinon."""
    parts = []
    for _, g in inv.sort_values(["entity", "filed", "accn"]).groupby("entity"):
        filed, accn = g["filed"].to_numpy(), g["accn"].to_numpy()
        prev = []
        for f in filed:
            gap = (f - filed) / np.timedelta64(1, "D")
            ok = np.where((gap >= GAP_DAYS[0]) & (gap <= GAP_DAYS[1]))[0]
            prev.append(accn[ok[-1]] if len(ok) else None)
        parts.append(g.assign(prev_accn=prev))
    return pd.concat(parts, ignore_index=True)


def attach_signal(panel: pd.DataFrame, pairs: pd.DataFrame, col: str) -> pd.Series:
    """Signal à chaque (date, cik) : celui du 10-K disponible le plus récent, si son dépôt a
    moins de 425 jours. Un rapport récent sans précédent donne un signal manquant : on ne
    se replie pas sur un rapport plus ancien."""
    ns = "datetime64[ns]"
    s = pairs[["entity", "filed", "available", col]].copy()
    s["entity"], s["available"] = s["entity"].astype("int64"), s["available"].astype(ns)
    s = s.sort_values(["available", "filed"], kind="stable")
    p = panel[["date", "cik"]].copy()
    p["row"], p["date"] = np.arange(len(p)), p["date"].astype(ns)
    has = p["cik"].notna()
    q = p[has].astype({"cik": "int64"}).sort_values("date")
    q = pd.merge_asof(q, s, left_on="date", right_on="available", left_by="cik", right_by="entity")
    fresh = (q["date"] - q["filed"].astype(ns)) < MAX_AGE
    q[col] = q[col].where(fresh)
    out = q.set_index("row")[col].reindex(p["row"])
    return pd.Series(out.to_numpy(), index=panel.index, name=col)


# ---------------------------------------------------------------------- étapes


def doc_path(cfg, accn: str) -> Path:
    return cfg.paths.interim / "text" / "docs" / f"{accn}.json.gz"


def load_doc(cfg, accn: str) -> dict:
    return json.loads(gzip.decompress(doc_path(cfg, accn).read_bytes()))


def _no_download() -> tuple[bytes, dict]:
    raise CacheMissError("document absent du cache : aucun téléchargement à cette étape")


def _parse_batch(cfg, rows: list[tuple[int, str, str]]) -> list[dict]:
    """Analyse hors ligne (plusieurs processus) : jamais de requête à la SEC, dont la limite
    de débit n'est tenue que par un seul client à la fois. Document absent = illisible."""
    cache, out = SnapshotCache(cfg.paths.raw / "sec"), []
    for cik, accn, doc in rows:
        path = doc_path(cfg, accn)
        if path.exists():
            d = load_doc(cfg, accn)
        else:
            try:
                key = f"archives/{int(cik)}/{accn.replace('-', '')}/{doc}"
                d = parse(cache.get(key, _no_download))
                path.write_bytes(gzip.compress(json.dumps(d).encode(), mtime=0))
            except CacheMissError:
                d = {"n_words": 0, "sections": {}}
        n = {f"words_{i}": len(d["sections"].get(i, [])) for i in SECTIONS}
        out.append({"accn": accn, "n_words": d["n_words"], **n})
    return out


def stage_parse(cfg) -> None:
    (cfg.paths.interim / "text" / "docs").mkdir(parents=True, exist_ok=True)
    inv = pd.read_parquet(cfg.paths.interim / "text" / "inventory.parquet")
    uniq = inv.drop_duplicates("accn")[["cik", "accn", "doc"]]
    docs = list(uniq.itertuples(index=False, name=None))
    res = Parallel(n_jobs=4)(
        delayed(_parse_batch)(cfg, docs[k : k + 50]) for k in range(0, len(docs), 50)
    )
    stats = pd.DataFrame([x for b in res for x in b])
    stats.to_parquet(cfg.paths.interim / "text" / "parse_stats.parquet", index=False)
    share = {c: round(float((stats[c] > 0).mean()), 3) for c in ["words_1a", "words_7"]}
    n_ok = int((stats["n_words"] >= MIN_DOC_WORDS).sum())
    log.info("Documents lisibles : %d / %d ; sections trouvées : %s", n_ok, len(stats), share)


def _pairs(cfg) -> pd.DataFrame:
    inv = pd.read_parquet(cfg.paths.interim / "text" / "inventory.parquet")
    stats = pd.read_parquet(cfg.paths.interim / "text" / "parse_stats.parquet")
    readable = set(stats.loc[stats["n_words"] >= MIN_DOC_WORDS, "accn"])
    p = pair_filings(inv)
    p["usable"] = p["prev_accn"].notna() & p["accn"].isin(readable) & p["prev_accn"].isin(readable)
    return p


def _t1(cfg, accn, prev) -> float:
    return cosine_counts(load_doc(cfg, accn)["counts"], load_doc(cfg, prev)["counts"])


def stage_lexical(cfg) -> None:
    p = _pairs(cfg)
    u = p[p["usable"]]
    sims = Parallel(n_jobs=4)(
        delayed(_t1)(cfg, a, b) for a, b in zip(u["accn"], u["prev_accn"], strict=True)
    )
    p["t1"] = np.nan
    p.loc[u.index, "t1"] = sims
    p.to_parquet(cfg.paths.interim / "text" / "pairs_t1.parquet", index=False)
    log.info("T1 : %d paires\n%s", len(u), p["t1"].describe().round(4).to_string())


def stage_embed(cfg) -> None:
    from qcs.text.embed import Embedder

    p = _pairs(cfg)
    u = p[p["usable"]]
    accns = sorted(set(u["accn"]) | set(u["prev_accn"]))
    emb = Embedder(cfg.paths.raw / "models" / "all-MiniLM-L6-v2")
    # Chronométrage sur 30 documents : règle pré-inscrite (> 3 h → 60 morceaux par section).
    rng = np.random.default_rng(cfg.seed)
    t0 = time.time()
    for a in rng.choice(accns, 30, replace=False):
        for ws in load_doc(cfg, a)["sections"].values():
            emb.encode(chunks(ws))
    hours = (time.time() - t0) / 30 * len(accns) / 3600
    limit = CHUNK_LIMIT if hours > TIME_BUDGET_HOURS else None
    log.info("Projection : %.2f h sans limite → limite = %s (%s)", hours, limit, emb.device)
    vecs: dict[tuple[str, str], np.ndarray] = {}
    for k, a in enumerate(accns, 1):
        for sec, ws in load_doc(cfg, a)["sections"].items():
            vecs[(a, sec)] = emb.section_vector(chunks(ws, limit=limit))
        if k % 500 == 0:
            log.info("%d / %d documents", k, len(accns))

    def sim(a, b):
        v = [vecs[(a, s)] @ vecs[(b, s)] for s in SECTIONS if (a, s) in vecs and (b, s) in vecs]
        return float(np.mean(v)) if v else np.nan

    p["t2"] = np.nan
    p.loc[u.index, "t2"] = [sim(a, b) for a, b in zip(u["accn"], u["prev_accn"], strict=True)]
    p.to_parquet(cfg.paths.interim / "text" / "pairs_t2.parquet", index=False)
    info = {"device": emb.device, "projected_hours": hours, "chunk_limit": limit}
    (cfg.paths.interim / "text" / "embed_info.json").write_text(json.dumps(info, indent=2))
    log.info("T2 : %d paires\n%s", p["t2"].notna().sum(), p["t2"].describe().round(4).to_string())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["parse", "lexical", "embed"])
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config()
    {"parse": stage_parse, "lexical": stage_lexical, "embed": stage_embed}[args.stage](cfg)


if __name__ == "__main__":
    main()

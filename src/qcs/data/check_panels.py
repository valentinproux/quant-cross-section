"""Étape 9 de la phase 1 : contrôles de cohérence des panels finaux.

Usage :
    python -m qcs.data.check_panels

Quatre familles de contrôles (CADRAGE.md §6.9) :
1. aucune donnée comptable postérieure à la date de formation (ligne par ligne) ;
2. cohérence des rendements quotidiens et mensuels, et recoupement avec le marché ;
3. couverture minimale par période ;
4. pas de saut de prix aberrant inexpliqué.

Sortie : data/processed/panel_checks.json. Le script échoue si un contrôle bloquant casse.
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from qcs.config import load_config

log = logging.getLogger(__name__)

# Couverture minimale (à partir de period.evaluation_start).
MIN_ROWS_PER_MONTH = 300
MIN_COVERAGE = {"size": 0.85, "momentum_12_1": 0.95, "volatility_3m": 0.95, "all_features": 0.60}
# Recoupement avec le marché de French (rendement pondéré par la capitalisation).
MIN_MARKET_CORRELATION = 0.97
# Sauts de prix.
JUMP_THRESHOLD = 0.40
SPIKE_REVERSAL_TOL = 0.10  # (1+r_t)(1+r_t+1) ≈ 1 à 10 % près → aller-retour
SPIKE_MIN_NEXT = 0.25
VOLUME_EXPLAINS = 1.25  # volume ≥ 1,25 × médiane des 63 séances précédentes
SPLIT_FRACTIONS = np.array(
    [1 / k - 1 for k in (2, 3, 4, 5, 10)] + [k - 1 for k in (2, 3, 4, 5, 10)]
)
SPLIT_TOL = 0.01


# ---------------------------------------------------------------------- 1. non-fuite


def check_no_future_accounting(monthly: pd.DataFrame) -> dict:
    """Chaque ligne : date de disponibilité la plus tardive des chiffres comptables ≤ date."""
    late = monthly["acct_last_available"] > monthly["date"]
    return {"rows": int(len(monthly)), "violations": int(late.sum()), "ok": bool(not late.any())}


# ---------------------------------------------------------------------- 2. rendements


def check_daily_vs_monthly(
    monthly: pd.DataFrame, daily: pd.DataFrame, calendar: pd.DatetimeIndex
) -> dict:
    """reversal_1m (rendement du mois t) = produit des rendements quotidiens du panel sur
    le mois, quand le panel quotidien contient toutes les séances du mois."""
    cal = pd.Series(1, index=calendar)
    sessions = cal.groupby(cal.index.to_period("M")).size()
    d = daily.dropna(subset=["ret"]).assign(month=daily["date"].dt.to_period("M"))
    g = d.groupby(["ticker", "month"])["ret"]
    comp = pd.DataFrame(
        {"r": np.expm1(g.apply(lambda r: np.log1p(r).sum())), "n": g.size()}
    ).reset_index()
    comp = comp[comp["n"].to_numpy() == comp["month"].map(sessions).to_numpy()]
    m = monthly.assign(month=monthly["date"].dt.to_period("M"))
    j = m.merge(comp, on=["ticker", "month"]).dropna(subset=["reversal_1m"])
    diff = (j["reversal_1m"] - j["r"]).abs()
    return {
        "rows_compared": int(len(j)),
        "max_abs_diff": float(diff.max()),
        "ok": bool(len(j) > 0 and diff.max() < 1e-9),
    }


def check_market_tracking(
    monthly: pd.DataFrame, ff_monthly: pd.DataFrame, start: pd.Timestamp
) -> dict:
    """Rendement de nos actions pondéré par la capitalisation (mois t+1) contre le marché
    de French (CRSP, toutes les actions US). Teste ensemble l'univers, les prix et la taille."""
    m = monthly[(monthly["date"] >= start)].dropna(subset=["size", "target_ret"])
    w = np.exp(m["size"])
    vw = (m["target_ret"] * w).groupby(m["date"]).sum() / w.groupby(m["date"]).sum()
    ew = m.groupby("date")["target_ret"].mean()
    ff = ff_monthly.assign(mkt=ff_monthly["mkt_rf"] + ff_monthly["rf"])
    mkt = (vw.index.to_period("M") + 1).map(ff.set_index(ff["date"].dt.to_period("M"))["mkt"])
    mkt = pd.Series(np.asarray(mkt, dtype=float), index=vw.index)
    out = {}
    for name, s in (("value_weighted", vw), ("equal_weighted", ew)):
        j = pd.DataFrame({"p": s, "mkt": mkt}).dropna()
        diff = j["p"] - j["mkt"]
        out[name] = {
            "months": int(len(j)),
            "correlation": round(float(j["p"].corr(j["mkt"])), 4),
            "mean_diff_annualized": round(float(diff.mean() * 12), 4),
            "tracking_error_annualized": round(float(diff.std() * np.sqrt(12)), 4),
            "worst_month": str(diff.abs().idxmax().date()),
        }
    out["ok"] = bool(out["value_weighted"]["correlation"] >= MIN_MARKET_CORRELATION)
    return out


# ---------------------------------------------------------------------- 3. couverture


def check_coverage(monthly: pd.DataFrame, features: list[str], start: pd.Timestamp) -> dict:
    m = monthly[monthly["date"] >= start]
    per_month = m.groupby("date").agg(
        rows=("ticker", "size"),
        **{c: (c, lambda s: s.notna().mean()) for c in features},
    )
    per_month["all_features"] = m.groupby("date").apply(
        lambda d: d[features].notna().all(axis=1).mean(), include_groups=False
    )
    failures = []
    for date, r in per_month.iterrows():
        if r["rows"] < MIN_ROWS_PER_MONTH:
            failures.append(f"{date.date()} : {int(r['rows'])} lignes")
        for c, thr in MIN_COVERAGE.items():
            if r[c] < thr:
                failures.append(f"{date.date()} : {c} = {r[c]:.2f} < {thr}")
    return {
        "months": int(len(per_month)),
        "min_rows": int(per_month["rows"].min()),
        "min_coverage": {c: round(float(per_month[c].min()), 3) for c in MIN_COVERAGE},
        "failures": failures,
        "ok": not failures,
    }


# ---------------------------------------------------------------------- 4. sauts


def classify_jumps(daily: pd.DataFrame, volume_history: pd.DataFrame) -> pd.DataFrame:
    """Sauts |r| > 40 % du panel quotidien, avec leur diagnostic.

    volume_history : (ticker, date, volume_raw) sur un historique plus long que le panel,
    pour calculer le volume normal même en début de panel.

    - spike         : aller-retour (le lendemain annule le saut) → erreur de données ;
    - split_like    : rendement ≈ fraction de split (−50 %, −75 %, +100 %…) sans volume
                      anormal → split probablement non ajusté ;
    - low_volume    : saut sans volume anormal → suspect ;
    - explained     : volume ≥ 1,25 × la normale → vrai événement de marché.
    """
    d = daily.sort_values(["ticker", "date"])[["ticker", "date", "ret"]].copy()
    d["ret_next"] = d.groupby("ticker")["ret"].shift(-1)
    big = d[d["ret"].abs() > JUMP_THRESHOLD].copy()
    vh = volume_history.sort_values(["ticker", "date"]).copy()
    vh["vol_normal"] = vh.groupby("ticker")["volume_raw"].transform(
        lambda v: v.shift(1).rolling(63, min_periods=20).median()
    )
    vh["vol_ratio"] = vh["volume_raw"] / vh["vol_normal"]
    big = big.merge(vh[["ticker", "date", "vol_ratio"]], on=["ticker", "date"], how="left")
    spike = (((1 + big["ret"]) * (1 + big["ret_next"]) - 1).abs() < SPIKE_REVERSAL_TOL) & (
        big["ret_next"].abs() > SPIKE_MIN_NEXT
    )
    split_like = big["ret"].apply(lambda r: np.abs(SPLIT_FRACTIONS - r).min() < SPLIT_TOL)
    explained = big["vol_ratio"] >= VOLUME_EXPLAINS
    big["diagnosis"] = np.select(
        [spike, split_like & ~explained, ~explained, explained],
        ["spike", "split_like", "low_volume", "explained"],
        default="unknown",
    )
    return big


def check_jumps(jumps: pd.DataFrame) -> dict:
    counts = jumps["diagnosis"].value_counts().to_dict()
    bad = jumps[~jumps["diagnosis"].eq("explained")]
    return {
        "jumps": int(len(jumps)),
        "by_diagnosis": {k: int(v) for k, v in counts.items()},
        "suspects": [
            f"{r.ticker} {r.date.date()} {r.ret:+.1%} ({r.diagnosis})" for r in bad.itertuples()
        ],
        "ok": bool(bad.empty),
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config()
    p = cfg.paths.processed
    monthly = pd.read_parquet(p / "panel_monthly.parquet")
    daily = pd.read_parquet(
        p / "panel_daily.parquet", columns=["date", "ticker", "ret", "volume_raw"]
    )
    prices = pd.read_parquet(
        cfg.paths.interim / "prices" / "daily.parquet", columns=["ticker", "date", "volume_raw"]
    )
    ff_monthly = pd.read_parquet(cfg.paths.interim / "factors" / "ff_monthly.parquet")
    calendar = pd.DatetimeIndex(prices.loc[prices["ticker"] == "SPY", "date"]).sort_values()
    start = pd.Timestamp(cfg.period.evaluation_start)

    from qcs.features.panel import FEATURES

    jumps = classify_jumps(daily, prices[prices["ticker"].isin(daily["ticker"].unique())])
    report = {
        "1_no_future_accounting": check_no_future_accounting(monthly),
        "2a_daily_vs_monthly": check_daily_vs_monthly(monthly, daily, calendar),
        "2b_market_tracking": check_market_tracking(monthly, ff_monthly, start),
        "3_coverage": check_coverage(monthly, FEATURES, start),
        "4_price_jumps": check_jumps(jumps),
    }
    (p / "panel_checks.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    jumps.to_csv(p / "price_jumps.csv", index=False)
    log.info("Contrôles :\n%s", json.dumps(report, indent=2, ensure_ascii=False))
    failed = [k for k, v in report.items() if not v["ok"]]
    if failed:
        raise RuntimeError(f"Contrôles en échec : {failed}")
    log.info("Tous les contrôles passent.")


if __name__ == "__main__":
    main()

"""Phase 3A : analyse des séries de volatilité et benchmarks économétriques.

Usage :
    python -m qcs.volatility.run_benchmarks [--dry-run]

Protocole pré-inscrit dans docs/journal.md (phase 3A, commit aa41a22).

Sorties : data/processed/vol_forecasts_3a.parquet (prévisions, non versionnées) et
results/phase3a/ :
    analysis.csv          statistiques par action (ADF, KPSS, ACF, mémoire longue, levier)
    analysis_summary.csv  médianes, et la même analyse pour SPY
    losses.csv            QLIKE et MSE moyennes par modèle et horizon (échantillon commun)
    diebold_mariano.csv   tests contre HAR-log par action
    by_regime.csv, by_size.csv, robustness_gk.csv
"""

from __future__ import annotations

import argparse
import logging
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from qcs.backtest.run_single_factors import RESULTS
from qcs.config import load_config
from qcs.data.prices import USABLE_STATUS
from qcs.volatility.analysis import analyze, series_stats
from qcs.volatility.evaluate import diebold_mariano, mse, mse_concentration, qlike
from qcs.volatility.measures import HORIZONS, add_measures, log_var
from qcs.volatility.models import garch_forecasts, har_fit, har_predict

log = logging.getLogger(__name__)

FIRST_TEST_YEAR = 2013
HISTORY_BEFORE_START = pd.DateOffset(years=3)
STRESS_VOL = 0.25
MODELS = ["naive", "har_stock", "har_pooled", "garch", "gjr"]
# Amendement post-hoc (2026-11-30), étiqueté comme tel dans tous les résultats.
AMENDED = ["har_stock_duan", "har_pooled_duan"]
FAILURE_QLIKE = 3.0  # QLIKE moyenne d'un couple (action, année) au-delà : échec d'estimation


def load_daily(cfg) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    """Historique de prix des actions à intervalle de prix utilisable, plus SPY."""
    cols = ["ticker", "date", "ret", "open", "high", "low", "close"]
    prices = pd.read_parquet(cfg.paths.interim / "prices" / "daily.parquet", columns=cols)
    calendar = pd.DatetimeIndex(prices.loc[prices["ticker"] == "SPY", "date"]).sort_values()
    v = pd.read_parquet(cfg.paths.interim / "prices" / "validity.parquet")
    v = v[v["price_status"].isin(USABLE_STATUS)]
    j = prices.merge(v[["ticker", "start", "end"]], on="ticker")
    keep = (j["date"] >= j["start"] - HISTORY_BEFORE_START) & (
        j["end"].isna() | (j["date"] < j["end"])
    )
    stocks = j[keep].drop(columns=["start", "end"]).drop_duplicates(["ticker", "date"])
    spy = prices[prices["ticker"] == "SPY"]
    return pd.concat([stocks, spy], ignore_index=True), calendar


def cutoff_dates(
    calendar: pd.DatetimeIndex, year: int, h: int
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """(dernière date d'entraînement HAR, dernière séance de Y−1). L'entraînement HAR
    s'arrête h séances avant la fin de Y−1 : toutes ses cibles sont alors connues."""
    last_prev = calendar[calendar.year == year - 1].max()
    pos = calendar.get_loc(last_prev)
    return calendar[pos - h], last_prev


def har_models(m: pd.DataFrame, evalset: pd.DataFrame, calendar, years) -> pd.DataFrame:
    out = []
    for h in HORIZONS:
        target = f"rv_{h}"
        for year in years:
            cut, _ = cutoff_dates(calendar, year, h)
            train = m[m["date"] <= cut]
            test = evalset[evalset["date"].dt.year == year].dropna(subset=["r2", "rv_w", "rv_m"])
            pooled = har_fit(train[train["ticker"] != "SPY"], target)
            if pooled is not None:
                for corr, name in (("normal", "har_pooled"), ("duan", "har_pooled_duan")):
                    f = har_predict(test, *pooled, correction=corr)
                    out.append(test[["date", "ticker"]].assign(h=h, model=name, f=f))
            tr_by = dict(tuple(train.groupby("ticker")))
            for ticker, g in test.groupby("ticker"):
                if ticker not in tr_by:
                    continue
                fit = har_fit(tr_by[ticker], target)
                if fit is not None:
                    for corr, name in (("normal", "har_stock"), ("duan", "har_stock_duan")):
                        f = har_predict(g, *fit, correction=corr)
                        out.append(g[["date", "ticker"]].assign(h=h, model=name, f=f))
        log.info("HAR h=%d terminé", h)
    return pd.concat(out, ignore_index=True)


def _garch_job(ticker, returns, cut, end, gjr):
    f = garch_forecasts(returns, cut, end, HORIZONS, gjr)
    if f.empty:
        return None
    f = f.stack().rename("f").reset_index()
    f.columns = ["date", "h", "f"]
    return f.assign(ticker=ticker, model="gjr" if gjr else "garch")


def garch_models(m: pd.DataFrame, evalset: pd.DataFrame, calendar, years) -> pd.DataFrame:
    series = {t: g.set_index("date")["ret"] for t, g in m.groupby("ticker")}
    jobs = []
    for year in years:
        _, last_prev = cutoff_dates(calendar, year, 1)
        end = calendar[calendar.year == year].max()
        for ticker in evalset.loc[evalset["date"].dt.year == year, "ticker"].unique():
            for gjr in (False, True):
                jobs.append(delayed(_garch_job)(ticker, series[ticker], last_prev, end, gjr))
    log.info("GARCH : %d estimations en parallèle", len(jobs))
    res = Parallel(n_jobs=-1, batch_size=8)(jobs)
    f = pd.concat([r for r in res if r is not None], ignore_index=True)
    # On ne garde que les couples (date, action) de l'univers d'évaluation.
    return f.merge(evalset[["date", "ticker"]], on=["date", "ticker"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config()
    out_dir = RESULTS / "phase3a"
    out_dir.mkdir(parents=True, exist_ok=True)

    daily, calendar = load_daily(cfg)
    m = add_measures(daily)
    panel = pd.read_parquet(cfg.paths.processed / "panel_daily.parquet", columns=["date", "ticker"])
    years = list(range(FIRST_TEST_YEAR, 2026))
    if args.dry_run:
        tickers = ["AAPL", "XOM", "JPM", "SPY"]
        m = m[m["ticker"].isin(tickers)]
        panel = panel[panel["ticker"].isin(tickers)]
        years = [2013, 2020]
    evalset = panel[panel["date"].dt.year.isin(years)].merge(m, on=["date", "ticker"])
    log.info("Univers d'évaluation : %d couples (séance, action)", len(evalset))

    # 1. Analyse préalable (2010-2025).
    t0 = time.time()
    stats = analyze(m[m["ticker"] != "SPY"], pd.Timestamp("2010-01-01"), pd.Timestamp("2025-12-31"))
    spy = m[(m["ticker"] == "SPY") & (m["date"] >= "2010-01-01") & (m["date"] <= "2025-12-31")]
    spy_stats = series_stats(log_var(spy["r2"]), spy["ret"].to_numpy(), log_var(spy["rv_5"]))
    stats.to_csv(out_dir / "analysis.csv", index=False)
    summary = stats.drop(columns="ticker").median().rename("median_stocks").to_frame()
    summary["spy"] = pd.Series(spy_stats)
    summary.loc["share_adf_reject_5pct", "median_stocks"] = (stats["adf_p"] < 0.05).mean()
    summary.loc["share_kpss_reject_5pct", "median_stocks"] = (stats["kpss_p"] < 0.05).mean()
    summary.to_csv(out_dir / "analysis_summary.csv")
    log.info("Analyse : %d actions en %.0f s\n%s", len(stats), time.time() - t0, summary.round(3))

    # 2. Prévisions.
    t0 = time.time()
    har = har_models(m, evalset, calendar, years)
    log.info("HAR : %.0f s", time.time() - t0)
    t0 = time.time()
    garch = garch_models(m, evalset, calendar, years)
    log.info("GARCH : %.0f s", time.time() - t0)
    naive = pd.concat(
        [
            evalset[["date", "ticker"]].assign(h=h, model="naive", f=evalset["rv_m"])
            for h in HORIZONS
        ]
    )
    fc = pd.concat([naive, har, garch], ignore_index=True).dropna(subset=["f"])
    # Volumineux (≈ 250 Mo) et régénérable : rangé avec les données, pas avec les résultats.
    fc.to_parquet(cfg.paths.processed / "vol_forecasts_3a.parquet", index=False)

    # 3. Évaluation sur l'échantillon commun (tous les modèles disponibles).
    wide = fc.pivot_table(index=["date", "ticker", "h"], columns="model", values="f").dropna()
    wide = wide.reset_index().merge(evalset, on=["date", "ticker"])
    spy_vol = m[m["ticker"] == "SPY"].set_index("date")["rv_m"].pipe(lambda s: np.sqrt(s * 252))
    wide["regime"] = np.where(wide["date"].map(spy_vol) > STRESS_VOL, "stress", "calme")
    monthly = pd.read_parquet(
        cfg.paths.processed / "panel_monthly.parquet", columns=["date", "ticker", "size"]
    )
    monthly = monthly.dropna().sort_values("date").rename(columns={"date": "m_date"})
    wide = pd.merge_asof(
        wide.sort_values("date"), monthly, left_on="date", right_on="m_date",
        by="ticker", direction="backward",
    )  # fmt: skip
    wide["size_tercile"] = wide.groupby("date")["size"].transform(
        lambda s: pd.qcut(s.rank(method="first"), 3, labels=["petites", "moyennes", "grandes"])
    )

    loss_rows, dm_rows, reg_rows, size_rows, gk_rows, robust_rows = [], [], [], [], [], []
    for h in HORIZONS:
        w = wide[wide["h"] == h]
        rv = w[f"rv_{h}"]
        all_models = MODELS + AMENDED
        q = {mod: pd.Series(qlike(rv, w[mod]), index=w.index) for mod in all_models}
        se = {mod: pd.Series(mse(rv, w[mod]), index=w.index) for mod in all_models}
        for mod in all_models:
            ty = pd.MultiIndex.from_arrays([w["ticker"], w["date"].dt.year])
            per_ty = q[mod].groupby(ty).mean()
            failed = per_ty[per_ty > FAILURE_QLIKE].index
            robust_rows.append(
                {
                    "h": h,
                    "model": mod,
                    "post_hoc": True,
                    "qlike_median_ticker_year": per_ty.median(),
                    "n_failures": len(failed),
                    "n_ticker_years": len(per_ty),
                    "qlike_mean_excl_failures": q[mod][~ty.isin(failed)].mean(),
                }
            )
            loss_rows.append(
                {
                    "h": h,
                    "model": mod,
                    "n": len(w),
                    "qlike": q[mod].mean(),
                    "mse": se[mod].mean(),
                    "mse_top1pct_share": mse_concentration(se[mod].to_numpy()),
                    "post_hoc": mod in AMENDED,
                }
            )
            gk_rows.append(
                {"h": h, "model": mod, "qlike_gk": np.nanmean(qlike(w[f"gk_{h}"], w[mod]))}
            )
            if mod != "har_stock":
                for loss_name, L in (("qlike", q), ("mse", se)):
                    res = diebold_mariano(L[mod], L["har_stock"], w["date"], lags=h + 5)
                    dm_rows.append({"h": h, "model": mod, "loss": loss_name, **res})
            for reg, g in w.groupby("regime"):
                reg_rows.append(
                    {
                        "h": h,
                        "model": mod,
                        "regime": reg,
                        "n": len(g),
                        "qlike": q[mod][g.index].mean(),
                    }
                )
            for sz, g in w.groupby("size_tercile", observed=True):
                size_rows.append(
                    {"h": h, "model": mod, "size": sz, "n": len(g), "qlike": q[mod][g.index].mean()}
                )
    losses = pd.DataFrame(loss_rows)
    losses.to_csv(out_dir / "losses.csv", index=False)
    pd.DataFrame(dm_rows).to_csv(out_dir / "diebold_mariano.csv", index=False)
    pd.DataFrame(reg_rows).to_csv(out_dir / "by_regime.csv", index=False)
    pd.DataFrame(size_rows).to_csv(out_dir / "by_size.csv", index=False)
    pd.DataFrame(gk_rows).to_csv(out_dir / "robustness_gk.csv", index=False)
    pd.DataFrame(robust_rows).to_csv(out_dir / "robust_post_hoc.csv", index=False)
    log.info("Pertes :\n%s", losses.round(4).to_string(index=False))
    log.info("Diebold-Mariano :\n%s", pd.DataFrame(dm_rows).round(4).to_string(index=False))


if __name__ == "__main__":
    main()

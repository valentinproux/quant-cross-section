"""Phase 3B : LightGBM, LSTM, transformer et combinaison contre HAR groupé (Duan).

Usage :
    python -m qcs.volatility.run_learners                 # toutes les étapes
    python -m qcs.volatility.run_learners --stage dryrun  # chronométrage (règle de calendrier)

Protocole pré-inscrit dans docs/journal.md (phase 3B, commit ef0dea0).

Contrainte d'implémentation : LightGBM et PyTorch ne peuvent pas cohabiter dans un même
processus (runtimes OpenMP concurrents, blocage constaté). Chaque étape tourne donc dans
son propre processus : features → gbm (LightGBM + HAR) → nets (LSTM, transformer) → eval.

Sorties : data/processed/vol_features.parquet, data/processed/vol_forecasts_3b.parquet,
results/phase3b/ (pertes, Diebold-Mariano, régimes, tailles, importances, calendrier).
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from qcs.backtest.run_single_factors import RESULTS
from qcs.config import load_config
from qcs.volatility.features import SEQUENCE, STATIC, TABULAR, TARGETS, build_features, is_stale
from qcs.volatility.measures import HORIZONS, add_measures

log = logging.getLogger(__name__)

FIRST_TEST_YEAR = 2013
LAST_TEST_YEAR = 2025
VAL_YEARS = 2
FIT_SAMPLE = 200_000
VAL_SAMPLE = 100_000
TIME_BUDGET_HOURS = 3.0
OUT = RESULTS / "phase3b"


def paths(cfg):
    p = cfg.paths.processed
    return {
        "features": p / "vol_features.parquet",
        "gbm": p / "vol_3b_gbm.parquet",
        "gbm_val": p / "vol_3b_gbm_val.parquet",
        "nets": p / "vol_3b_nets.parquet",
        "nets_val": p / "vol_3b_nets_val.parquet",
        "forecasts": p / "vol_forecasts_3b.parquet",
        "schedule": OUT / "schedule.json",
    }


# ---------------------------------------------------------------------- découpage


def year_windows(calendar: pd.DatetimeIndex, year: int, h: int) -> dict:
    """Fenêtres de l'année de test Y pour l'horizon h (embargo h, purge h)."""
    last_prev = calendar[calendar.year == year - 1].max()
    pos = calendar.get_loc(last_prev)
    train_end = calendar[pos - h]
    val_start = calendar[calendar >= last_prev - pd.DateOffset(years=VAL_YEARS)].min()
    fit_end = calendar[calendar.get_loc(val_start) - h]
    test = calendar.year == year
    return {"train_end": train_end, "val_start": val_start, "fit_end": fit_end,
            "test_start": calendar[test].min(), "test_end": calendar[test].max()}  # fmt: skip


# ---------------------------------------------------------------------- étape 1


def stage_features(cfg) -> None:
    from qcs.volatility.run_benchmarks import load_daily

    daily, _ = load_daily(cfg)
    m = add_measures(daily)
    prices = pd.read_parquet(
        cfg.paths.interim / "prices" / "daily.parquet",
        columns=["ticker", "date", "close_raw", "volume_raw"],
    )
    volume = prices.assign(dollar_volume=prices["close_raw"] * prices["volume_raw"])[
        ["ticker", "date", "dollar_volume"]
    ]
    from qcs.data.prices import parse_chart
    from qcs.data.yahoo_client import YahooClient

    vix = parse_chart(YahooClient.from_config().chart("^VIX"))[["date", "close"]]
    monthly = pd.read_parquet(
        cfg.paths.processed / "panel_monthly.parquet", columns=["date", "ticker", "size"]
    )
    facts = pd.read_parquet(
        cfg.paths.interim / "fundamentals" / "facts_long.parquet", columns=["cik", "available"]
    )
    filings = facts.drop_duplicates()
    panel = pd.read_parquet(
        cfg.paths.processed / "panel_daily.parquet", columns=["date", "ticker", "cik"]
    )
    f = build_features(m, volume, vix, monthly, filings, panel.dropna(subset=["cik"]))
    f = f.merge(panel[["date", "ticker"]].assign(member=True), on=["date", "ticker"], how="left")
    f["member"] = f["member"].fillna(False).astype(bool)
    f["stale"] = is_stale(f)
    keep = ["ticker", "date", "member", "stale", "r2", "rv_w", "rv_m", *TABULAR,
            *[f"rv_{h}" for h in HORIZONS], *TARGETS]  # fmt: skip
    f = f[list(dict.fromkeys(keep))].sort_values(["ticker", "date"]).reset_index(drop=True)
    f.to_parquet(paths(cfg)["features"], index=False)
    log.info(
        "Variables : %d lignes, %d origines (membres non figés)",
        len(f),
        int((f.member & ~f.stale).sum()),
    )


def load_table(cfg):
    f = pd.read_parquet(paths(cfg)["features"])
    prices = pd.read_parquet(
        cfg.paths.interim / "prices" / "daily.parquet", columns=["ticker", "date"]
    )
    calendar = pd.DatetimeIndex(prices.loc[prices["ticker"] == "SPY", "date"]).sort_values()
    f["origin"] = f["member"] & ~f["stale"]
    return f, calendar


# ---------------------------------------------------------------------- étape 2 : LightGBM + HAR


def stage_gbm(cfg) -> None:
    from qcs.volatility.gbm import fit_lgb
    from qcs.volatility.models import har_design, har_fit, har_predict

    f, calendar = load_table(cfg)
    o = f[f["origin"]]
    preds, vals, imps = [], [], []
    for year in range(FIRST_TEST_YEAR, LAST_TEST_YEAR + 1):
        for h in HORIZONS:
            w = year_windows(calendar, year, h)
            y = f"y_{h}"
            train = o[(o["date"] <= w["train_end"])].dropna(subset=[y])
            fit = train[train["date"] <= w["fit_end"]]
            val = train[train["date"] >= w["val_start"]]
            test = o[(o["date"] >= w["test_start"]) & (o["date"] <= w["test_end"])]
            t0 = time.time()
            model, smear = fit_lgb(fit, val, TABULAR, y)
            p_test = model.predict(test[TABULAR], num_iteration=model.best_iteration)
            p_val = model.predict(val[TABULAR], num_iteration=model.best_iteration)
            har_full = har_fit(train, f"rv_{h}")
            har_part = har_fit(fit, f"rv_{h}")
            preds.append(test[["date", "ticker"]].assign(
                h=h, lgb_log=p_test, lgb=np.exp(p_test) * smear,
                har_log=har_design(test) @ har_full[0],
                har_pooled_duan=har_predict(test, *har_full, correction="duan"),
            ))  # fmt: skip
            vals.append(val[["date", "ticker", y]].rename(columns={y: "y"}).assign(
                year=year, h=h, lgb_log=p_val, har_log=har_design(val) @ har_part[0]))  # fmt: skip
            gain = model.feature_importance(importance_type="gain")
            imps.append(pd.Series(gain / gain.sum(), index=TABULAR).rename(f"{year}_h{h}"))
            log.info(
                "LightGBM %d h=%-2d : %d arbres, %d / %d / %d lignes, %.0f s",
                year, h, model.best_iteration, len(fit), len(val), len(test), time.time() - t0,
            )  # fmt: skip
    p = paths(cfg)
    pd.concat(preds).to_parquet(p["gbm"], index=False)
    pd.concat(vals).to_parquet(p["gbm_val"], index=False)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(imps).to_csv(OUT / "lgb_importances.csv")


# ---------------------------------------------------------------------- étape 3 : réseaux


def _dl_sets(f: pd.DataFrame, calendar, year: int, rng):
    """Indices d'apprentissage / validation / test et masques par horizon (tête à 3 sorties)."""
    w1 = year_windows(calendar, year, 1)
    w22 = year_windows(calendar, year, 22)
    last_prev = calendar[calendar.year == year - 1].max()
    pos = {h: calendar[calendar.get_loc(last_prev) - h] for h in HORIZONS}
    date = f["date"].to_numpy()
    base = f["origin"].to_numpy() & f["valid_start"].to_numpy()
    in_train = base & (date <= np.datetime64(w1["train_end"]))
    fit_idx = np.where(in_train & (date <= np.datetime64(w22["fit_end"])))[0]
    val_idx = np.where(in_train & (date >= np.datetime64(w1["val_start"])))[0]
    test_idx = np.where(
        base & (date >= np.datetime64(w1["test_start"])) & (date <= np.datetime64(w1["test_end"]))
    )[0]
    fit_idx = np.sort(rng.choice(fit_idx, size=min(FIT_SAMPLE, len(fit_idx)), replace=False))
    val_idx = np.sort(rng.choice(val_idx, size=min(VAL_SAMPLE, len(val_idx)), replace=False))

    def mask(idx):
        y = f[TARGETS].to_numpy()[idx]
        known = np.column_stack([date[idx] <= np.datetime64(pos[h]) for h in HORIZONS])
        return known & ~np.isnan(y)

    return fit_idx, mask(fit_idx), val_idx, mask(val_idx), test_idx


def stage_nets(cfg, years: list[int] | None = None, dry: bool = False) -> dict:
    from qcs.volatility.nets import predict_net, train_net
    from qcs.volatility.sequences import make_sequences

    f, calendar = load_table(cfg)
    schedule = json.loads(paths(cfg)["schedule"].read_text()) if not dry else {"every": 1}
    train_years = years or list(range(FIRST_TEST_YEAR, LAST_TEST_YEAR + 1, schedule["every"]))
    preds, vals, timing = [], [], {}
    for year in train_years:
        rng = np.random.default_rng(42 + year)
        stats_rows = np.where(
            f["origin"].to_numpy()
            & (f["date"] <= year_windows(calendar, year, 1)["train_end"]).to_numpy()
        )[0]
        data = make_sequences(f, SEQUENCE, STATIC, TARGETS, stats_rows)
        f["valid_start"] = data.valid_start
        fit_idx, fit_m, val_idx, val_m, _ = _dl_sets(f, calendar, year, rng)
        covered = [y for y in range(year, year + schedule["every"]) if y <= LAST_TEST_YEAR]
        test_idx = np.concatenate(
            [_dl_sets(f, calendar, y, np.random.default_rng(0))[4] for y in covered]
        )
        for kind in ("lstm", "transformer"):
            model, info = train_net(kind, data, fit_idx, fit_m, val_idx, val_m)
            timing[f"{year}_{kind}"] = info
            log.info(
                "%s %d : %d époques, %.0f s, perte val %.4f",
                kind,
                year,
                info["epochs"],
                info["seconds"],
                info["val_loss"],
            )
            if dry:
                continue
            p_fit = predict_net(model, data, fit_idx)
            resid = np.exp(data.y[fit_idx] - p_fit)
            smear = [float(np.mean(resid[fit_m[:, k], k])) for k in range(len(HORIZONS))]
            p_test = predict_net(model, data, test_idx)
            p_val = predict_net(model, data, val_idx)
            for k, h in enumerate(HORIZONS):
                f_k = np.exp(p_test[:, k]) * smear[k]
                preds.append(f.iloc[test_idx][["date", "ticker"]].assign(
                    h=h, model=kind, log_pred=p_test[:, k], f=f_k))  # fmt: skip
                vals.append(f.iloc[val_idx][["date", "ticker"]].assign(
                    year=year, h=h, model=kind, log_pred=p_val[:, k]))  # fmt: skip
    if not dry:
        p = paths(cfg)
        pd.concat(preds).to_parquet(p["nets"], index=False)
        pd.concat(vals).to_parquet(p["nets_val"], index=False)
        (OUT / "nets_timing.json").write_text(json.dumps(timing, indent=2, default=float))
    return timing


def stage_dryrun(cfg) -> None:
    """Chronométrage d'une année (2013) : applique la règle de calendrier pré-inscrite."""
    OUT.mkdir(parents=True, exist_ok=True)
    timing = stage_nets(cfg, years=[FIRST_TEST_YEAR], dry=True)
    seconds = sum(v["seconds"] for v in timing.values())
    n_years = LAST_TEST_YEAR - FIRST_TEST_YEAR + 1
    projected_h = seconds * n_years / 3600
    every = 1 if projected_h <= TIME_BUDGET_HOURS else 2
    decision = {"seconds_one_year": seconds, "projected_hours_annual": projected_h,
                "budget_hours": TIME_BUDGET_HOURS, "every": every,
                "rule": "pré-inscrite : tous les 2 ans si > 3 h au total"}  # fmt: skip
    paths(cfg)["schedule"].write_text(json.dumps(decision, indent=2))
    log.info("Calendrier : %s", decision)


# ---------------------------------------------------------------------- orchestration


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="all",
                        choices=["all", "features", "gbm", "dryrun", "nets", "eval"])  # fmt: skip
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config()
    if args.stage == "all":
        for st in ("features", "gbm", "dryrun", "nets", "eval"):
            log.info("=== étape %s (processus séparé) ===", st)
            subprocess.run(
                [sys.executable, "-m", "qcs.volatility.run_learners", "--stage", st], check=True
            )
        return
    if args.stage == "features":
        stage_features(cfg)
    elif args.stage == "gbm":
        stage_gbm(cfg)
    elif args.stage == "dryrun":
        stage_dryrun(cfg)
    elif args.stage == "nets":
        stage_nets(cfg)
    elif args.stage == "eval":
        from qcs.volatility.eval_learners import stage_eval

        stage_eval(cfg, paths(cfg), OUT)


if __name__ == "__main__":
    main()

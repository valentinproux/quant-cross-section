"""Phase 4 : MLP et attention transversale contre les baselines de la phase 2.

Usage :
    python -m qcs.models.run_deep                  # nets puis eval (processus séparés)
    python -m qcs.models.run_deep --stage dryrun   # une année, sans registre ni test

Protocole pré-inscrit dans docs/journal.md (phase 4, commit a6c20f9). Les 6 essais sont
inscrits au registre avant tout entraînement.

Sorties (results/phase4/) : models.csv, confidence_intervals.csv, seeds.csv,
predictions.parquet, returns.parquet.
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from qcs.backtest.bootstrap import ann_sharpe, interval, mean
from qcs.backtest.engine import quantile_weights, run_backtest
from qcs.backtest.metrics import deflated_sharpe, ic_series, newey_west_mean
from qcs.backtest.registry import Registry
from qcs.backtest.run_single_factors import COSTS_BPS, RESULTS, evaluate, load_returns
from qcs.config import load_config
from qcs.features.panel import FEATURES
from qcs.features.preprocess import LITERATURE_SIGNS, cross_sectional_rank, signed
from qcs.models.walk_forward import annual_splits

log = logging.getLogger(__name__)

OUT = RESULTS / "phase4"
FIRST_TEST_YEAR = 2013
SEEDS = range(5)
KINDS = ["mlp", "attention"]
CONSTRUCTIONS = ["equal", "value", "optimized"]
INPUTS = FEATURES + [f"{f}_missing" for f in FEATURES]
BASELINES = ["composite", "ridge", "lightgbm"]
PROFIT = "op_profitability"


def load_data(cfg) -> pd.DataFrame:
    """Mêmes entrées et même cible que la phase 2B."""
    panel = pd.read_parquet(cfg.paths.processed / "panel_monthly.parquet")
    data = signed(cross_sectional_rank(panel, FEATURES), LITERATURE_SIGNS)
    extra = panel[["date", "ticker", "target_ret", "target_rank"]]
    data = data.merge(extra.assign(mcap=np.exp(panel["size"])), on=["date", "ticker"])
    data["y"] = data["target_rank"] - 0.5
    return data.dropna(subset=["y"]).sort_values(["date", "ticker"]).reset_index(drop=True)


def splits_of(data: pd.DataFrame):
    dates = pd.DatetimeIndex(sorted(data["date"].unique()))
    return annual_splits(dates, FIRST_TEST_YEAR, dates[-1])


def trial_id(kind: str, construction: str, tag: str) -> str:
    return f"4-{kind}-{construction}-{tag}"


def stage_nets(cfg, tag: str, dry: bool) -> None:
    from qcs.models.deep import fit, predict, select_epochs

    data = load_data(cfg)
    splits = splits_of(data)[:1] if dry else splits_of(data)
    if not dry:
        OUT.mkdir(parents=True, exist_ok=True)
        registry = Registry(RESULTS / "registry.jsonl")
        for kind in KINDS:
            for c in CONSTRUCTIONS:
                params = {"model": kind, "construction": c, "seeds": 5, "kappa": 1.0}
                registry.register(trial_id(kind, c, tag), "deep", f"Phase 4 : {kind}, {c}", params)

    def arrays(dates):
        d = data[data["date"].isin(dates)]
        x = d[INPUTS].to_numpy(dtype=np.float32)
        return d, x, d["y"].to_numpy(dtype=np.float32), d["date"].to_numpy()

    preds, seeds = [], []
    for kind in KINDS:
        for s in splits:
            _, xf, yf, df = arrays(s.fit_dates)
            _, xv, yv, dv = arrays(s.val_dates)
            _, xa, ya, da = arrays(s.train_dates)
            test, xt, _, dt = arrays(s.test_dates)
            t0, per_seed = time.time(), []
            for seed in SEEDS:
                info = select_epochs(kind, xf, yf, df, xv, yv, dv, seed)
                info = {"model": kind, "year": s.test_year, "seed": seed, **info}
                seeds.append({**info, "train_months": len(s.train_dates)})
                model = fit(kind, xa, ya, da, info["best_epoch"], seed)
                if not dry:
                    per_seed.append(predict(model, xt, dt))
            if not dry:
                p = test[["date", "ticker", "target_ret", "mcap"]].assign(model=kind)
                for k, v in enumerate(per_seed):
                    p[f"seed_{k}"] = v
                preds.append(p.assign(pred=np.mean(per_seed, axis=0)))
            log.info("%s %d : %d mois d'apprentissage, 5 graines en %.0f s",
                     kind, s.test_year, len(s.train_dates), time.time() - t0)  # fmt: skip
    if dry:
        log.info("Essai à blanc :\n%s", pd.DataFrame(seeds).to_string(index=False))
        return
    pd.concat(preds).to_parquet(OUT / "predictions.parquet", index=False)
    pd.DataFrame(seeds).to_csv(OUT / "seeds.csv", index=False)


def all_monthly_sharpes() -> pd.Series:
    """Sharpe mensuels de tous les essais antérieurs (variance pour le Sharpe dégonflé)."""
    b = pd.read_csv(RESULTS / "phase2b" / "models.csv")
    c = pd.read_csv(RESULTS / "phase2c" / "comparison.csv")
    v = pd.read_csv(RESULTS / "phase3c" / "comparison.csv")
    return pd.concat(
        [
            pd.read_csv(RESULTS / "phase2a" / "single_factors.csv")["sr_monthly"],
            b.loc[b["model"] != "profitability_only", "sr_monthly"],
            c.loc[c["construction"] == "optimized", "sr_monthly"],
            v.loc[v["variant"] != "R0", "sr_monthly"],
        ]
    )


def stage_eval(cfg, tag: str) -> None:
    from qcs.portfolio.run_optimized import optimized_weights, risk_models

    p = pd.read_parquet(OUT / "predictions.parquet")
    ff = pd.read_parquet(cfg.paths.interim / "factors" / "ff_monthly.parquet")
    dates = pd.DatetimeIndex(sorted(p["date"].unique()))
    ret0, ret1 = load_returns(cfg, dates, lag=0), load_returns(cfg, dates, lag=1)
    universe = {t: set(g["ticker"]) for t, g in p.groupby("date")}
    risks = risk_models(cfg, dates, universe, with_lw=False)[0]

    rows, net, gross, ics, seed_ic = [], {}, {}, {}, []
    for kind in KINDS:
        q = p[p["model"] == kind]
        ics[kind] = ic_series(q, "pred")
        ic_mean, ic_t = newey_west_mean(ics[kind])
        singles = [ic_series(q, f"seed_{k}").mean() for k in SEEDS]
        seed_ic.append({"model": kind, "ic_ensemble": ic_mean, "ic_mean_seed": np.mean(singles),
                        "ic_std_seeds": np.std(singles, ddof=1)})  # fmt: skip
        for c in CONSTRUCTIONS:
            if c == "optimized":
                # Mêmes lignes que les signaux de 2C : capitalisation non exigée.
                sig = q[["date", "ticker"]].assign(value=q["pred"])
                w = optimized_weights(sig, risks, ret0, 1.0)[0]
            else:
                w = quantile_weights(q, "pred", weighting=c)
            bt = run_backtest(w, ret0, COSTS_BPS)
            row = evaluate(bt, run_backtest(w, ret1, [20]), ff)
            row.update({"trial_id": trial_id(kind, c, tag), "model": kind, "construction": c,
                        "ic_mean": ic_mean, "ic_t": ic_t})  # fmt: skip
            rows.append(row)
            net[(kind, c)], gross[(kind, c)] = bt["net_20bps"], bt["gross"]

    res = pd.DataFrame(rows)
    registry = Registry(RESULTS / "registry.jsonl")
    n_trials = registry.n_trials()
    var_sr = float(pd.concat([all_monthly_sharpes(), res["sr_monthly"]]).var())
    res["dsr"] = [
        deflated_sharpe(r.sr_monthly, r.months, r.skew, r.kurt, n_trials, var_sr)
        for r in res.itertuples()
    ]
    keep = ["ic_mean", "ic_t", "mean_annual", "sharpe", "sharpe_net_20bps", "alpha_annual",
            "alpha_t", "max_drawdown", "traded_mean", "dsr"]  # fmt: skip
    for r in res.itertuples():
        registry.record_result(r.trial_id, {k: getattr(r, k) for k in keep})

    # Baselines : déciles (2B), optimisé κ = 1 (2C) et IC, sur les mêmes 155 mois.
    b2 = pd.read_parquet(RESULTS / "phase2b" / "returns.parquet")
    c2 = pd.read_parquet(RESULTS / "phase2c" / "returns.parquet")
    pb = pd.read_parquet(RESULTS / "phase2b" / "predictions.parquet")
    base_ic = {m: ic_series(pb[pb["model"] == m], "pred") for m in BASELINES}
    data = load_data(cfg)
    base_ic[PROFIT] = ic_series(data[data["date"].isin(dates)], PROFIT)

    def base_net(m, c):
        if c == "optimized":
            return c2[(m, "k1", "net_20bps")]
        return b2[("profitability_only" if m == PROFIT else m, c, "net_20bps")]

    ci = []
    for kind in KINDS:
        ci.append({"model": kind, "stat": "ic", "construction": "", "vs": "",
                   **interval(ics[kind], mean)})  # fmt: skip
        for m, s in base_ic.items():
            ci.append({"model": kind, "stat": "ic", "construction": "", "vs": m,
                       **interval(ics[kind], mean, s)})  # fmt: skip
        for c in CONSTRUCTIONS:
            x = net[(kind, c)]
            ci.append({"model": kind, "stat": "sharpe_net", "construction": c, "vs": "",
                       **interval(x, ann_sharpe)})  # fmt: skip
            for m in [*BASELINES, PROFIT]:
                d = interval(x, ann_sharpe, base_net(m, c))
                ci.append({"model": kind, "stat": "sharpe_net", "construction": c, "vs": m, **d})
    res.to_csv(OUT / "models.csv", index=False)
    pd.DataFrame(ci).to_csv(OUT / "confidence_intervals.csv", index=False)
    pd.DataFrame(seed_ic).to_csv(OUT / "seeds_ic.csv", index=False)
    series = {(*k, "net_20bps"): v for k, v in net.items()}
    series |= {(*k, "gross"): v for k, v in gross.items()}
    pd.DataFrame(series).to_parquet(OUT / "returns.parquet")
    log.info("Essais au registre : %d", n_trials)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="all", choices=["all", "dryrun", "nets", "eval"])
    parser.add_argument("--tag", default="v1")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config()
    if args.stage == "all":
        for st in ("nets", "eval"):
            cmd = [sys.executable, "-m", "qcs.models.run_deep", "--stage", st, "--tag", args.tag]
            subprocess.run(cmd, check=True)
    elif args.stage == "eval":
        stage_eval(cfg, args.tag)
    else:
        stage_nets(cfg, args.tag, dry=args.stage == "dryrun")


if __name__ == "__main__":
    main()

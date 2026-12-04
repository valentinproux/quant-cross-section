"""Phase 5 : gain marginal des signaux textuels au-delà des 8 facteurs.

Usage : python -m qcs.text.run_text [--tag v1]
Protocole pré-inscrit dans docs/journal.md (phase 5, commit 1f61d8c). Les 6 essais sont
inscrits avant tout calcul de performance. Ni PyTorch ni LightGBM dans ce processus.

Sorties (results/phase5/) : models.csv, fama_macbeth.csv, ic.csv, coverage.csv,
signal_correlations.csv, confidence_intervals.csv, returns.parquet.
"""

from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from qcs.backtest.bootstrap import ann_sharpe, interval, mean
from qcs.backtest.engine import quantile_weights, run_backtest
from qcs.backtest.fama_macbeth import fama_macbeth
from qcs.backtest.metrics import deflated_sharpe, ic_series, newey_west_mean
from qcs.backtest.registry import Registry
from qcs.backtest.run_single_factors import COSTS_BPS, RESULTS, evaluate, load_returns
from qcs.config import load_config
from qcs.features.panel import FEATURES
from qcs.features.preprocess import LITERATURE_SIGNS, cross_sectional_rank, signed
from qcs.portfolio.run_optimized import optimized_weights, risk_models
from qcs.text.signals import attach_signal

log = logging.getLogger(__name__)

OUT = RESULTS / "phase5"
SIGNALS = ["t1", "t2"]
CONSTRUCTIONS = ["equal", "value", "optimized"]
FIRST = pd.Timestamp("2013-01-01")
CLEAN_START = pd.Timestamp("2021-09-01")  # modèle publié le 2021-08-30
CONTROLS = FEATURES + [f"{f}_missing" for f in FEATURES]


def previous_sharpes() -> pd.Series:
    b = pd.read_csv(RESULTS / "phase2b" / "models.csv")
    c = pd.read_csv(RESULTS / "phase2c" / "comparison.csv")
    v = pd.read_csv(RESULTS / "phase3c" / "comparison.csv")
    return pd.concat(
        [
            pd.read_csv(RESULTS / "phase2a" / "single_factors.csv")["sr_monthly"],
            b.loc[b["model"] != "profitability_only", "sr_monthly"],
            c.loc[c["construction"] == "optimized", "sr_monthly"],
            v.loc[v["variant"] != "R0", "sr_monthly"],
            pd.read_csv(RESULTS / "phase4" / "models.csv")["sr_monthly"],
        ]
    )


def build_data(cfg) -> pd.DataFrame:
    panel = pd.read_parquet(cfg.paths.processed / "panel_monthly.parquet")
    panel = panel[panel["date"] >= FIRST].reset_index(drop=True)
    for s in SIGNALS:
        pairs = pd.read_parquet(cfg.paths.interim / "text" / f"pairs_{s}.parquet")
        panel[f"raw_{s}"] = attach_signal(panel, pairs, s)
    data = signed(cross_sectional_rank(panel, FEATURES), LITERATURE_SIGNS)
    raw = panel[["date", "ticker", "target_ret", "target_rank", "raw_t1", "raw_t2"]]
    data = data.merge(raw.assign(mcap=np.exp(panel["size"])), on=["date", "ticker"])
    for s in SIGNALS:
        # Rang centré parmi les actions ayant le signal ; manquant sinon (pas d'imputation).
        g = data.groupby("date")[f"raw_{s}"]
        data[s] = g.rank(pct=True) - 0.5 / g.transform("count") - 0.5
    return data


def periods(data: pd.DataFrame) -> dict[str, pd.Series]:
    return {
        "all": pd.Series(True, index=data.index),
        "contaminated": data["date"] < CLEAN_START,
        "clean": data["date"] >= CLEAN_START,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="v1")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config()
    OUT.mkdir(parents=True, exist_ok=True)
    data = build_data(cfg)
    dates = pd.DatetimeIndex(sorted(data["date"].unique()))

    cov = data.groupby(data["date"].dt.year)[SIGNALS].agg(lambda x: x.notna().mean())
    cov.to_csv(OUT / "coverage.csv")
    corr = data.dropna(subset=SIGNALS)[[*SIGNALS, *FEATURES]].corr("spearman")[SIGNALS]
    corr.to_csv(OUT / "signal_correlations.csv")
    log.info("Couverture :\n%s", cov.round(3).to_string())

    registry = Registry(RESULTS / "registry.jsonl")
    done = {e["trial_id"] for e in registry.events() if e["event"] == "register"}
    for s in SIGNALS:
        for c in CONSTRUCTIONS:
            if f"5-{s}-{c}-{args.tag}" in done:  # reprise après un arrêt : déjà inscrit
                continue
            registry.register(f"5-{s}-{c}-{args.tag}", "text", f"Similarité 10-K {s}, {c}",
                              {"signal": s, "construction": c, "kappa": 1.0})  # fmt: skip

    ff = pd.read_parquet(cfg.paths.interim / "factors" / "ff_monthly.parquet")
    ret0, ret1 = load_returns(cfg, dates, lag=0), load_returns(cfg, dates, lag=1)
    universe = {t: set(g["ticker"]) for t, g in data.groupby("date")}
    risks = risk_models(cfg, dates, universe, with_lw=False)[0]

    rows, fm_rows, ic_rows, ci, net = [], [], [], [], {}
    for s in SIGNALS:
        d = data.dropna(subset=[s])
        for name, mask in periods(d).items():
            x = d[mask]
            ic = ic_series(x, s)
            m, t = newey_west_mean(ic)
            ic_rows.append({"signal": s, "period": name, "months": len(ic), "ic": m, "t": t})
            for spec, feats in (("alone", [s]), ("with_controls", [s, *CONTROLS])):
                r = fama_macbeth(x, "target_rank", feats).loc[s]
                fm_rows.append({"signal": s, "period": name, "spec": spec, **r.to_dict()})
        full = ic_series(d, s)
        ci.append({"signal": s, "stat": "ic", "construction": "", **interval(full, mean)})
        for c in CONSTRUCTIONS:
            if c == "optimized":
                sig = d[["date", "ticker"]].assign(value=d[s])
                w = optimized_weights(sig, risks, ret0, 1.0)[0]
            else:
                w = quantile_weights(d, s, weighting=c)
            bt = run_backtest(w, ret0, COSTS_BPS)
            row = evaluate(bt, run_backtest(w, ret1, [20]), ff)
            row.update({"trial_id": f"5-{s}-{c}-{args.tag}", "signal": s, "construction": c})
            rows.append(row)
            net[(s, c, "net_20bps")] = bt["net_20bps"]
            i = interval(bt["net_20bps"], ann_sharpe)
            ci.append({"signal": s, "stat": "sharpe_net", "construction": c, **i})

    res = pd.DataFrame(rows)
    n_trials = registry.n_trials()
    var_sr = float(pd.concat([previous_sharpes(), res["sr_monthly"]]).var())
    res["dsr"] = [
        deflated_sharpe(r.sr_monthly, r.months, r.skew, r.kurt, n_trials, var_sr)
        for r in res.itertuples()
    ]
    keep = ["mean_annual", "sharpe", "sharpe_net_20bps", "alpha_annual", "alpha_t",
            "max_drawdown", "traded_mean", "dsr"]  # fmt: skip
    for r in res.itertuples():
        registry.record_result(r.trial_id, {k: getattr(r, k) for k in keep})
    res.to_csv(OUT / "models.csv", index=False)
    pd.DataFrame(fm_rows).to_csv(OUT / "fama_macbeth.csv", index=False)
    pd.DataFrame(ic_rows).to_csv(OUT / "ic.csv", index=False)
    pd.DataFrame(ci).to_csv(OUT / "confidence_intervals.csv", index=False)
    pd.DataFrame(net).to_parquet(OUT / "returns.parquet")
    log.info("Essais au registre : %d", n_trials)


if __name__ == "__main__":
    main()

"""Phase 3C : la prévision de volatilité dans le modèle de risque du portefeuille.

Usage :
    python -m qcs.portfolio.run_vol_risk [--tag v1]

Protocole pré-inscrit dans docs/journal.md (phase 3C, commit 4aae0b3).

Trois modèles de risque, qui ne diffèrent que par la variance propre :
    R0 : résidus sur 252 séances (identique à la phase 2C)
    R1 : R0 × (prévision LSTM à 22 j / variance réalisée sur 252 j), ratio borné [0,25 ; 4]
    R2 : idem avec la prévision HAR groupé Duan (témoin)

Sorties (results/phase3c/) : comparison.csv, deciles_calibration.csv, returns.parquet,
coverage.csv (part des actions dont le risque est effectivement ajusté).
"""

from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from qcs.backtest.engine import quantile_weights, run_backtest
from qcs.backtest.metrics import deflated_sharpe
from qcs.backtest.registry import Registry
from qcs.backtest.run_single_factors import COSTS_BPS, RESULTS, evaluate, load_returns
from qcs.config import load_config
from qcs.features.panel import FEATURES
from qcs.portfolio.risk import WINDOW, adjust_specific_risk
from qcs.portfolio.run_optimized import (
    MODELS,
    calibration,
    exante_vol,
    load_signals,
    optimized_weights,
    risk_models,
)
from qcs.reproducibility import set_global_seed

log = logging.getLogger(__name__)

VARIANTS = {"R1": "lstm", "R2": "har_pooled_duan"}
TARGET_VOL = 0.10


def trailing_variance(cfg, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Moyenne de r² sur les 252 séances jusqu'à chaque date (date × ticker)."""
    prices = pd.read_parquet(
        cfg.paths.interim / "prices" / "daily.parquet", columns=["ticker", "date", "ret"]
    )
    wide = prices.pivot(index="date", columns="ticker", values="ret").sort_index()
    tv = (wide**2).rolling(WINDOW, min_periods=200).mean()
    return tv.reindex(dates)


def forecasts_at(cfg, dates: pd.DatetimeIndex, model: str) -> pd.DataFrame:
    fc = pd.read_parquet(cfg.paths.processed / "vol_forecasts_3b.parquet")
    fc = fc[(fc["model"] == model) & (fc["h"] == 22) & fc["date"].isin(dates)]
    return fc.pivot_table(index="date", columns="ticker", values="f")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="v1")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config()
    set_global_seed(cfg.seed)
    out = RESULTS / "phase3c"
    out.mkdir(parents=True, exist_ok=True)

    signals = load_signals(cfg)
    dates = pd.DatetimeIndex(sorted(signals["date"].unique()))
    universe = {t: set(g["ticker"]) for t, g in signals.groupby("date")}
    risks = {"R0": risk_models(cfg, dates, universe, with_lw=False)[0]}
    tv = trailing_variance(cfg, dates)
    coverage = []
    for name, model in VARIANTS.items():
        fc = forecasts_at(cfg, dates, model)
        risks[name] = {}
        for t in dates:
            f_t = fc.loc[t] if t in fc.index else pd.Series(dtype=float)
            risks[name][t], share = adjust_specific_risk(risks["R0"][t], f_t, tv.loc[t])
            coverage.append({"variant": name, "date": t, "share_adjusted": share})
    pd.DataFrame(coverage).to_csv(out / "coverage.csv", index=False)
    share = pd.DataFrame(coverage).groupby("variant")["share_adjusted"].mean().round(3)
    log.info("Part des actions ajustées : %s", share.to_dict())

    ret0 = load_returns(cfg, dates, lag=0)
    ret1 = load_returns(cfg, dates, lag=1)
    ff = pd.read_parquet(cfg.paths.interim / "factors" / "ff_monthly.parquet")
    names = FEATURES + MODELS

    # Contrôle : R0 doit redonner les rendements de la phase 2C (κ = 1).
    ref = pd.read_parquet(RESULTS / "phase2c" / "returns.parquet")
    sig0 = signals[signals["signal"] == names[0]].dropna(subset=["value"])
    w0, _ = optimized_weights(sig0, risks["R0"], ret0, 1.0)
    gap = (run_backtest(w0, ret0)["gross"] - ref[(names[0], "k1", "gross")]).abs().max()
    log.info("Contrôle R0 = 2C (%s) : écart max %.2e", names[0], gap)
    if gap > 1e-6:
        raise RuntimeError("R0 ne redonne pas les résultats de la phase 2C")

    registry = Registry(RESULTS / "registry.jsonl")
    trials = {}
    for name in names:
        for v, model in VARIANTS.items():
            tid = f"3C-{name}-{v}-{args.tag}"
            registry.register(
                tid, "vol_risk", f"Optimisé κ = 1 sur {name}, risque propre ajusté par {model}",
                {"signal": name, "variant": v, "forecast": model, "horizon": 22,
                 "ratio_bounds": [0.25, 4.0], "kappa": 1.0},
            )  # fmt: skip
            trials[(name, v)] = tid

    rows, series, dec_rows = [], {}, []
    for name in names:
        sig = signals[signals["signal"] == name].dropna(subset=["value"])
        wd = quantile_weights(sig.rename(columns={"value": "s"}), "s", weighting="value")
        bt_d = run_backtest(wd, ret0)
        dec = {"signal": name}
        for v in ["R0", *VARIANTS]:
            dec[f"bias_{v}"] = calibration(bt_d["gross"], exante_vol(wd, risks[v])["factor"])
            w, info = optimized_weights(sig, risks[v], ret0, 1.0)
            bt = run_backtest(w, ret0, COSTS_BPS)
            row = evaluate(bt, run_backtest(w, ret1, [20]), ff)
            bias = calibration(bt["gross"], info["ex_ante_vol_month"])
            vol = bt["gross"].std() * np.sqrt(12)
            row.update({"signal": name, "variant": v, "trial_id": trials.get((name, v), "2C (R0)"),
                        "bias": bias, "abs_bias_err": abs(bias - 1), "vol_realized": vol,
                        "vol_err": abs(vol - TARGET_VOL)})  # fmt: skip
            rows.append(row)
            series[(name, v, "net_20bps")] = bt["net_20bps"]
            log.info(
                "%-17s %s : biais %.2f, vol %.1f %%, Sharpe net %+.2f, rotation %.2f",
                name, v, bias, 100 * vol, row["sharpe_net_20bps"], row["traded_mean"],
            )  # fmt: skip
        dec_rows.append(dec)

    res = pd.DataFrame(rows)
    is_trial = res["variant"] != "R0"
    m2b = pd.read_csv(RESULTS / "phase2b" / "models.csv")
    c2c = pd.read_csv(RESULTS / "phase2c" / "comparison.csv")
    prev = pd.concat(
        [
            pd.read_csv(RESULTS / "phase2a" / "single_factors.csv")["sr_monthly"],
            m2b.loc[m2b["model"] != "profitability_only", "sr_monthly"],
            c2c.loc[c2c["construction"] == "optimized", "sr_monthly"],
        ]
    )
    var_sr = float(pd.concat([prev, res.loc[is_trial, "sr_monthly"]]).var())
    n_trials = registry.n_trials()
    res["dsr"] = [deflated_sharpe(r.sr_monthly, r.months, r.skew, r.kurt, n_trials, var_sr)
                  for r in res.itertuples()]  # fmt: skip
    for r in res[is_trial].itertuples():
        registry.record_result(
            r.trial_id,
            {k: getattr(r, k) for k in ["sharpe", "sharpe_net_20bps", "traded_mean", "bias",
                                         "vol_realized", "beta_mkt", "dsr"]},
        )  # fmt: skip
    res.to_csv(out / "comparison.csv", index=False)
    pd.DataFrame(dec_rows).to_csv(out / "deciles_calibration.csv", index=False)
    pd.DataFrame(series).to_parquet(out / "returns.parquet")
    log.info("Essais au registre : %d", n_trials)


if __name__ == "__main__":
    main()

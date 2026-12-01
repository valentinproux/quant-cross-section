"""Phase 2C : portefeuilles optimisés contre déciles, pour les 11 signaux déjà inscrits.

Usage :
    python -m qcs.portfolio.run_optimized [--tag v1] [--dry-run]

Protocole pré-inscrit dans docs/journal.md (phase 2C, commit 154aed0).
--dry-run : un signal, κ = 1, quelques dates, sans toucher au registre (vérification).

Sorties (results/phase2c/) :
    comparison.csv     une ligne par (signal, construction) : Sharpe brut/net, rotation,
                       bêta, alpha, volatilité réalisée, calibration, DSR
    calibration.csv    biais du modèle factoriel et de Ledoit-Wolf sur les déciles
    returns.parquet    rendements mensuels
    exante.parquet     volatilité ex ante mensuelle de chaque portefeuille
"""

from __future__ import annotations

import argparse
import logging
import time

import numpy as np
import pandas as pd

from qcs.backtest.engine import quantile_weights, run_backtest
from qcs.backtest.metrics import deflated_sharpe
from qcs.backtest.registry import Registry
from qcs.backtest.run_single_factors import COSTS_BPS, RESULTS, evaluate, load_returns
from qcs.config import load_config
from qcs.features.panel import FEATURES
from qcs.features.preprocess import LITERATURE_SIGNS, cross_sectional_rank, signed
from qcs.portfolio.optimizer import grinold_alpha, optimize
from qcs.portfolio.risk import WINDOW, factor_risk_model, ledoit_wolf_cov
from qcs.reproducibility import set_global_seed

log = logging.getLogger(__name__)

FIRST_TEST = pd.Timestamp("2013-01-01")
KAPPAS = [1.0, 0.5, 2.0]
FACTOR_COLS = ["mkt_rf", "smb", "hml", "rmw", "cma", "mom"]
MODELS = ["composite", "ridge", "lightgbm"]


def load_signals(cfg) -> pd.DataFrame:
    """Signaux en format long : date, ticker, signal_name, value, mcap (fenêtre de test)."""
    panel = pd.read_parquet(cfg.paths.processed / "panel_monthly.parquet")
    ranks = signed(cross_sectional_rank(panel, FEATURES), LITERATURE_SIGNS)
    mcap = panel[["date", "ticker"]].assign(mcap=np.exp(panel["size"]))
    long = ranks.melt(["date", "ticker"], FEATURES, "signal", "value")
    preds = pd.read_parquet(RESULTS / "phase2b" / "predictions.parquet")
    preds = preds.rename(columns={"model": "signal", "pred": "value"})
    long = pd.concat([long, preds[["date", "ticker", "signal", "value"]]])
    long = long.merge(mcap, on=["date", "ticker"])
    return long[long["date"] >= FIRST_TEST].reset_index(drop=True)


def risk_models(cfg, dates: pd.DatetimeIndex, universe: dict, with_lw: bool = True):
    """Modèle factoriel (et Ledoit-Wolf) à chaque date, sur les 252 séances jusqu'à t."""
    prices = pd.read_parquet(
        cfg.paths.interim / "prices" / "daily.parquet", columns=["ticker", "date", "ret"]
    )
    ff = pd.read_parquet(cfg.paths.interim / "factors" / "ff_daily.parquet").set_index("date")
    tickers = sorted(set().union(*universe.values()))
    wide = prices[prices["ticker"].isin(tickers)].pivot(
        index="date", columns="ticker", values="ret"
    )
    wide = wide.reindex(ff.index.intersection(wide.index))
    excess = wide.sub(ff.loc[wide.index, "rf_precise"], axis=0)
    factors = ff.loc[excess.index, FACTOR_COLS]
    out_f, out_lw = {}, {}
    for t in dates:
        win = excess.loc[:t].iloc[-WINDOW:]
        # Ordre trié : l'ordre de parcours d'un set de chaînes change d'un processus à
        # l'autre (hachage aléatoire de Python) et suffisait à rendre les résultats non
        # reproductibles à ~1e-5 près (corrigé le 2026-12-01, voir le journal).
        cols = sorted(c for c in universe[t] if c in win.columns)
        out_f[t] = factor_risk_model(win[cols], factors.loc[win.index])
        if with_lw:
            out_lw[t] = ledoit_wolf_cov(win[cols])
    return out_f, out_lw


def optimized_weights(sig: pd.DataFrame, risks: dict, ret0: pd.DataFrame, kappa: float):
    """Boucle chronologique : poids optimisés, en tenant compte des poids précédents dérivés."""
    hold = ret0.set_index(["formation_date", "ticker"])["hold_ret"]
    rows, infos = [], []
    w_prev = pd.Series(dtype=float)
    for t, g in sig.groupby("date", sort=True):
        risk = risks[t]
        s = g.set_index("ticker")["value"]
        alpha = grinold_alpha(s, pd.Series(risk.specific_vol, index=risk.tickers))
        w, info = optimize(alpha, risk, w_prev, kappa=kappa)
        rows.append(pd.DataFrame({"date": t, "ticker": w.index, "weight": w.to_numpy()}))
        infos.append({"date": t, **info})
        has_ret = t in hold.index.get_level_values(0)
        r = hold.xs(t, level="formation_date") if has_ret else pd.Series(dtype=float)
        w_prev = w * (1 + r.reindex(w.index).fillna(0.0))
    return pd.concat(rows, ignore_index=True), pd.DataFrame(infos).set_index("date")


def calibration(r: pd.Series, exante: pd.Series) -> float:
    """Statistique de biais : écart-type de r / volatilité ex ante (1 = bien calibré)."""
    z = (r / exante.reindex(r.index)).dropna()
    return float(z.std())


def exante_vol(weights: pd.DataFrame, risks_f: dict, risks_lw: dict | None = None) -> pd.DataFrame:
    out = []
    for t, g in weights.groupby("date"):
        w = g.set_index("ticker")["weight"]
        rf = risks_f[t]
        vf = rf.portfolio_vol(w.reindex(rf.tickers).fillna(0).to_numpy())
        row = {"date": t, "factor": vf}
        if risks_lw is not None:
            cols, cov = risks_lw[t]
            x = w.reindex(cols).fillna(0).to_numpy()
            row["ledoit_wolf"] = float(np.sqrt(x @ cov @ x))
        out.append(row)
    return pd.DataFrame(out).set_index("date")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="v1")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--rerun",
        action="store_true",
        help="recalcul d'essais déjà inscrits (après correction) : pas de nouvelle inscription, "
        "un second résultat est ajouté au registre",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config()
    set_global_seed(cfg.seed)

    signals = load_signals(cfg)
    names = FEATURES + MODELS
    dates = pd.DatetimeIndex(sorted(signals["date"].unique()))
    if args.dry_run:
        dates = dates[:6]
        signals = signals[signals["date"].isin(dates)]
        names = ["op_profitability"]
    universe = {t: set(g["ticker"]) for t, g in signals.groupby("date")}
    t0 = time.time()
    risks_f, risks_lw = risk_models(cfg, dates, universe, with_lw=not args.dry_run)
    log.info("Modèles de risque : %d dates en %.0f s", len(dates), time.time() - t0)
    ret0 = load_returns(cfg, dates, lag=0)
    ret1 = load_returns(cfg, dates, lag=1)
    ff = pd.read_parquet(cfg.paths.interim / "factors" / "ff_monthly.parquet")

    if args.dry_run:
        sig = signals[signals["signal"] == "op_profitability"]
        t0 = time.time()
        w, info = optimized_weights(sig, risks_f, ret0, 1.0)
        log.info("Essai à blanc : %d optimisations en %.1f s", len(info), time.time() - t0)
        log.info("\n%s", info.round(4).to_string())
        log.info("Rendements bruts : %s", run_backtest(w, ret0)["gross"].round(4).tolist())
        return

    out_dir = RESULTS / "phase2c"
    out_dir.mkdir(parents=True, exist_ok=True)
    registry = Registry(RESULTS / "registry.jsonl")
    trials = {}
    for name in names:
        for kappa in KAPPAS:
            tid = f"2C-{name}-k{kappa:g}-{args.tag}"
            trials[(name, kappa)] = tid
            if args.rerun:
                continue
            registry.register(
                tid, "optimized", f"Portefeuille optimisé sur {name}, κ = {kappa:g}",
                {"signal": name, "kappa": kappa, "ic": 0.02, "cost_bps": 20, "max_weight": 0.02,
                 "max_gross": 2.0, "vol_target": 0.10, "risk_model": "FF6 + spécifique, 252 j"},
            )  # fmt: skip

    rows, series, exantes, calib = [], {}, {}, []
    for name in names:
        sig = signals[signals["signal"] == name].dropna(subset=["value"])
        # Référence : déciles pondérés par la capitalisation, même fenêtre.
        wd = quantile_weights(sig.rename(columns={"value": "s"}), "s", weighting="value")
        bt_d = run_backtest(wd, ret0, COSTS_BPS)
        row = evaluate(bt_d, run_backtest(wd, ret1, [20]), ff)
        ex_d = exante_vol(wd, risks_f, risks_lw)
        row.update({"signal": name, "construction": "deciles_vw", "kappa": np.nan,
                    "trial_id": "", "vol_realized": bt_d["gross"].std() * np.sqrt(12),
                    "bias_factor": calibration(bt_d["gross"], ex_d["factor"])})  # fmt: skip
        rows.append(row)
        dec_net = row["sharpe_net_20bps"]
        calib.append(
            {
                "signal": name,
                "bias_factor": calibration(bt_d["gross"], ex_d["factor"]),
                "bias_ledoit_wolf": calibration(bt_d["gross"], ex_d["ledoit_wolf"]),
            }
        )
        series[(name, "deciles", "net_20bps")] = bt_d["net_20bps"]
        for kappa in KAPPAS:
            t0 = time.time()
            w, info = optimized_weights(sig, risks_f, ret0, kappa)
            bt = run_backtest(w, ret0, COSTS_BPS)
            row = evaluate(bt, run_backtest(w, ret1, [20]), ff)
            row.update({"signal": name, "construction": "optimized", "kappa": kappa,
                        "trial_id": trials[(name, kappa)],
                        "vol_realized": bt["gross"].std() * np.sqrt(12),
                        "bias_factor": calibration(bt["gross"], info["ex_ante_vol_month"]),
                        "n_not_optimal": int((info["status"] != "optimal").sum())})  # fmt: skip
            rows.append(row)
            series[(name, f"k{kappa:g}", "net_20bps")] = bt["net_20bps"]
            series[(name, f"k{kappa:g}", "gross")] = bt["gross"]
            exantes[(name, kappa)] = info["ex_ante_vol_month"]
            log.info(
                "%-17s κ=%-3g Sharpe net 20 pb %+.2f (déciles %+.2f), rotation %.2f, %.0f s",
                name, kappa, row["sharpe_net_20bps"], dec_net, row["traded_mean"],
                time.time() - t0,
            )  # fmt: skip

    res = pd.DataFrame(rows)
    opt = res["construction"] == "optimized"
    sr_2a = pd.read_csv(RESULTS / "phase2a" / "single_factors.csv")["sr_monthly"]
    m2b = pd.read_csv(RESULTS / "phase2b" / "models.csv")
    sr_2b = m2b.loc[m2b["model"] != "profitability_only", "sr_monthly"]
    sr_prev = pd.concat([sr_2a, sr_2b])
    var_sr = float(pd.concat([sr_prev, res.loc[opt, "sr_monthly"]]).var())
    n_trials = registry.n_trials()
    res["dsr"] = [
        deflated_sharpe(r.sr_monthly, r.months, r.skew, r.kurt, n_trials, var_sr)
        for r in res.itertuples()
    ]
    for r in res[opt].itertuples():
        registry.record_result(
            r.trial_id,
            {k: getattr(r, k) for k in ["mean_annual", "sharpe", "sharpe_net_20bps", "alpha_annual",
                                         "alpha_t", "traded_mean", "beta_mkt", "vol_realized",
                                         "bias_factor", "dsr"]},
        )  # fmt: skip
    res.to_csv(out_dir / "comparison.csv", index=False)
    pd.DataFrame(calib).to_csv(out_dir / "calibration.csv", index=False)
    pd.DataFrame(series).to_parquet(out_dir / "returns.parquet")
    pd.DataFrame(exantes).to_parquet(out_dir / "exante.parquet")
    log.info("Essais au registre : %d", n_trials)


if __name__ == "__main__":
    main()

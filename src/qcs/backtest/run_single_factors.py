"""Phase 2A : les 8 signaux pris un par un, en long-short par déciles.

Usage :
    python -m qcs.backtest.run_single_factors [--tag v1]

Chaque (signal, pondération) est un essai inscrit au registre (results/registry.jsonl)
AVANT d'être calculé. Les variantes de coûts et d'exécution décalée sont des analyses de
sensibilité du même essai, pas des essais distincts.

Sorties (results/phase2a/) :
    single_factors.csv     une ligne par essai : IC, rendement, Sharpe, alpha, coûts, DSR
    returns.parquet        rendements mensuels de chaque essai (brut, net, décalé)
    ic.parquet             IC de rang mensuel de chaque signal
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from qcs.backtest.engine import execution_dates, holding_returns, quantile_weights, run_backtest
from qcs.backtest.metrics import deflated_sharpe, ff_alpha, ic_series, newey_west_mean, summarize
from qcs.backtest.registry import Registry
from qcs.config import PROJECT_ROOT, load_config
from qcs.features.panel import FEATURES
from qcs.features.preprocess import LITERATURE_SIGNS, cross_sectional_rank, signed
from qcs.reproducibility import set_global_seed

log = logging.getLogger(__name__)

# QCS_RESULTS_DIR : dossier de résultats alternatif (vérification de reproductibilité,
# voir qcs.reproduce), avec son propre registre ; par défaut results/.
RESULTS = Path(os.environ.get("QCS_RESULTS_DIR", PROJECT_ROOT / "results"))
COSTS_BPS = [0, 10, 20, 30]
WEIGHTINGS = ["equal", "value"]
RECORDED = [
    "ic_mean",
    "ic_t",
    "mean_annual",
    "sharpe",
    "sharpe_net_20bps",
    "alpha_annual",
    "alpha_t",
    "max_drawdown",
    "traded_mean",
    "dsr",
]


def evaluate(bt: pd.DataFrame, bt_lag: pd.DataFrame, ff: pd.DataFrame) -> dict:
    """Mesures d'un essai : brut, nets de coûts, exécution décalée, alpha, forme de la loi."""
    row = summarize(bt, "gross")
    for c in COSTS_BPS[1:]:
        net = summarize(bt, f"net_{c}bps")
        row[f"sharpe_net_{c}bps"] = net["sharpe"]
        row[f"mean_net_{c}bps"] = net["mean_annual"]
    row["sharpe_lag1_gross"] = summarize(bt_lag, "gross")["sharpe"]
    row["sharpe_lag1_net_20bps"] = summarize(bt_lag, "net_20bps")["sharpe"]
    alpha = ff_alpha(bt["gross"], ff)
    row.update(
        {"alpha_annual": alpha["alpha_annual"], "alpha_t": alpha["alpha_t"],
         "beta_mkt": alpha["beta_mkt_rf"], "r2_ff": alpha["r2"]}
    )  # fmt: skip
    r = bt["gross"].dropna()
    row["sr_monthly"] = float(r.mean() / r.std())
    row["skew"] = float(stats.skew(r))
    row["kurt"] = float(stats.kurtosis(r, fisher=False))
    row["n_missing"] = int(bt["n_missing"].sum())
    return row


def load_returns(cfg, formation: pd.DatetimeIndex, lag: int) -> pd.DataFrame:
    prices = pd.read_parquet(
        cfg.paths.interim / "prices" / "daily.parquet", columns=["ticker", "date", "ret"]
    )
    calendar = pd.DatetimeIndex(prices.loc[prices["ticker"] == "SPY", "date"]).sort_values()
    # Date terminale : fin du mois suivant la dernière formation (fin de la dernière détention).
    last_end = calendar[calendar.to_period("M") == formation[-1].to_period("M") + 1].max()
    exe = execution_dates(formation.append(pd.DatetimeIndex([last_end])), calendar, lag)
    return holding_returns(prices, exe, calendar)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="v1", help="suffixe des identifiants d'essai")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config()
    set_global_seed(cfg.seed)
    out_dir = RESULTS / "phase2a"
    out_dir.mkdir(parents=True, exist_ok=True)
    registry = Registry(RESULTS / "registry.jsonl")

    panel = pd.read_parquet(cfg.paths.processed / "panel_monthly.parquet")
    panel = panel[panel["date"] >= pd.Timestamp(cfg.period.evaluation_start)].reset_index(drop=True)
    ff = pd.read_parquet(cfg.paths.interim / "factors" / "ff_monthly.parquet")
    formation = pd.DatetimeIndex(sorted(panel["date"].unique()))
    log.info(
        "%d dates de formation : %s → %s", len(formation), formation[0].date(), formation[-1].date()
    )

    ret0 = load_returns(cfg, formation, lag=0)
    ret1 = load_returns(cfg, formation, lag=1)
    # Cohérence : la détention standard doit redonner la cible du panel.
    chk = panel[["date", "ticker", "target_ret"]].merge(
        ret0.rename(columns={"formation_date": "date"}), on=["date", "ticker"]
    )
    gap = (chk["target_ret"] - chk["hold_ret"]).abs().max()
    log.info("Détention standard vs target_ret : %d lignes, écart max %.2e", len(chk), gap)
    if gap > 1e-9:
        raise RuntimeError("Les rendements de détention ne redonnent pas la cible du panel")

    signals = signed(cross_sectional_rank(panel, FEATURES), LITERATURE_SIGNS)
    # Capitalisation brute pour la pondération (la colonne `size` de `signals` est un rang).
    raw = panel[["date", "ticker", "target_ret"]].assign(mcap=np.exp(panel["size"]))
    signals = signals.merge(raw, on=["date", "ticker"])

    rows, series, ics = [], {}, {}
    for feat in FEATURES:
        ic = ic_series(signals, feat)
        ics[feat] = ic
        ic_mean, ic_t = newey_west_mean(ic)
        for weighting in WEIGHTINGS:
            trial = f"2A-{feat}-{weighting}-{args.tag}"
            sign = LITERATURE_SIGNS[feat]
            params = {
                "feature": feat,
                "sign": sign,
                "weighting": weighting,
                "n_bins": 10,
                "start": str(formation[0].date()),
                "end": str(formation[-1].date()),
            }
            description = f"Décile 10 − décile 1 sur {feat} (signe {sign:+d})"
            registry.register(trial, "single_factor", description, params)

            w = quantile_weights(signals, feat, n_bins=10, weighting=weighting)
            bt = run_backtest(w, ret0, COSTS_BPS)
            bt_lag = run_backtest(w, ret1, [20])
            row = evaluate(bt, bt_lag, ff)
            row.update(
                {"trial_id": trial, "feature": feat, "weighting": weighting,
                 "ic_mean": ic_mean, "ic_t": ic_t}
            )  # fmt: skip
            rows.append(row)
            series[(feat, weighting, "gross")] = bt["gross"]
            series[(feat, weighting, "net_20bps")] = bt["net_20bps"]
            series[(feat, weighting, "lag1_gross")] = bt_lag["gross"]
            log.info(
                "%-18s %-5s IC %+.3f (t %+.1f)  Sharpe brut %+.2f  net 20 pb %+.2f",
                feat, weighting, ic_mean, ic_t, row["sharpe"], row["sharpe_net_20bps"],
            )  # fmt: skip

    res = pd.DataFrame(rows)
    # Sharpe dégonflé : nombre total d'essais inscrits au registre, variance des Sharpe mensuels.
    n_trials = registry.n_trials()
    var_sr = float(res["sr_monthly"].var())
    res["dsr"] = [
        deflated_sharpe(r.sr_monthly, r.months, r.skew, r.kurt, n_trials, var_sr)
        for r in res.itertuples()
    ]
    for r in res.itertuples():
        registry.record_result(r.trial_id, {k: getattr(r, k) for k in RECORDED})
    res.to_csv(out_dir / "single_factors.csv", index=False)
    pd.DataFrame(series).to_parquet(out_dir / "returns.parquet")
    pd.DataFrame(ics).to_parquet(out_dir / "ic.parquet")
    cols = ["feature", "weighting", *RECORDED[:-1], "sharpe_lag1_gross", "dsr"]
    log.info("Essais au registre : %d", n_trials)
    log.info("Résultats :\n%s", res[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()

"""Phase 2B : composite, ridge et LightGBM en walk-forward annuel.

Usage :
    python -m qcs.models.run_models [--tag v1]

Protocole pré-inscrit dans docs/journal.md (phase 2B). Les 6 essais (3 modèles × 2
pondérations) sont inscrits au registre AVANT tout entraînement.

Sorties (results/phase2b/) :
    models.csv              une ligne par essai (+ la référence « rentabilité seule »)
    predictions.parquet     prédictions hors échantillon (date, ticker, modèle)
    returns.parquet         rendements mensuels des portefeuilles
    selected_params.csv     hyperparamètres retenus chaque année
    ridge_coefficients.csv  coefficients de ridge chaque année
    lgb_importances.csv     importances (gain) de LightGBM chaque année
"""

from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from qcs.backtest.engine import quantile_weights, run_backtest
from qcs.backtest.metrics import deflated_sharpe, ic_series, newey_west_mean
from qcs.backtest.registry import Registry
from qcs.backtest.run_single_factors import COSTS_BPS, RESULTS, evaluate, load_returns
from qcs.config import load_config
from qcs.features.panel import FEATURES
from qcs.features.preprocess import LITERATURE_SIGNS, cross_sectional_rank, signed
from qcs.models.estimators import LGB_GRID, RIDGE_GRID, Composite, LGBModel, RidgeModel
from qcs.models.walk_forward import annual_splits
from qcs.reproducibility import set_global_seed

log = logging.getLogger(__name__)

FIRST_TEST_YEAR = 2013
INPUTS = FEATURES + [f"{f}_missing" for f in FEATURES]
MODELS = {
    "composite": (lambda p: Composite(FEATURES), [{}]),
    "ridge": (lambda p: RidgeModel(**p), RIDGE_GRID),
    "lightgbm": (lambda p: LGBModel(**p), LGB_GRID),
}


def mean_ic(df: pd.DataFrame, pred: np.ndarray) -> float:
    return float(ic_series(df.assign(pred=pred), "pred").mean())


def walk_forward(data: pd.DataFrame, name: str, splits) -> tuple[pd.DataFrame, list[dict], list]:
    """Prédictions hors échantillon d'un modèle, année par année."""
    make, grid = MODELS[name]
    preds, chosen, fitted = [], [], []
    for s in splits:
        train = data[data["date"].isin(s.train_dates)]
        test = data[data["date"].isin(s.test_dates)]
        best = grid[0]
        if len(grid) > 1:
            fit = data[data["date"].isin(s.fit_dates)]
            val = data[data["date"].isin(s.val_dates)]
            scores = []
            for params in grid:
                m = make(params).fit(fit[INPUTS], fit["y"])
                scores.append(mean_ic(val, m.predict(val[INPUTS])))
            best = grid[int(np.argmax(scores))]
            chosen.append({"model": name, "test_year": s.test_year, **best,
                           "val_ic": max(scores)})  # fmt: skip
        model = make(best).fit(train[INPUTS], train["y"])
        fitted.append((s.test_year, model))
        preds.append(test[["date", "ticker"]].assign(pred=model.predict(test[INPUTS])))
        log.info("%-9s %d : entraînement %d lignes, test %d lignes, %s",
                 name, s.test_year, len(train), len(test), best or "—")  # fmt: skip
    return pd.concat(preds, ignore_index=True), chosen, fitted


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="v1")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config()
    set_global_seed(cfg.seed)
    out_dir = RESULTS / "phase2b"
    out_dir.mkdir(parents=True, exist_ok=True)
    registry = Registry(RESULTS / "registry.jsonl")

    panel = pd.read_parquet(cfg.paths.processed / "panel_monthly.parquet")
    ff = pd.read_parquet(cfg.paths.interim / "factors" / "ff_monthly.parquet")
    data = signed(cross_sectional_rank(panel, FEATURES), LITERATURE_SIGNS)
    data = data.merge(
        panel[["date", "ticker", "target_ret", "target_rank"]].assign(mcap=np.exp(panel["size"])),
        on=["date", "ticker"],
    )
    data["y"] = data["target_rank"] - 0.5
    data = data.dropna(subset=["y"]).reset_index(drop=True)

    dates = pd.DatetimeIndex(sorted(data["date"].unique()))
    splits = annual_splits(dates, FIRST_TEST_YEAR, dates[-1])
    test_dates = pd.DatetimeIndex(np.concatenate([s.test_dates for s in splits]))
    log.info(
        "Test : %s → %s (%d mois)", test_dates[0].date(), test_dates[-1].date(), len(test_dates)
    )
    ret0 = load_returns(cfg, test_dates, lag=0)
    ret1 = load_returns(cfg, test_dates, lag=1)

    # Inscription des 6 essais AVANT tout entraînement.
    trials = {}
    for name in MODELS:
        for weighting in ("equal", "value"):
            tid = f"2B-{name}-{weighting}-{args.tag}"
            params = {"model": name, "weighting": weighting, "first_test_year": FIRST_TEST_YEAR,
                      "embargo_months": 1, "val_months": 24, "grid": MODELS[name][1]}  # fmt: skip
            registry.register(tid, "model", f"Walk-forward {name}, décile 10 − 1", params)
            trials[(name, weighting)] = tid

    rows, series, all_preds, all_chosen = [], {}, [], []
    coefs, imps = [], []
    test_data = data[data["date"].isin(test_dates)]
    for name in MODELS:
        preds, chosen, fitted = walk_forward(data, name, splits)
        all_chosen += chosen
        for year, m in fitted:
            if isinstance(m, RidgeModel):
                coefs.append(m.coefficients().rename(year))
            if isinstance(m, LGBModel):
                imps.append(m.importances().rename(year))
        p = preds.merge(test_data[["date", "ticker", "target_ret", "mcap"]], on=["date", "ticker"])
        all_preds.append(p.assign(model=name))
        ic_mean, ic_t = newey_west_mean(ic_series(p, "pred"))
        for weighting in ("equal", "value"):
            w = quantile_weights(p, "pred", n_bins=10, weighting=weighting)
            bt = run_backtest(w, ret0, COSTS_BPS)
            bt_lag = run_backtest(w, ret1, [20])
            row = evaluate(bt, bt_lag, ff)
            row.update({"trial_id": trials[(name, weighting)], "model": name,
                        "weighting": weighting, "ic_mean": ic_mean, "ic_t": ic_t})  # fmt: skip
            rows.append(row)
            series[(name, weighting, "gross")] = bt["gross"]
            series[(name, weighting, "net_20bps")] = bt["net_20bps"]

    # Référence (non inscrite) : la rentabilité seule, sur la même fenêtre de test.
    ref = test_data.rename(columns={"op_profitability": "pred"})
    ref_ic, ref_t = newey_west_mean(ic_series(ref, "pred"))
    for weighting in ("equal", "value"):
        bt = run_backtest(quantile_weights(ref, "pred", weighting=weighting), ret0, COSTS_BPS)
        bt_lag = run_backtest(quantile_weights(ref, "pred", weighting=weighting), ret1, [20])
        row = evaluate(bt, bt_lag, ff)
        row.update({"trial_id": "reference (non inscrite)", "model": "profitability_only",
                    "weighting": weighting, "ic_mean": ref_ic, "ic_t": ref_t})  # fmt: skip
        rows.append(row)
        series[("profitability_only", weighting, "gross")] = bt["gross"]
        series[("profitability_only", weighting, "net_20bps")] = bt["net_20bps"]

    res = pd.DataFrame(rows)
    # Sharpe dégonflé : tous les essais du registre ; variance des Sharpe : 2A + 2B.
    sr_2a = pd.read_csv(RESULTS / "phase2a" / "single_factors.csv")["sr_monthly"]
    is_trial = res["model"] != "profitability_only"
    var_sr = float(pd.concat([sr_2a, res.loc[is_trial, "sr_monthly"]]).var())
    n_trials = registry.n_trials()
    res["dsr"] = [
        deflated_sharpe(r.sr_monthly, r.months, r.skew, r.kurt, n_trials, var_sr)
        for r in res.itertuples()
    ]
    for r in res[is_trial].itertuples():
        registry.record_result(
            r.trial_id,
            {k: getattr(r, k) for k in ["ic_mean", "ic_t", "mean_annual", "sharpe",
                                         "sharpe_net_20bps", "alpha_annual", "alpha_t",
                                         "max_drawdown", "traded_mean", "dsr"]},
        )  # fmt: skip

    res.to_csv(out_dir / "models.csv", index=False)
    pd.concat(all_preds).to_parquet(out_dir / "predictions.parquet", index=False)
    pd.DataFrame(series).to_parquet(out_dir / "returns.parquet")
    pd.DataFrame(all_chosen).to_csv(out_dir / "selected_params.csv", index=False)
    pd.DataFrame(coefs).to_csv(out_dir / "ridge_coefficients.csv")
    pd.DataFrame(imps).to_csv(out_dir / "lgb_importances.csv")
    cols = ["model", "weighting", "ic_mean", "ic_t", "mean_annual", "sharpe", "sharpe_net_20bps",
            "sharpe_lag1_gross", "alpha_annual", "alpha_t", "traded_mean", "dsr"]  # fmt: skip
    log.info("Essais au registre : %d", n_trials)
    log.info("Résultats :\n%s", res[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()

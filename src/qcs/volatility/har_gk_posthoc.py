"""Phase 3B — AMENDEMENT POST-HOC (2026-12-01) : HAR enrichi de Garman-Klass.

Question : le gain des modèles appris sur HAR vient-il du *modèle* (non-linéarités,
séquences) ou de *l'information* (amplitude intrajournalière Garman-Klass, que HAR
n'utilise pas) ? On estime un HAR linéaire groupé avec les mêmes variables Garman-Klass
(log GK du jour, moyennes 5 et 22 jours), sur les mêmes fenêtres d'entraînement, avec la
correction de Duan, et on le compare sur le même échantillon.

Usage : python -m qcs.volatility.har_gk_posthoc
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from qcs.config import load_config
from qcs.volatility.evaluate import diebold_mariano, qlike
from qcs.volatility.measures import HORIZONS
from qcs.volatility.run_learners import (
    FIRST_TEST_YEAR,
    LAST_TEST_YEAR,
    OUT,
    load_table,
    paths,
    year_windows,
)

COLS = ["l_r2", "l_rv_w", "l_rv_m", "l_gk", "l_gk_w", "l_gk_m"]


def main() -> None:
    cfg = load_config()
    f, calendar = load_table(cfg)
    o = f[f["origin"]].dropna(subset=COLS)
    preds = []
    for year in range(FIRST_TEST_YEAR, LAST_TEST_YEAR + 1):
        for h in HORIZONS:
            w = year_windows(calendar, year, h)
            y = f"y_{h}"
            train = o[o["date"] <= w["train_end"]].dropna(subset=[y])
            test = o[(o["date"] >= w["test_start"]) & (o["date"] <= w["test_end"])]
            X = np.column_stack([np.ones(len(train)), train[COLS].to_numpy()])
            coef, *_ = np.linalg.lstsq(X, train[y].to_numpy(), rcond=None)
            smear = float(np.mean(np.exp(train[y].to_numpy() - X @ coef)))
            Xt = np.column_stack([np.ones(len(test)), test[COLS].to_numpy()])
            preds.append(
                test[["date", "ticker"]].assign(h=h, har_gk_duan=np.exp(Xt @ coef) * smear)
            )
    hg = pd.concat(preds)
    fc = pd.read_parquet(paths(cfg)["forecasts"])
    wide = fc.pivot_table(index=["date", "ticker", "h"], columns="model", values="f").reset_index()
    wide = wide.merge(hg, on=["date", "ticker", "h"])
    feats = f[["date", "ticker", "member", "stale", *[f"rv_{h}" for h in HORIZONS]]]
    wide = wide.merge(feats, on=["date", "ticker"])
    models = ["har_pooled_duan", "har_gk_duan", "lightgbm", "lstm", "transformer"]
    main = wide[wide["member"] & ~wide["stale"]].dropna(subset=models)
    rows = []
    for h in HORIZONS:
        m = main[main["h"] == h]
        q = {k: pd.Series(qlike(m[f"rv_{h}"], m[k]), index=m.index) for k in models}
        for k in models:
            qk = q[k].mean()
            row = {
                "h": h,
                "model": k,
                "post_hoc": True,
                "qlike": qk,
                "gain_vs_har_pct": 100 * (1 - qk / q["har_pooled_duan"].mean()),
                "gain_vs_har_gk_pct": 100 * (1 - qk / q["har_gk_duan"].mean()),
            }
            if k != "har_gk_duan":
                row["dm_t_vs_har_gk"] = diebold_mariano(q[k], q["har_gk_duan"], m["date"], h + 5)[
                    "t"
                ]
            rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "har_gk_posthoc.csv", index=False)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

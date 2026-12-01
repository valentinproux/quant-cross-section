"""Évaluation de la phase 3B (aucune dépendance à LightGBM ni à PyTorch).

Échantillon principal : origines filtrées (membres de l'indice, sans cours figés), commun
à tous les modèles. Benchmark : HAR-log groupé avec correction de Duan.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from qcs.volatility.evaluate import diebold_mariano, mse, qlike
from qcs.volatility.measures import HORIZONS

BENCH = "har_pooled_duan"
FAILURE_QLIKE = 3.0
STRESS_VOL = 0.25
FIRST_TEST_YEAR = 2013


def combination(gbm: pd.DataFrame, gbm_val: pd.DataFrame, nets: pd.DataFrame,
                nets_val: pd.DataFrame, every: int) -> pd.DataFrame:  # fmt: skip
    """Moyenne des log-prévisions HAR groupé, LightGBM, LSTM ; Duan sur la validation."""
    lstm = nets[nets["model"] == "lstm"][["date", "ticker", "h", "log_pred"]]
    test = gbm.merge(lstm, on=["date", "ticker", "h"])
    test["mean_log"] = test[["har_log", "lgb_log", "log_pred"]].mean(axis=1)
    lv = nets_val[nets_val["model"] == "lstm"][["date", "ticker", "year", "h", "log_pred"]]
    val = gbm_val.merge(lv, on=["date", "ticker", "year", "h"])
    val["mean_log"] = val[["har_log", "lgb_log", "log_pred"]].mean(axis=1)
    smear = (np.exp(val["y"] - val["mean_log"])).groupby([val["year"], val["h"]]).mean()
    train_year = FIRST_TEST_YEAR + ((test["date"].dt.year - FIRST_TEST_YEAR) // every) * every
    factor = [smear.get((ty, h), np.nan) for ty, h in zip(train_year, test["h"], strict=True)]
    return test[["date", "ticker", "h"]].assign(
        model="combination", f=np.exp(test["mean_log"]) * factor
    )


def stage_eval(cfg, p: dict, out) -> None:
    schedule = json.loads(p["schedule"].read_text())
    feats = pd.read_parquet(p["features"], columns=["date", "ticker", "member", "stale", "rv_m",
                                                    *[f"rv_{h}" for h in HORIZONS]])  # fmt: skip
    gbm = pd.read_parquet(p["gbm"])
    nets = pd.read_parquet(p["nets"])
    long = pd.concat(
        [
            gbm[["date", "ticker", "h", "lgb"]]
            .rename(columns={"lgb": "f"})
            .assign(model="lightgbm"),
            gbm[["date", "ticker", "h", BENCH]].rename(columns={BENCH: "f"}).assign(model=BENCH),
            nets[["date", "ticker", "h", "model", "f"]],
            combination(
                gbm,
                pd.read_parquet(p["gbm_val"]),
                nets,
                pd.read_parquet(p["nets_val"]),
                schedule["every"],
            ),  # fmt: skip
        ],
        ignore_index=True,
    )
    a3 = pd.read_parquet(cfg.paths.processed / "vol_forecasts_3a.parquet")
    a3 = a3[a3["model"].isin(["naive", "har_stock_duan", "gjr", "garch"])]
    long = pd.concat([long, a3], ignore_index=True)

    wide = long.pivot_table(
        index=["date", "ticker", "h"], columns="model", values="f"
    ).reset_index()
    wide = wide.merge(feats, on=["date", "ticker"])
    # Annexe : effet du filtre sur les benchmarks de 3A (attente n° 5).
    annex = []
    for h in HORIZONS:
        w = wide[(wide["h"] == h) & wide["member"]].dropna(
            subset=["garch", "gjr", "har_stock_duan"]
        )
        for label, sub in (("non filtré", w), ("filtré", w[~w["stale"]])):
            for mod in ["garch", "gjr", "har_stock_duan"]:
                q = pd.Series(qlike(sub[f"rv_{h}"], sub[mod]), index=sub.index)
                ty = q.groupby([sub["ticker"], sub["date"].dt.year]).mean()
                annex.append({"h": h, "sample": label, "model": mod, "qlike": q.mean(),
                              "n_failures": int((ty > FAILURE_QLIKE).sum())})  # fmt: skip
    pd.DataFrame(annex).to_csv(out / "filter_annex.csv", index=False)

    models = [
        "naive",
        "gjr",
        "har_stock_duan",
        BENCH,
        "lightgbm",
        "lstm",
        "transformer",
        "combination",
    ]
    main = wide[wide["member"] & ~wide["stale"]].dropna(subset=models)
    monthly = pd.read_parquet(
        cfg.paths.processed / "panel_monthly.parquet", columns=["date", "ticker", "size"]
    )
    monthly = monthly.dropna().sort_values("date").rename(columns={"date": "m_date"})
    # Même précision temporelle des deux côtés de la jointure.
    monthly["m_date"] = monthly["m_date"].astype("datetime64[ns]")
    main = main.assign(date=main["date"].astype("datetime64[ns]"))
    main = pd.merge_asof(main.sort_values("date"), monthly, left_on="date", right_on="m_date",
                         by="ticker", direction="backward")  # fmt: skip
    main["size_tercile"] = main.groupby("date")["size"].transform(
        lambda s: pd.qcut(s.rank(method="first"), 3, labels=["petites", "moyennes", "grandes"])
    )
    spy = pd.read_parquet(
        cfg.paths.interim / "prices" / "daily.parquet", columns=["ticker", "date", "ret"]
    )
    spy = spy[spy["ticker"] == "SPY"].set_index("date")["ret"]
    spy_vol = np.sqrt((spy**2).rolling(22).mean() * 252)
    main["regime"] = np.where(main["date"].map(spy_vol) > STRESS_VOL, "stress", "calme")

    loss_rows, dm_rows, reg_rows, size_rows = [], [], [], []
    for h in HORIZONS:
        w = main[main["h"] == h]
        rv = w[f"rv_{h}"]
        q = {m: pd.Series(qlike(rv, w[m]), index=w.index) for m in models}
        se = {m: pd.Series(mse(rv, w[m]), index=w.index) for m in models}

        def gain(m, idx=None, q=q):
            qm, qb = (q[m], q[BENCH]) if idx is None else (q[m][idx], q[BENCH][idx])
            return 100 * (1 - qm.mean() / qb.mean())

        for m in models:
            ty = q[m].groupby([w["ticker"], w["date"].dt.year]).mean()
            loss_rows.append(
                {
                    "h": h,
                    "model": m,
                    "n": len(w),
                    "qlike": q[m].mean(),
                    "mse": se[m].mean(),
                    "qlike_median_ticker_year": ty.median(),
                    "n_failures": int((ty > FAILURE_QLIKE).sum()),
                    "gain_vs_bench_pct": gain(m),
                }
            )
            if m != BENCH:
                for name, L in (("qlike", q), ("mse", se)):
                    res = diebold_mariano(L[m], L[BENCH], w["date"], lags=h + 5)
                    dm_rows.append({"h": h, "model": m, "loss": name, **res})
            for reg, g in w.groupby("regime"):
                row = {"h": h, "model": m, "regime": reg, "qlike": q[m][g.index].mean()}
                reg_rows.append({**row, "gain_vs_bench_pct": gain(m, g.index)})
            for sz, g in w.groupby("size_tercile", observed=True):
                row = {"h": h, "model": m, "size": sz, "qlike": q[m][g.index].mean()}
                size_rows.append({**row, "gain_vs_bench_pct": gain(m, g.index)})
    pd.DataFrame(loss_rows).to_csv(out / "losses.csv", index=False)
    pd.DataFrame(dm_rows).to_csv(out / "diebold_mariano.csv", index=False)
    pd.DataFrame(reg_rows).to_csv(out / "by_regime.csv", index=False)
    pd.DataFrame(size_rows).to_csv(out / "by_size.csv", index=False)
    long.to_parquet(p["forecasts"], index=False)

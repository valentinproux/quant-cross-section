"""Variables point-in-time pour les modèles ML/DL de volatilité (phase 3B).

Toutes les variables d'une ligne (t, action) sont connues à la clôture de t. Les cibles
(log RV_h) portent sur les séances t+1 … t+h. Voir la pré-inscription de 3B (journal).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from qcs.volatility.measures import HORIZONS, log_var

STALE_WINDOW = 63
STALE_MAX_SHARE = 0.20  # > 20 % de rendements nuls sur 63 séances : cours figés

TABULAR = [
    "l_r2", "l_rv_w", "l_rv_m", "l_gk", "l_gk_w", "l_gk_m",
    "ret", "ret_5", "ret_22", "ret_neg", "l_dvol_rel",
    "spy_l_r2", "spy_l_rv_w", "spy_l_rv_m", "spy_ret",
    "l_vix", "vix_chg_5", "l_size", "days_since_filing",
]  # fmt: skip
# Variables quotidiennes des séquences (LSTM, transformer) et variables statiques.
SEQUENCE = ["l_r2", "l_gk", "ret", "ret_neg", "l_dvol_rel", "spy_l_r2"]
STATIC = ["l_size", "l_vix"]
TARGETS = [f"y_{h}" for h in HORIZONS]


def _roll(g, col, n, fn="mean"):
    return g[col].transform(lambda s: getattr(s.rolling(n, min_periods=n), fn)())


def build_features(
    m: pd.DataFrame,
    volume: pd.DataFrame,
    vix: pd.DataFrame,
    monthly_size: pd.DataFrame,
    filings: pd.DataFrame,
    ticker_cik: pd.DataFrame,
) -> pd.DataFrame:
    """m : sortie de measures.add_measures (actions + SPY) ; volume : ticker, date,
    dollar_volume ; vix : date, close ; monthly_size : date, ticker, size ;
    filings : cik, available (dates de disponibilité des 10-K/10-Q) ;
    ticker_cik : date, ticker, cik (panel quotidien)."""
    d = m.merge(volume, on=["ticker", "date"], how="left").sort_values(["ticker", "date"])
    g = d.groupby("ticker", sort=False)
    d["gk_w"] = _roll(g, "gk", 5)
    d["gk_m"] = _roll(g, "gk", 22)
    d["l_r2"], d["l_rv_w"], d["l_rv_m"] = log_var(d["r2"]), log_var(d["rv_w"]), log_var(d["rv_m"])
    d["l_gk"], d["l_gk_w"], d["l_gk_m"] = log_var(d["gk"]), log_var(d["gk_w"]), log_var(d["gk_m"])
    lr = np.log1p(d["ret"])
    d["ret_5"] = np.expm1(
        lr.groupby(d["ticker"]).transform(lambda s: s.rolling(5, min_periods=5).sum())
    )
    d["ret_22"] = np.expm1(
        lr.groupby(d["ticker"]).transform(lambda s: s.rolling(22, min_periods=22).sum())
    )
    d["ret_neg"] = d["ret"].clip(upper=0)
    dv = np.log(d["dollar_volume"].where(d["dollar_volume"] > 0))
    d["l_dvol_rel"] = dv - dv.groupby(d["ticker"]).transform(
        lambda s: s.rolling(63, min_periods=20).mean()
    )
    zero = (d["ret"] == 0).astype(float)
    d["stale_share"] = zero.groupby(d["ticker"]).transform(
        lambda s: s.rolling(STALE_WINDOW, min_periods=STALE_WINDOW).mean()
    )
    for h in HORIZONS:
        d[f"y_{h}"] = np.where(d[f"rv_{h}"].notna(), log_var(d[f"rv_{h}"]), np.nan)

    spy = d[d["ticker"] == "SPY"].set_index("date")
    for c in ["l_r2", "l_rv_w", "l_rv_m"]:
        d[f"spy_{c}"] = d["date"].map(spy[c])
    d["spy_ret"] = d["date"].map(spy["ret"])
    v = vix.set_index("date")["close"]
    d["l_vix"] = d["date"].map(np.log(v))
    d["vix_chg_5"] = d["date"].map(np.log(v) - np.log(v).shift(5))
    d = d[d["ticker"] != "SPY"]

    # Les jointures par date exigent la même précision temporelle (nanosecondes) partout.
    ns = "datetime64[ns]"
    d["date"] = d["date"].astype(ns)

    # Taille : dernière fin de mois ≤ t.
    ms = (
        monthly_size.dropna()
        .sort_values("date")
        .rename(columns={"date": "m_date", "size": "l_size"})
    )
    ms["m_date"] = ms["m_date"].astype(ns)
    d = pd.merge_asof(d.sort_values("date"), ms, left_on="date", right_on="m_date", by="ticker",
                      direction="backward").drop(columns="m_date")  # fmt: skip

    # Séances depuis le dernier dépôt 10-K/10-Q disponible (CIK en vigueur à t).
    d = d.merge(ticker_cik.astype({"date": ns}), on=["date", "ticker"], how="left")
    f = filings.dropna().sort_values("available").rename(columns={"available": "last_filing"})
    f["cik"] = f["cik"].astype("int64")
    f["last_filing"] = f["last_filing"].astype(ns)
    has = d["cik"].notna()
    x = d[has].assign(cik=d.loc[has, "cik"].astype("int64")).sort_values("date")
    x = pd.merge_asof(x, f, left_on="date", right_on="last_filing", by="cik", direction="backward")
    d = pd.concat([x, d[~has]], ignore_index=True)
    d["days_since_filing"] = (d["date"] - d["last_filing"]).dt.days
    return d.sort_values(["ticker", "date"]).reset_index(drop=True)


def is_stale(df: pd.DataFrame) -> pd.Series:
    """Origine exclue : plus de 20 % de rendements nuls sur les 63 séances jusqu'à t."""
    return df["stale_share"] > STALE_MAX_SHARE

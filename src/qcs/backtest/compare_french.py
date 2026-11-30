"""Phase 2A : première mesure du biais de survie, contre les portefeuilles French « Big ».

Usage :
    python -m qcs.backtest.compare_french

Idée : French publie des portefeuilles taille × caractéristique (2 × 3) construits sur
l'univers complet CRSP, radiations comprises. Leur jambe « Big » (au-dessus de la médiane
NYSE) est proche de notre univers S&P 500. On construit nos facteurs à la French (30 % du
haut − 30 % du bas, pondération par la capitalisation) et on compare.

Ce que l'écart mesure, honnêtement : le biais de survie, mais aussi
- les différences de construction (French : rééquilibrage annuel en juin, comptes de
  l'exercice précédent ; nous : mensuel, dernière information disponible) ;
- les différences d'univers (le « Big » de French dépasse le S&P 500).
On ne peut pas séparer ces effets avec cette seule comparaison : c'est un ordre de grandeur.

Ce n'est pas une recherche de stratégie : ces calculs ne sont pas inscrits au registre.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from qcs.backtest.engine import quantile_weights, run_backtest
from qcs.backtest.metrics import newey_west_mean
from qcs.backtest.run_single_factors import RESULTS, load_returns
from qcs.config import load_config
from qcs.data.french import FrenchClient, parse_french_csv
from qcs.features.preprocess import LITERATURE_SIGNS, cross_sectional_rank, signed

log = logging.getLogger(__name__)

# feature : (fichier French, jambe longue, jambe courte)
PAIRS = {
    "book_to_market": ("6_Portfolios_2x3_CSV.zip", "big_hibm", "big_lobm"),
    "op_profitability": ("6_Portfolios_ME_OP_2x3_CSV.zip", "big_hiop", "big_loop"),
    "asset_growth": ("6_Portfolios_ME_INV_2x3_CSV.zip", "big_loinv", "big_hiinv"),
    "momentum_12_1": ("6_Portfolios_ME_Prior_12_2_CSV.zip", "big_hiprior", "big_loprior"),
}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config()
    panel = pd.read_parquet(cfg.paths.processed / "panel_monthly.parquet")
    panel = panel[panel["date"] >= pd.Timestamp(cfg.period.evaluation_start)].reset_index(drop=True)
    formation = pd.DatetimeIndex(sorted(panel["date"].unique()))
    ret0 = load_returns(cfg, formation, lag=0)

    features = list(PAIRS)
    signals = signed(
        cross_sectional_rank(panel, features), {f: LITERATURE_SIGNS[f] for f in features}
    )
    signals = signals.merge(
        panel[["date", "ticker"]].assign(mcap=np.exp(panel["size"])), on=["date", "ticker"]
    )
    client = FrenchClient(cfg.paths.raw / "french")

    rows = []
    for feat, (fname, long_leg, short_leg) in PAIRS.items():
        w = quantile_weights(
            signals, feat, n_bins=10, weighting="value", long_bins=(7, 8, 9), short_bins=(0, 1, 2)
        )
        ours = run_backtest(w, ret0)["gross"]
        ff = parse_french_csv(client.text(fname), "monthly")
        ff_ls = (ff[long_leg] - ff[short_leg]).set_axis(ff["date"].dt.to_period("M"))
        # Notre rendement daté t porte sur le mois t+1.
        theirs = pd.Series(
            ff_ls.reindex(ours.index.to_period("M") + 1).to_numpy(), index=ours.index
        )
        j = pd.DataFrame({"ours": ours, "french_big": theirs}).dropna()
        diff = j["ours"] - j["french_big"]
        d_mean, d_t = newey_west_mean(diff)
        rows.append(
            {
                "feature": feat,
                "months": len(j),
                "ours_mean_annual": j["ours"].mean() * 12,
                "french_big_mean_annual": j["french_big"].mean() * 12,
                "diff_mean_annual": d_mean * 12,
                "diff_t": d_t,
                "correlation": j["ours"].corr(j["french_big"]),
            }
        )
    res = pd.DataFrame(rows)
    out = RESULTS / "phase2a"
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "french_comparison.csv", index=False)
    log.info(
        "Nos facteurs (30/30, pondérés) vs French Big :\n%s", res.round(3).to_string(index=False)
    )


if __name__ == "__main__":
    main()

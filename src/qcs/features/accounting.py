"""Features comptables, à partir de ce que l'on savait à la date de formation.

Entrée : `known`, la sortie de `known_periods(facts, t)` : pour chaque (cik, concept,
période), la version retenue parmi les dépôts disponibles à t (voir qcs.data.fundamentals).

Définitions (Fama-French 2015 pour la rentabilité et l'investissement, Sloan 1996 en
version flux de trésorerie pour les accruals) :
- book_equity_latest : capitaux propres du bilan le plus récent connu (10-K ou 10-Q) ;
- op_profitability   : (CA − coût des ventes − SG&A − intérêts) / capitaux propres, sur le
                       dernier exercice complet connu E. Exige le CA et le coût des ventes
                       (SG&A et intérêts absents comptent pour zéro). À défaut :
                       (résultat opérationnel − intérêts) / capitaux propres, le résultat
                       opérationnel déduisant déjà tous les coûts d'exploitation. Sans
                       coût des ventes ni résultat opérationnel : manquant. Exiger le coût
                       des ventes évite un faux ratio quand le coût principal porte une
                       étiquette sectorielle (cas Exxon : CA − SG&A − intérêts ≈ CA) ;
- asset_growth       : actif fin E / actif fin E−1 − 1 ;
- accruals           : (bénéfice net − flux de trésorerie opérationnel) / actif moyen (E, E−1).

Un ratio dont le dénominateur est nul ou négatif est manquant.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from qcs.data.fundamentals import ANNUAL_MAX_DAYS, ANNUAL_MIN_DAYS, _pick

COSTS = ["cost_of_revenue", "sga", "interest_expense"]
# Nombre d'actions : valeurs fictives (filiales à 100 ou 1 000 actions, zéros) et erreurs
# d'unité (×1 000, ×1 000 000) mesurées dans les données XBRL le 2026-11-30.
MIN_SHARES = 1e5
SHARES_MAX_RATIO = 10.0
SHARES_HISTORY = 4
# Bilan de l'exercice précédent : entre 350 et 380 jours avant la fin de l'exercice E.
PREV_FY_MIN = pd.Timedelta(days=ANNUAL_MIN_DAYS)
PREV_FY_MAX = pd.Timedelta(days=ANNUAL_MAX_DAYS)

FEATURE_COLUMNS = [
    "acct_last_available",
    "book_equity_latest",
    "shares_outstanding",
    "fy_end",
    "op_profitability",
    "asset_growth",
    "accruals",
]


def known_periods(facts: pd.DataFrame, date: pd.Timestamp) -> pd.DataFrame:
    """Une version par (cik, concept, période), connue à `date` : stocks (toutes dates de
    bilan) et flux en exercices complets uniquement."""
    known = facts[facts["available"] <= date]
    is_flow = known["start"].notna()
    annual = known["duration_days"].between(ANNUAL_MIN_DAYS, ANNUAL_MAX_DAYS)
    return _pick(known[~is_flow | annual])


def _safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    return num / den.where(den > 0)


def clean_shares(shares: pd.DataFrame) -> pd.Series:
    """Dernier nombre d'actions *plausible* par cik, à partir des valeurs connues.

    Rejette les valeurs < MIN_SHARES, puis celles qui s'écartent d'un facteur > 10 de la
    médiane des SHARES_HISTORY dernières valeurs déclarées (valeur testée comprise).
    La référence inclut les valeurs rejetées : une erreur isolée est écartée, et si les
    *premières* valeurs d'une entreprise sont fausses (Sempra : 2,46e14 actions en 2009),
    les bonnes valeurs reprennent le dessus dès qu'elles sont majoritaires. Une référence
    construite sur les seules valeurs acceptées resterait bloquée sur l'erreur initiale.
    N'utilise que des valeurs connues : pas de fuite.
    """
    out = {}
    for cik, g in shares.sort_values(
        ["end", "available"] if "available" in shares else "end"
    ).groupby("cik"):
        raw: list[float] = []
        last_ok = None
        for v in g["val"]:
            if not np.isfinite(v) or v < MIN_SHARES:
                continue
            raw.append(float(v))
            ref = float(np.median(raw[-SHARES_HISTORY:]))
            if ref / SHARES_MAX_RATIO <= v <= ref * SHARES_MAX_RATIO:
                last_ok = float(v)
        if last_ok is not None:
            out[cik] = last_ok
    return pd.Series(out, dtype="float64")


def accounting_features(known: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par cik, colonnes FEATURE_COLUMNS."""
    inst = known[known["start"].isna()]
    flows = known[known["start"].notna()]

    def latest(concept: str) -> pd.Series:
        x = inst[inst["concept"] == concept].sort_values("end")
        return x.drop_duplicates("cik", keep="last").set_index("cik")["val"]

    # Garde-fou : date de disponibilité la plus tardive parmi les chiffres connus de
    # l'entreprise. Doit toujours être ≤ date de formation (contrôlé ligne par ligne).
    if "available" in known.columns:
        last_available = known.groupby("cik")["available"].max()
    else:  # tables simplifiées (tests)
        last_available = pd.Series(pd.NaT, index=known["cik"].unique(), dtype="datetime64[ns]")
    out = pd.DataFrame(
        {
            "acct_last_available": last_available,
            "book_equity_latest": latest("book_equity"),
            "shares_outstanding": clean_shares(inst[inst["concept"] == "shares_outstanding"]),
        }
    )

    if flows.empty:
        for c in FEATURE_COLUMNS[3:]:
            out[c] = np.nan
        return out[FEATURE_COLUMNS]

    fl = flows.pivot_table(index=["cik", "end"], columns="concept", values="val", aggfunc="first")
    for c in ["revenue", "net_income", "operating_cash_flow", "operating_income", *COSTS]:
        if c not in fl.columns:
            fl[c] = np.nan
    fl = fl.reset_index()
    # Dernier exercice complet connu : le plus récent qui a un CA ou un bénéfice.
    fl = fl[fl["revenue"].notna() | fl["net_income"].notna()]
    fy = fl.sort_values("end").drop_duplicates("cik", keep="last").rename(columns={"end": "fy_end"})

    bal = inst[inst["concept"].isin(["book_equity", "total_assets"])].pivot_table(
        index=["cik", "end"], columns="concept", values="val", aggfunc="first"
    )
    for c in ["book_equity", "total_assets"]:
        if c not in bal.columns:
            bal[c] = np.nan
    bal = bal.reset_index()

    # Bilan à la fin de l'exercice E (même date exacte).
    fy = fy.merge(
        bal.rename(columns={"end": "fy_end", "book_equity": "be_fy", "total_assets": "ta_fy"}),
        on=["cik", "fy_end"],
        how="left",
    )
    # Bilan de l'exercice précédent : le plus récent entre E−380 j et E−350 j.
    prev = fy[["cik", "fy_end"]].merge(bal[["cik", "end", "total_assets"]], on="cik")
    gap = prev["fy_end"] - prev["end"]
    prev = prev[(gap >= PREV_FY_MIN) & (gap <= PREV_FY_MAX) & prev["total_assets"].notna()]
    prev = prev.sort_values("end").drop_duplicates("cik", keep="last")
    fy = fy.merge(
        prev[["cik", "total_assets"]].rename(columns={"total_assets": "ta_prev"}),
        on="cik",
        how="left",
    )

    costs = fy[COSTS]
    detailed = fy["revenue"] - costs.fillna(0).sum(axis=1)
    detailed = detailed.where(fy["revenue"].notna() & fy["cost_of_revenue"].notna())
    fallback = fy["operating_income"] - fy["interest_expense"].fillna(0)
    op_num = detailed.fillna(fallback)
    fy["op_profitability"] = _safe_div(op_num, fy["be_fy"])
    fy["asset_growth"] = _safe_div(fy["ta_fy"], fy["ta_prev"]) - 1
    fy["accruals"] = _safe_div(
        fy["net_income"] - fy["operating_cash_flow"], (fy["ta_fy"] + fy["ta_prev"]) / 2
    )
    fy = fy.set_index("cik")[["fy_end", "op_profitability", "asset_growth", "accruals"]]
    return out.join(fy, how="outer")[FEATURE_COLUMNS]

"""Fondamentaux SEC XBRL en point-in-time.

Principe : on garde **toutes les versions** de chaque chiffre (une ligne par dépôt), et
on ne choisit qu'au moment de la question « que savait-on à la date t ? ».

Pourquoi : une entreprise déclare le même chiffre dans plusieurs dépôts (comparatifs des
années suivantes) et peut le corriger (10-K/A, retraitement). Exemple réel : le bénéfice
2008 d'Apple vaut 4,834 Md$ dans le 10-K du 2009-10-27, puis 6,119 Md$ dans le 10-K/A du
2010-01-25. Une base « dernière valeur » (API `frames`) afficherait 6,119 Md$ pour 2008,
un chiffre que personne ne connaissait en novembre 2009 : c'est une fuite.

Règles :
- **disponibilité** = séance de bourse *suivant* la date de dépôt (`filed`). Un dépôt
  accepté après la clôture n'est exploitable que le lendemain ; prendre toujours le
  lendemain est simple et prudent ;
- **période** identifiée par `start`/`end` uniquement. Le champ `fy` de la SEC désigne
  l'exercice du *dépôt*, pas celui du chiffre (la même valeur 2019 apparaît avec fy=2019,
  2020 et 2021) ;
- **étiquettes de repli** : parmi les versions disponibles d'une période, on prend
  l'étiquette la plus prioritaire (configs/xbrl_concepts.yaml), puis le dépôt le plus récent.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import yaml

# Formulaires retenus : rapports périodiques et leurs amendements. Les autres (S-4,
# 8-K…) peuvent contenir des chiffres pro forma qui ne sont pas les comptes publiés.
PERIODIC_FORMS = frozenset({"10-K", "10-Q", "10-KT", "10-QT", "20-F", "40-F"})

# Exercice complet : entre 350 et 380 jours (exercices de 52/53 semaines inclus).
ANNUAL_MIN_DAYS, ANNUAL_MAX_DAYS = 350, 380

LONG_COLUMNS = [
    "cik", "concept", "tag", "priority", "unit", "start", "end", "duration_days",
    "val", "accn", "form", "filed", "available",
]  # fmt: skip


@dataclass(frozen=True)
class Concept:
    name: str
    kind: Literal["instant", "duration"]
    unit: str
    tags: tuple[str, ...]


def load_concepts(path: Path) -> list[Concept]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))["concepts"]
    out = []
    for name, spec in raw.items():
        if spec["kind"] not in ("instant", "duration"):
            raise ValueError(f"{name} : kind doit être instant ou duration")
        for tag in spec["tags"]:
            if ":" not in tag:
                raise ValueError(f"{name} : étiquette sans taxonomie : {tag}")
        out.append(Concept(name, spec["kind"], spec["unit"], tuple(spec["tags"])))
    return out


# ---------------------------------------------------------------------- extraction


def extract_facts(
    companyfacts: dict[str, Any], cik: int, concepts: Iterable[Concept]
) -> pd.DataFrame:
    """Table longue : une ligne par (concept, étiquette, période, dépôt). Rien n'est dédoublonné
    entre dépôts : chaque version est une information datée.
    """
    facts = companyfacts.get("facts", {})
    frames = []
    for concept in concepts:
        for priority, tag in enumerate(concept.tags):
            taxonomy, name = tag.split(":", 1)
            entries = facts.get(taxonomy, {}).get(name, {}).get("units", {}).get(concept.unit)
            if not entries:
                continue
            df = pd.DataFrame(entries)
            if "start" not in df.columns:
                df["start"] = None
            df = df[df["form"].str.removesuffix("/A").isin(PERIODIC_FORMS)]
            if df.empty:
                continue
            frames.append(
                df.assign(
                    cik=cik, concept=concept.name, tag=tag, priority=priority, unit=concept.unit
                )
            )
    if not frames:
        return pd.DataFrame(columns=[c for c in LONG_COLUMNS if c != "available"])

    out = pd.concat(frames, ignore_index=True)
    out["start"] = pd.to_datetime(out["start"])
    out["end"] = pd.to_datetime(out["end"])
    out["filed"] = pd.to_datetime(out["filed"])
    kinds = {c.name: c.kind for c in concepts}
    is_duration = out["concept"].map(kinds) == "duration"
    # Un flux sans date de début ou un stock avec date de début : incohérent, écarté.
    out = out[is_duration == out["start"].notna()]
    out["duration_days"] = (out["end"] - out["start"]).dt.days
    out["val"] = out["val"].astype("float64")
    # Doublons stricts (même dépôt, même période, même étiquette) : un seul exemplaire.
    out = out.drop_duplicates(["concept", "tag", "start", "end", "accn", "val"])
    return out[[c for c in LONG_COLUMNS if c != "available"]].reset_index(drop=True)


def available_dates(filed: pd.Series, calendar: pd.DatetimeIndex) -> pd.Series:
    """Séance de bourse strictement postérieure à la date de dépôt.

    Au-delà du calendrier connu : jour ouvré suivant (approximation sans conséquence pour
    l'historique).
    """
    cal = np.asarray(calendar.sort_values(), dtype="datetime64[ns]")
    f = filed.to_numpy(dtype="datetime64[ns]")
    idx = np.searchsorted(cal, f, side="right")
    inside = idx < len(cal)
    out = np.empty(len(f), dtype="datetime64[ns]")
    out[inside] = cal[idx[inside]]
    out[~inside] = (filed[~inside] + pd.offsets.BDay(1)).to_numpy(dtype="datetime64[ns]")
    return pd.Series(out, index=filed.index)


# ---------------------------------------------------------------------- point-in-time


def _pick(versions: pd.DataFrame) -> pd.DataFrame:
    """Pour chaque (cik, concept, période) : étiquette la plus prioritaire, puis dépôt le plus
    récent. Une ligne par période en sortie."""
    v = versions.sort_values(
        ["priority", "available", "filed", "accn"], ascending=[True, False, False, False]
    )
    return v.drop_duplicates(["cik", "concept", "start", "end"], keep="first")


def as_of(
    facts: pd.DataFrame,
    date: pd.Timestamp | str,
    *,
    annual_only: bool = True,
) -> pd.DataFrame:
    """Ce que l'on savait le jour `date` : pour chaque (cik, concept), la valeur de la
    période la plus récente, dans sa version la plus récente disponible à `date`.

    - stocks (instant) : dernière date de bilan connue (10-K ou 10-Q) ;
    - flux (duration) : dernier exercice complet connu si `annual_only` (défaut),
      sinon toute durée (à n'utiliser qu'en connaissance de cause : trimestres et cumuls
      depuis le début d'exercice sont mélangés).

    Colonnes : cik, concept, val, start, end, tag, form, filed, available.
    """
    ts = pd.Timestamp(date)
    known = facts[facts["available"] <= ts]
    if annual_only:
        is_flow = known["start"].notna()
        annual = known["duration_days"].between(ANNUAL_MIN_DAYS, ANNUAL_MAX_DAYS)
        known = known[~is_flow | annual]
    picked = _pick(known)
    latest = picked.sort_values("end").drop_duplicates(["cik", "concept"], keep="last")
    cols = ["cik", "concept", "val", "start", "end", "tag", "form", "filed", "available"]
    return latest[cols].sort_values(["cik", "concept"]).reset_index(drop=True)


def value_as_of(
    facts: pd.DataFrame,
    ciks: int | Iterable[int],
    concept: str,
    date: pd.Timestamp | str,
    *,
    annual_only: bool = True,
) -> float | None:
    """Valeur d'un concept pour une entreprise à une date. `ciks` peut être une suite de CIK
    (succession) : on cherche dans l'union de leurs dépôts, tous publics."""
    ciks = [ciks] if isinstance(ciks, int) else list(ciks)
    sub = facts[(facts["cik"].isin(ciks)) & (facts["concept"] == concept)]
    if sub.empty:
        return None
    res = as_of(sub.assign(cik=0), date, annual_only=annual_only)
    return None if res.empty else float(res["val"].iloc[0])


# ---------------------------------------------------------------------- mesures


def restatement_stats(facts: pd.DataFrame) -> pd.DataFrame:
    """Ampleur des révisions : pour chaque concept, part des périodes dont la valeur a changé
    d'un dépôt à l'autre (même étiquette), et taille médiane du changement."""
    g = facts.groupby(["cik", "concept", "tag", "start", "end"], dropna=False)["val"]
    per_period = pd.DataFrame(
        {
            "n_versions": g.size(),
            "n_values": g.nunique(),
            "first": g.first(),
            "vmin": g.min(),
            "vmax": g.max(),
        }
    ).reset_index()
    per_period["revised"] = per_period["n_values"] > 1
    scale = per_period[["vmin", "vmax"]].abs().max(axis=1).replace(0, np.nan)
    per_period["rel_change"] = (per_period["vmax"] - per_period["vmin"]) / scale
    rows = []
    for concept, p in per_period.groupby("concept"):
        rev = p[p["revised"]]
        rows.append(
            {
                "concept": concept,
                "periods": len(p),
                "periods_multi_versions": int((p["n_versions"] > 1).sum()),
                "revised_share": round(float(p["revised"].mean()), 4),
                "revised_over_1pct_share": round(float((p["rel_change"] > 0.01).mean()), 4),
                "median_rel_change_if_revised": round(float(rev["rel_change"].median()), 4)
                if len(rev)
                else 0.0,
            }
        )
    return pd.DataFrame(rows)

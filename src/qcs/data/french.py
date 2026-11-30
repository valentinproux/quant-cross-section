"""Facteurs Fama-French et momentum (Kenneth French Data Library).

Format des fichiers (zip contenant un CSV) :
    <texte libre de plusieurs lignes, dont « created using the 202609 CRSP database »>
    ,Mkt-RF,SMB,HML,RMW,CMA,RF          ← ligne d'en-tête (commence par une virgule)
    19630701,   -0.67,    0.00, ...      ← données en POURCENTAGE
    ...
    <ligne vide>
     Annual Factors: January-December    ← (fichiers mensuels) 2e section, ignorée
    ...

Choix de lecture :
- on ne garde que la **première** section (mensuelle ou quotidienne), pour ne jamais
  mélanger des rendements annuels à des rendements mensuels ;
- pourcentages → décimales (-0.67 → -0.0067) ;
- valeurs manquantes codées -99.99 ou -999 → NaN ;
- dates : AAAAMMJJ → date de séance ; AAAAMM → **dernier jour calendaire du mois**.

Les fichiers sont recalculés à chaque mise à jour de CRSP : l'historique change
légèrement d'une version à l'autre. On garde donc la version (« vintage ») de chaque
téléchargement, et le zip brut dans un snapshot daté.
"""

from __future__ import annotations

import csv
import io
import re
import time
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import requests

from qcs.data.http import HttpError, RateLimiter, RetryPolicy, SnapshotCache, fetch

BASE_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp"
USER_AGENT = "Mozilla/5.0 (compatible; research-script)"

FILES: dict[str, tuple[str, Literal["daily", "monthly"]]] = {
    "ff5_daily": ("F-F_Research_Data_5_Factors_2x3_daily_CSV.zip", "daily"),
    "ff5_monthly": ("F-F_Research_Data_5_Factors_2x3_CSV.zip", "monthly"),
    "mom_daily": ("F-F_Momentum_Factor_daily_CSV.zip", "daily"),
    "mom_monthly": ("F-F_Momentum_Factor_CSV.zip", "monthly"),
}

MISSING_CODES = (-99.99, -999.0)
_HEADER_RE = re.compile(r"^\s*,")
_ROW_RE = re.compile(r"^\s*(\d{6}|\d{8})\s*,")
_VINTAGE_RE = re.compile(r"(\d{6})\s+CRSP database")


def _column_name(raw: str) -> str:
    """« Mkt-RF » → « mkt_rf », « Mom   » → « mom »."""
    return raw.strip().lower().replace("-", "_").replace(" ", "_")


def crsp_vintage(text: str) -> str | None:
    """Version de la base CRSP utilisée (« 202609 »), lue dans l'en-tête du fichier."""
    m = _VINTAGE_RE.search(text)
    return m.group(1) if m else None


def parse_french_csv(text: str, frequency: Literal["daily", "monthly"]) -> pd.DataFrame:
    """Première section de données d'un CSV French → DataFrame (date + facteurs en décimales)."""
    lines = text.splitlines()
    try:
        header_idx = next(i for i, line in enumerate(lines) if _HEADER_RE.match(line))
    except StopIteration:
        raise ValueError(
            "Ligne d'en-tête introuvable (elle doit commencer par une virgule)"
        ) from None
    columns = [_column_name(c) for c in next(csv.reader([lines[header_idx]]))[1:]]

    rows = []
    for line in lines[header_idx + 1 :]:
        if not _ROW_RE.match(line):
            if rows:
                break  # fin de la première section
            continue
        rows.append([c.strip() for c in next(csv.reader([line]))])
    if not rows:
        raise ValueError("Aucune ligne de données")

    raw_dates = [r[0] for r in rows]
    expected_len = 8 if frequency == "daily" else 6
    if any(len(d) != expected_len for d in raw_dates):
        raise ValueError(f"Dates au format inattendu pour une fréquence {frequency}")
    if frequency == "daily":
        dates = pd.to_datetime(raw_dates, format="%Y%m%d")
    else:
        dates = pd.PeriodIndex(raw_dates, freq="M").to_timestamp(how="end").normalize()

    values = np.array([[float(v) for v in r[1:]] for r in rows])
    values[np.isin(values, MISSING_CODES)] = np.nan
    df = pd.DataFrame(values / 100.0, columns=columns)
    df.insert(0, "date", dates)
    if df["date"].duplicated().any():
        raise ValueError("Dates dupliquées")
    return df.sort_values("date").reset_index(drop=True)


def precise_daily_rf(daily: pd.DataFrame, monthly: pd.DataFrame) -> pd.Series:
    """Taux sans risque quotidien recalculé à partir du taux mensuel publié.

    Le RF quotidien de French est arrondi à 0,01 % : il ne prend que les valeurs 0,00 %,
    0,01 % ou 0,02 % par jour, soit jusqu'à 20 % d'erreur sur le mois (mesuré en 2019 et
    2025). On répartit le RF mensuel uniformément sur les séances du mois :
        rf_jour = (1 + rf_mois) ** (1 / nb_séances_du_mois) - 1

    Pas de fuite : le RF mensuel est le rendement d'un bon du Trésor à 1 mois acheté en
    début de mois, donc connu dès le premier jour du mois.
    """
    month = daily["date"].dt.to_period("M")
    rf_m = monthly.set_index(monthly["date"].dt.to_period("M"))["rf"]
    n_days = month.map(month.value_counts())
    return (1 + month.map(rf_m)) ** (1 / n_days) - 1


def read_zip_csv(content: bytes) -> str:
    """Texte de l'unique CSV contenu dans le zip."""
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        names = [n for n in z.namelist() if n.lower().endswith(".csv")]
        if len(names) != 1:
            raise ValueError(f"Un seul CSV attendu dans le zip, trouvé : {names}")
        return z.read(names[0]).decode("latin-1")


class FrenchClient:
    def __init__(
        self,
        cache_dir: Path,
        *,
        pinned_snapshot: str | None = None,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.cache = SnapshotCache(cache_dir, pinned_snapshot=pinned_snapshot)
        self._session = session or requests.Session()
        self._session.headers.update({"User-Agent": USER_AGENT})
        self._limiter = RateLimiter(1, sleep=sleep)
        self._policy = RetryPolicy(max_retries=3, backoff_base_seconds=2.0, timeout_seconds=60)
        self._sleep = sleep

    def text(self, filename: str, *, refresh: bool = False) -> str:
        """Texte CSV du fichier `filename` (zip mis en cache tel quel)."""
        return read_zip_csv(
            self.cache.get(filename, lambda: self._download(filename), refresh=refresh)
        )

    def _download(self, filename: str) -> tuple[bytes, dict[str, Any]]:
        url = f"{BASE_URL}/{filename}"
        resp = fetch(
            self._session, url, limiter=self._limiter, policy=self._policy, sleep=self._sleep
        )
        try:
            text = read_zip_csv(resp.content)
        except (zipfile.BadZipFile, ValueError) as e:
            raise HttpError(f"Zip invalide pour {url}") from e
        return resp.content, {"url": url, "status": resp.status_code, "vintage": crsp_vintage(text)}

    def factors(
        self, frequency: Literal["daily", "monthly"], *, refresh: bool = False
    ) -> tuple[pd.DataFrame, dict[str, str | None]]:
        """5 facteurs + momentum, fusionnés sur la date. Renvoie aussi la version CRSP de
        chaque fichier."""
        ff5_name = FILES[f"ff5_{frequency}"][0]
        mom_name = FILES[f"mom_{frequency}"][0]
        ff5_text = self.text(ff5_name, refresh=refresh)
        mom_text = self.text(mom_name, refresh=refresh)
        ff5 = parse_french_csv(ff5_text, frequency)
        mom = parse_french_csv(mom_text, frequency)
        merged = ff5.merge(mom, on="date", how="left", validate="one_to_one")
        vintages = {ff5_name: crsp_vintage(ff5_text), mom_name: crsp_vintage(mom_text)}
        return merged, vintages

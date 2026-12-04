"""Client HTTP pour les API de la SEC (EDGAR), avec limite de débit et cache disque.

Le client se limite au transport : il télécharge, met en cache (voir `qcs.data.http`)
et renvoie le JSON brut. L'interprétation (identifiants, fondamentaux point-in-time) se
fait ailleurs.

Règles SEC (fair access policy) : User-Agent avec nom et email, ≤ 10 requêtes/s.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import requests

from qcs.config import PROJECT_ROOT, SecConfig, load_config
from qcs.data.http import (
    DEFAULT_RETRYABLE,
    CacheMissError,
    HttpError,
    NotFoundError,
    RateLimiter,
    RetryPolicy,
    SnapshotCache,
    fetch,
)

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
DATA_BASE_URL = "https://data.sec.gov"
ARCHIVES_URL = "https://www.sec.gov/Archives/edgar/data"

# 403 : la SEC répond parfois 403 (et non 429) quand le débit est dépassé.
RETRYABLE_STATUS = DEFAULT_RETRYABLE | {403}

_ACCESSION_RE = re.compile(r"^\d{10}-\d{2}-\d{6}$")
_DOCUMENT_RE = re.compile(r"^[\w.-]+\.(htm|html|txt)$", re.IGNORECASE)
_SUBMISSIONS_PAGE_RE = re.compile(r"^CIK\d{10}-submissions-\d{3}\.json$")

# Noms historiques, gardés pour les appelants existants.
SecError = HttpError
SecNotFoundError = NotFoundError
SecCacheMissError = CacheMissError

__all__ = [
    "RateLimiter",
    "SecCacheMissError",
    "SecClient",
    "SecError",
    "SecNotFoundError",
    "normalize_cik",
]


def normalize_cik(cik: int | str) -> str:
    """Renvoie le CIK sur 10 chiffres, complété par des zéros (format des URL SEC)."""
    s = str(cik).strip().upper().removeprefix("CIK")
    if not s.isdigit() or len(s) > 10 or int(s) == 0:
        raise ValueError(f"CIK invalide : {cik!r}")
    return s.zfill(10)


class SecClient:
    def __init__(
        self,
        user_agent: str,
        cache_dir: Path,
        config: SecConfig,
        *,
        pinned_snapshot: str | None = None,
        session: requests.Session | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        today: Callable[[], dt.date] = lambda: dt.datetime.now(dt.UTC).date(),
    ) -> None:
        """
        user_agent      : « Nom email », exigé par la SEC.
        cache_dir       : racine du cache (en pratique data/raw/sec).
        pinned_snapshot : lecture seule depuis ce snapshot (« YYYY-MM-DD »), sans réseau.
        """
        user_agent = (user_agent or "").strip()
        if not user_agent or "@" not in user_agent:
            raise ValueError(
                "User-Agent SEC invalide : il faut un nom et un email de contact "
                "(variable SEC_USER_AGENT)."
            )
        self.cache = SnapshotCache(cache_dir, pinned_snapshot=pinned_snapshot, today=today)
        self._session = session or requests.Session()
        self._session.headers.update({"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"})
        self._limiter = RateLimiter(int(config.max_requests_per_second), clock=clock, sleep=sleep)
        self._policy = RetryPolicy(
            max_retries=config.max_retries,
            backoff_base_seconds=config.backoff_base_seconds,
            timeout_seconds=config.timeout_seconds,
            retryable=RETRYABLE_STATUS,
        )
        self._sleep = sleep

    @classmethod
    def from_env(cls, **kwargs: Any) -> SecClient:
        """Construit le client depuis `configs/base.yaml` et `SEC_USER_AGENT` (.env accepté)."""
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / ".env")
        cfg = load_config()
        return cls(
            user_agent=os.environ.get("SEC_USER_AGENT", ""),
            cache_dir=cfg.paths.raw / "sec",
            config=cfg.sec,
            **kwargs,
        )

    def snapshots(self) -> list[str]:
        return self.cache.snapshots()

    # ------------------------------------------------------------------ endpoints

    def company_tickers(self, *, refresh: bool = False) -> dict[str, Any]:
        """Correspondance ticker ↔ CIK *actuelle* (pas historique : voir étape 3)."""
        return self.get_json("company_tickers.json", TICKERS_URL, refresh=refresh)

    def submissions(self, cik: int | str, *, refresh: bool = False) -> dict[str, Any]:
        """Historique des dépôts d'une entreprise (les ~1000 plus récents, voir `files`)."""
        c = normalize_cik(cik)
        url = f"{DATA_BASE_URL}/submissions/CIK{c}.json"
        return self.get_json(f"submissions/CIK{c}.json", url, refresh=refresh)

    def submissions_page(self, filename: str, *, refresh: bool = False) -> dict[str, Any]:
        """Page d'historique supplémentaire listée dans `submissions(...)["filings"]["files"]`."""
        if not _SUBMISSIONS_PAGE_RE.match(filename):
            raise ValueError(f"Nom de page submissions inattendu : {filename!r}")
        url = f"{DATA_BASE_URL}/submissions/{filename}"
        return self.get_json(f"submissions/{filename}", url, refresh=refresh)

    def companyfacts(self, cik: int | str, *, refresh: bool = False) -> dict[str, Any]:
        """Tous les faits XBRL d'une entreprise, chacun avec sa date de dépôt (`filed`)."""
        c = normalize_cik(cik)
        url = f"{DATA_BASE_URL}/api/xbrl/companyfacts/CIK{c}.json"
        return self.get_json(f"companyfacts/CIK{c}.json", url, refresh=refresh)

    def document(self, cik: int | str, accession: str, filename: str) -> bytes:
        """Document brut d'un dépôt (HTML ou texte), mis en cache tel quel."""
        if not _DOCUMENT_RE.match(filename) or not _ACCESSION_RE.match(accession):
            raise ValueError(f"Document inattendu : {accession!r} / {filename!r}")
        folder = f"{int(normalize_cik(cik))}/{accession.replace('-', '')}"
        url = f"{ARCHIVES_URL}/{folder}/{filename}"
        return self.cache.get(f"archives/{folder}/{filename}", lambda: self._download_raw(url))

    # ------------------------------------------------------------------ transport

    def get_json(self, key: str, url: str, *, refresh: bool = False) -> dict[str, Any]:
        """JSON de `url`, depuis le cache si possible (voir SnapshotCache.get)."""
        return json.loads(self.cache.get(key, lambda: self._download(url), refresh=refresh))

    def _download_raw(self, url: str) -> tuple[bytes, dict[str, Any]]:
        resp = fetch(
            self._session, url, limiter=self._limiter, policy=self._policy, sleep=self._sleep
        )
        return resp.content, {"url": url, "status": resp.status_code}

    def _download(self, url: str) -> tuple[bytes, dict[str, Any]]:
        content, meta = self._download_raw(url)
        # Contrôle avant d'écrire : un HTML d'erreur servi en 200 ne doit pas entrer en cache.
        try:
            json.loads(content)
        except ValueError as e:
            raise SecError(f"Réponse non JSON pour {url}") from e
        return content, meta

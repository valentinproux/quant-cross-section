"""Client HTTP pour les API de la SEC (EDGAR), avec limite de débit et cache disque.

Le client se limite au transport : il télécharge, met en cache et renvoie le JSON brut.
L'interprétation (identifiants, fondamentaux point-in-time) se fait ailleurs.

Cache
-----
    <cache_dir>/<YYYY-MM-DD>/<clé>.json.gz        contenu brut, gzip
    <cache_dir>/<YYYY-MM-DD>/<clé>.json.gz.meta.json   url, date de téléchargement, sha256

La date du dossier est la date (UTC) du téléchargement : c'est un *snapshot*.
companyfacts et submissions sont des photos de l'état présent de la base SEC. Garder la
date de chaque photo permet de rejouer un run passé à l'identique et de savoir sur
quelles données un résultat a été obtenu. Les fichiers sont en écriture unique
(`qcs.io.write_once`) : un refresh crée un nouveau snapshot, il n'écrase jamais l'ancien.
"""

from __future__ import annotations

import datetime as dt
import gzip
import hashlib
import json
import os
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

import requests

from qcs.config import PROJECT_ROOT, SecConfig, load_config
from qcs.io import write_once

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
DATA_BASE_URL = "https://data.sec.gov"

# 403 : la SEC répond parfois 403 (et non 429) quand le débit est dépassé.
RETRYABLE_STATUS = frozenset({403, 429, 500, 502, 503, 504})

_SNAPSHOT_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_SUBMISSIONS_PAGE_RE = re.compile(r"^CIK\d{10}-submissions-\d{3}\.json$")


class SecError(RuntimeError):
    """Erreur de communication avec la SEC."""


class SecNotFoundError(SecError):
    """La ressource n'existe pas (404). Ce n'est pas une panne : on ne réessaie pas."""


class SecCacheMissError(SecError):
    """Snapshot figé demandé, mais la ressource n'y figure pas."""


def normalize_cik(cik: int | str) -> str:
    """Renvoie le CIK sur 10 chiffres, complété par des zéros (format des URL SEC)."""
    s = str(cik).strip().upper().removeprefix("CIK")
    if not s.isdigit() or len(s) > 10 or int(s) == 0:
        raise ValueError(f"CIK invalide : {cik!r}")
    return s.zfill(10)


class RateLimiter:
    """Fenêtre glissante : au plus `max_calls` appels sur toute fenêtre de `period` secondes.

    Plus strict qu'un simple « 1 appel toutes les 1/N secondes » : la garantie porte sur
    toute fenêtre d'une seconde, ce qui est exactement la règle de la SEC.
    """

    def __init__(
        self,
        max_calls: int,
        period: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if max_calls < 1:
            raise ValueError("max_calls doit être >= 1")
        self.max_calls = max_calls
        self.period = period
        self._clock = clock
        self._sleep = sleep
        self._calls: deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        with self._lock:
            while True:
                now = self._clock()
                while self._calls and now - self._calls[0] >= self.period:
                    self._calls.popleft()
                if len(self._calls) < self.max_calls:
                    self._calls.append(now)
                    return
                self._sleep(self.period - (now - self._calls[0]))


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
        pinned_snapshot : si renseigné (« YYYY-MM-DD »), lecture seule depuis ce snapshot,
                          sans aucun appel réseau. Sert à rejouer un run passé à l'identique.
        """
        user_agent = (user_agent or "").strip()
        if not user_agent or "@" not in user_agent:
            raise ValueError(
                "User-Agent SEC invalide : il faut un nom et un email de contact "
                "(variable SEC_USER_AGENT)."
            )
        if pinned_snapshot is not None and not _SNAPSHOT_RE.match(pinned_snapshot):
            raise ValueError(f"pinned_snapshot doit être au format YYYY-MM-DD : {pinned_snapshot}")

        self.cache_dir = Path(cache_dir)
        self.config = config
        self.pinned_snapshot = pinned_snapshot
        self._session = session or requests.Session()
        self._session.headers.update({"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"})
        self._limiter = RateLimiter(int(config.max_requests_per_second), clock=clock, sleep=sleep)
        self._sleep = sleep
        self._today = today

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

    # ------------------------------------------------------------------ cache

    def get_json(self, key: str, url: str, *, refresh: bool = False) -> dict[str, Any]:
        """Lit `key` depuis le cache, sinon télécharge `url` et l'ajoute au snapshot du jour.

        refresh=True : garantit un snapshot daté d'aujourd'hui (télécharge sauf s'il existe déjà).
        """
        if self.pinned_snapshot is not None:
            path = self._data_path(self.pinned_snapshot, key)
            if not path.exists():
                raise SecCacheMissError(f"{key} absent du snapshot figé {self.pinned_snapshot}")
            return self._read(path)

        today = self._today().isoformat()
        if refresh:
            path = self._data_path(today, key)
        else:
            path = self._latest_cached(key) or self._data_path(today, key)

        if not path.exists():
            self._download_to(url, path)
        return self._read(path)

    def snapshots(self) -> list[str]:
        """Snapshots présents dans le cache, du plus ancien au plus récent."""
        if not self.cache_dir.exists():
            return []
        return sorted(
            p.name for p in self.cache_dir.iterdir() if p.is_dir() and _SNAPSHOT_RE.match(p.name)
        )

    def _data_path(self, snapshot: str, key: str) -> Path:
        return self.cache_dir / snapshot / f"{key}.gz"

    def _latest_cached(self, key: str) -> Path | None:
        for snap in reversed(self.snapshots()):
            path = self._data_path(snap, key)
            if path.exists():
                return path
        return None

    @staticmethod
    def _read(path: Path) -> dict[str, Any]:
        return json.loads(gzip.decompress(path.read_bytes()))

    def _download_to(self, url: str, path: Path) -> None:
        resp = self._fetch(url)
        content = resp.content
        # Contrôle avant d'écrire : un HTML d'erreur servi en 200 ne doit pas entrer en cache.
        try:
            json.loads(content)
        except ValueError as e:
            raise SecError(f"Réponse non JSON pour {url}") from e

        meta = {
            "url": url,
            "fetched_at_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
            "status": resp.status_code,
            "sha256": hashlib.sha256(content).hexdigest(),
            "bytes": len(content),
        }
        # mtime=0 : même contenu → même fichier gzip, octet pour octet.
        write_once(path, gzip.compress(content, mtime=0))
        write_once(
            path.with_name(path.name + ".meta.json"),
            json.dumps(meta, indent=2).encode("utf-8"),
        )

    # ------------------------------------------------------------------ réseau

    def _fetch(self, url: str) -> requests.Response:
        last_error: str = ""
        for attempt in range(self.config.max_retries + 1):
            self._limiter.acquire()
            try:
                resp = self._session.get(url, timeout=self.config.timeout_seconds)
            except (requests.ConnectionError, requests.Timeout) as e:
                last_error = repr(e)
                retry_after = None
            else:
                if resp.status_code == 200:
                    return resp
                if resp.status_code == 404:
                    raise SecNotFoundError(url)
                if resp.status_code not in RETRYABLE_STATUS:
                    raise SecError(f"HTTP {resp.status_code} pour {url}")
                last_error = f"HTTP {resp.status_code}"
                retry_after = _parse_retry_after(resp.headers.get("Retry-After"))

            if attempt < self.config.max_retries:
                backoff = self.config.backoff_base_seconds * 2**attempt
                self._sleep(max(backoff, retry_after or 0.0))

        raise SecError(
            f"Échec après {self.config.max_retries + 1} tentatives ({last_error}) : {url}"
        )


def _parse_retry_after(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        return None  # format date HTTP : on se rabat sur le backoff exponentiel

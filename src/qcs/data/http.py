"""Briques HTTP communes à tous les clients de données (SEC, Yahoo…).

- RateLimiter     : plafond de requêtes par fenêtre glissante.
- fetch           : GET avec retries et backoff exponentiel.
- SnapshotCache   : cache disque gzip, daté par jour de téléchargement, en écriture unique.

Cache
-----
    <root>/<YYYY-MM-DD>/<clé>.gz             contenu brut, gzip
    <root>/<YYYY-MM-DD>/<clé>.gz.meta.json   url, statut, date de téléchargement, sha256

La date du dossier est la date (UTC) du téléchargement : c'est un *snapshot*. Les API
renvoient l'état *actuel* de leur base, qui évolue. Garder la date de chaque photo permet
de rejouer un run passé à l'identique. Les fichiers sont en écriture unique
(`qcs.io.write_once`) : un refresh crée un nouveau snapshot, il n'écrase jamais l'ancien.
"""

from __future__ import annotations

import datetime as dt
import gzip
import hashlib
import json
import re
import threading
import time
from collections import deque
from collections.abc import Callable, Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from qcs.io import write_once

SNAPSHOT_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
DEFAULT_RETRYABLE = frozenset({429, 500, 502, 503, 504})


class HttpError(RuntimeError):
    """Erreur de communication avec une source de données."""


class NotFoundError(HttpError):
    """La ressource n'existe pas (404). Ce n'est pas une panne : on ne réessaie pas."""


class CacheMissError(HttpError):
    """Snapshot figé demandé, mais la ressource n'y figure pas."""


# ---------------------------------------------------------------------- limiteur


class RateLimiter:
    """Fenêtre glissante : au plus `max_calls` appels sur toute fenêtre de `period` secondes.

    Plus strict qu'un simple « 1 appel toutes les 1/N secondes » : la garantie porte sur
    n'importe quelle fenêtre de `period` secondes.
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


# ---------------------------------------------------------------------- retries


@dataclass(frozen=True)
class RetryPolicy:
    max_retries: int
    backoff_base_seconds: float
    timeout_seconds: float
    retryable: frozenset[int] = DEFAULT_RETRYABLE


def fetch(
    session: requests.Session,
    url: str,
    *,
    limiter: RateLimiter,
    policy: RetryPolicy,
    sleep: Callable[[float], None] = time.sleep,
    params: dict[str, Any] | None = None,
    accept: Collection[int] = (200,),
) -> requests.Response:
    """GET avec retries (backoff exponentiel, `Retry-After` respecté).

    - statut dans `accept` → réponse renvoyée ;
    - 404 (hors `accept`) → NotFoundError, sans retry ;
    - statut dans `policy.retryable` ou erreur réseau → nouvelle tentative ;
    - autre statut → HttpError immédiate.
    """
    last_error = ""
    for attempt in range(policy.max_retries + 1):
        limiter.acquire()
        retry_after = None
        try:
            resp = session.get(url, params=params, timeout=policy.timeout_seconds)
        except (requests.ConnectionError, requests.Timeout) as e:
            last_error = repr(e)
        else:
            if resp.status_code in accept:
                return resp
            if resp.status_code == 404:
                raise NotFoundError(url)
            if resp.status_code not in policy.retryable:
                raise HttpError(f"HTTP {resp.status_code} pour {url}")
            last_error = f"HTTP {resp.status_code}"
            retry_after = _parse_retry_after(resp.headers.get("Retry-After"))

        if attempt < policy.max_retries:
            backoff = policy.backoff_base_seconds * 2**attempt
            sleep(max(backoff, retry_after or 0.0))

    raise HttpError(f"Échec après {policy.max_retries + 1} tentatives ({last_error}) : {url}")


def _parse_retry_after(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        return None  # format date HTTP : on se rabat sur le backoff exponentiel


# ---------------------------------------------------------------------- cache


class SnapshotCache:
    def __init__(
        self,
        root: Path,
        *,
        pinned_snapshot: str | None = None,
        today: Callable[[], dt.date] = lambda: dt.datetime.now(dt.UTC).date(),
    ) -> None:
        """
        pinned_snapshot : si renseigné (« YYYY-MM-DD »), lecture seule depuis ce snapshot,
                          sans aucun appel réseau. Sert à rejouer un run passé à l'identique.
        """
        if pinned_snapshot is not None and not SNAPSHOT_RE.match(pinned_snapshot):
            raise ValueError(f"pinned_snapshot doit être au format YYYY-MM-DD : {pinned_snapshot}")
        self.root = Path(root)
        self.pinned_snapshot = pinned_snapshot
        self._today = today

    def snapshots(self) -> list[str]:
        """Snapshots présents, du plus ancien au plus récent."""
        if not self.root.exists():
            return []
        return sorted(
            p.name for p in self.root.iterdir() if p.is_dir() and SNAPSHOT_RE.match(p.name)
        )

    def path(self, snapshot: str, key: str) -> Path:
        return self.root / snapshot / f"{key}.gz"

    def get(
        self,
        key: str,
        download: Callable[[], tuple[bytes, dict[str, Any]]],
        *,
        refresh: bool = False,
    ) -> bytes:
        """Contenu de `key` : depuis le cache, sinon via `download()` puis mis en cache.

        Sans refresh : snapshot le plus récent qui contient la clé.
        refresh=True : garantit un snapshot daté d'aujourd'hui (télécharge s'il n'existe pas).
        """
        if self.pinned_snapshot is not None:
            path = self.path(self.pinned_snapshot, key)
            if not path.exists():
                raise CacheMissError(f"{key} absent du snapshot figé {self.pinned_snapshot}")
            return gzip.decompress(path.read_bytes())

        today = self._today().isoformat()
        path = self.path(today, key) if refresh else (self._latest(key) or self.path(today, key))
        if not path.exists():
            content, meta = download()
            self._write(path, content, meta)
        return gzip.decompress(path.read_bytes())

    def meta(self, key: str) -> dict[str, Any] | None:
        """Métadonnées de la version de `key` que `get` lirait (None si absente)."""
        if self.pinned_snapshot is not None:
            path = self.path(self.pinned_snapshot, key)
        else:
            path = self._latest(key)
        if path is None or not path.exists():
            return None
        return json.loads(path.with_name(path.name + ".meta.json").read_text())

    def _latest(self, key: str) -> Path | None:
        for snap in reversed(self.snapshots()):
            path = self.path(snap, key)
            if path.exists():
                return path
        return None

    @staticmethod
    def _write(path: Path, content: bytes, meta: dict[str, Any]) -> None:
        full_meta = {
            **meta,
            "fetched_at_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
            "sha256": hashlib.sha256(content).hexdigest(),
            "bytes": len(content),
        }
        # mtime=0 : même contenu → même fichier gzip, octet pour octet.
        write_once(path, gzip.compress(content, mtime=0))
        write_once(
            path.with_name(path.name + ".meta.json"),
            json.dumps(full_meta, indent=2).encode("utf-8"),
        )

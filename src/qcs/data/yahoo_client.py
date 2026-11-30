"""Client pour l'API « chart » de Yahoo Finance (prix quotidiens, dividendes, splits).

Il n'existe pas d'API officielle : on utilise l'endpoint public qu'utilise le site,
avec une limite de débit prudente (1 requête/s) et le cache par snapshot de
`qcs.data.http`. Les données restent locales (conditions d'utilisation de Yahoo :
pas de redistribution).

Une réponse « pas de données » (404, ou 400 pour certains titres radiés) est **mise en
cache comme une réponse normale** : c'est une information (« Yahoo n'avait rien pour ce
ticker à cette date »), utile pour mesurer le biais de survie, et on évite de
réinterroger Yahoo à chaque run.
"""

from __future__ import annotations

import datetime as dt
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import requests

from qcs.config import YahooConfig, load_config
from qcs.data.http import HttpError, RateLimiter, RetryPolicy, SnapshotCache, fetch
from qcs.data.universe import normalize_ticker

CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
# Identité générique : aucune donnée personnelle n'est envoyée à Yahoo.
USER_AGENT = "Mozilla/5.0 (compatible; research-script)"
NO_DATA_STATUS = (400, 404)


class YahooClient:
    def __init__(
        self,
        cache_dir: Path,
        config: YahooConfig,
        *,
        pinned_snapshot: str | None = None,
        session: requests.Session | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        today: Callable[[], dt.date] = lambda: dt.datetime.now(dt.UTC).date(),
    ) -> None:
        self.config = config
        self.cache = SnapshotCache(cache_dir, pinned_snapshot=pinned_snapshot, today=today)
        self._session = session or requests.Session()
        self._session.headers.update({"User-Agent": USER_AGENT})
        # Débit < 1/s : fenêtre de 1/débit secondes pour 1 appel.
        rate = config.max_requests_per_second
        self._limiter = (
            RateLimiter(int(rate), clock=clock, sleep=sleep)
            if rate >= 1
            else RateLimiter(1, period=1 / rate, clock=clock, sleep=sleep)
        )
        self._policy = RetryPolicy(
            max_retries=config.max_retries,
            backoff_base_seconds=config.backoff_base_seconds,
            timeout_seconds=config.timeout_seconds,
        )
        self._sleep = sleep
        self._today = today

    @classmethod
    def from_config(cls, **kwargs: Any) -> YahooClient:
        cfg = load_config()
        return cls(cfg.paths.raw / "yahoo", cfg.yahoo, **kwargs)

    def chart(self, ticker: str, *, refresh: bool = False) -> dict[str, Any]:
        """Réponse JSON brute de l'API chart : historique quotidien complet depuis
        `history_start`, avec dividendes et splits. Le ticker est normalisé (BRK.B → BRK-B)."""
        t = normalize_ticker(ticker)
        return json.loads(
            self.cache.get(f"chart/{t}.json", lambda: self._download(t), refresh=refresh)
        )

    def _download(self, ticker: str) -> tuple[bytes, dict[str, Any]]:
        start = dt.datetime.combine(self.config.history_start, dt.time(), tzinfo=dt.UTC)
        end = dt.datetime.combine(self._today() + dt.timedelta(days=1), dt.time(), tzinfo=dt.UTC)
        params = {
            "period1": int(start.timestamp()),
            "period2": int(end.timestamp()),
            "interval": "1d",
            "events": "div,splits",
            "includeAdjustedClose": "true",
        }
        url = CHART_URL.format(ticker=ticker)
        resp = fetch(
            self._session,
            url,
            limiter=self._limiter,
            policy=self._policy,
            sleep=self._sleep,
            params=params,
            accept=(200, *NO_DATA_STATUS),
        )
        try:
            json.loads(resp.content)
        except ValueError as e:
            raise HttpError(f"Réponse non JSON pour {ticker} (HTTP {resp.status_code})") from e
        return resp.content, {"url": url, "params": params, "status": resp.status_code}

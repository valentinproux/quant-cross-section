import datetime as dt
import json

import pytest
import responses

from qcs.config import SecConfig
from qcs.data.sec_client import (
    DATA_BASE_URL,
    TICKERS_URL,
    RateLimiter,
    SecCacheMissError,
    SecClient,
    SecError,
    SecNotFoundError,
    normalize_cik,
)

CFG = SecConfig(
    max_requests_per_second=8, timeout_seconds=5, max_retries=3, backoff_base_seconds=0.5
)
UA = "Test User test@example.com"
FACTS_URL = f"{DATA_BASE_URL}/api/xbrl/companyfacts/CIK0000320193.json"


class FakeClock:
    def __init__(self):
        self.t = 0.0
        self.sleeps = []

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.sleeps.append(s)
        self.t += s


def make_client(tmp_path, day=dt.date(2026, 11, 30), **kw):
    clock = FakeClock()
    client = SecClient(UA, tmp_path, CFG, clock=clock, sleep=clock.sleep, today=lambda: day, **kw)
    return client, clock


def test_normalize_cik():
    assert normalize_cik(320193) == "0000320193"
    assert normalize_cik("CIK0000320193") == "0000320193"
    for bad in ["abc", "12345678901", 0, ""]:
        with pytest.raises(ValueError):
            normalize_cik(bad)


@pytest.mark.parametrize("ua", ["", "   ", "Nom sans email"])
def test_invalid_user_agent_rejected(tmp_path, ua):
    with pytest.raises(ValueError, match="User-Agent"):
        SecClient(ua, tmp_path, CFG)


def test_rate_limiter_never_exceeds_limit_in_any_window():
    clock = FakeClock()
    limiter = RateLimiter(8, clock=clock, sleep=clock.sleep)
    times = []
    for _ in range(50):
        limiter.acquire()
        times.append(clock.t)
    for i in range(len(times)):
        in_window = [t for t in times if times[i] <= t < times[i] + 1.0]
        assert len(in_window) <= 8


@responses.activate
def test_user_agent_sent_and_response_cached(tmp_path):
    responses.get(FACTS_URL, json={"cik": 320193})
    client, _ = make_client(tmp_path)
    assert client.companyfacts(320193) == {"cik": 320193}
    assert responses.calls[0].request.headers["User-Agent"] == UA

    # Deuxième appel : servi par le cache, aucun appel HTTP.
    assert client.companyfacts("320193") == {"cik": 320193}
    assert len(responses.calls) == 1

    path = tmp_path / "2026-11-30" / "companyfacts" / "CIK0000320193.json.gz"
    meta = json.loads(path.with_name(path.name + ".meta.json").read_text())
    assert meta["url"] == FACTS_URL


@responses.activate
def test_refresh_creates_new_snapshot_and_keeps_old(tmp_path):
    responses.get(TICKERS_URL, json={"v": 1})
    client, _ = make_client(tmp_path, day=dt.date(2026, 11, 1))
    client.company_tickers()

    responses.replace(responses.GET, TICKERS_URL, json={"v": 2})
    client2, _ = make_client(tmp_path, day=dt.date(2026, 11, 30))
    assert client2.company_tickers() == {"v": 1}  # sans refresh : dernier snapshot
    assert client2.company_tickers(refresh=True) == {"v": 2}
    assert client2.snapshots() == ["2026-11-01", "2026-11-30"]

    pinned, _ = make_client(tmp_path, pinned_snapshot="2026-11-01")
    assert pinned.company_tickers() == {"v": 1}
    with pytest.raises(SecCacheMissError):
        pinned.companyfacts(320193)


@responses.activate
def test_retry_on_429_then_success(tmp_path):
    responses.get(FACTS_URL, status=429, headers={"Retry-After": "2"})
    responses.get(FACTS_URL, status=503)
    responses.get(FACTS_URL, json={"ok": True})
    client, clock = make_client(tmp_path)
    assert client.companyfacts(320193) == {"ok": True}
    assert len(responses.calls) == 3
    assert clock.sleeps == [2.0, 1.0]  # Retry-After respecté, puis backoff 0.5 * 2


@responses.activate
def test_404_not_retried_and_not_cached(tmp_path):
    responses.get(FACTS_URL, status=404)
    client, _ = make_client(tmp_path)
    with pytest.raises(SecNotFoundError):
        client.companyfacts(320193)
    assert len(responses.calls) == 1
    assert client.snapshots() == []


@responses.activate
def test_gives_up_after_max_retries(tmp_path):
    responses.get(FACTS_URL, status=500)
    client, _ = make_client(tmp_path)
    with pytest.raises(SecError, match="4 tentatives"):
        client.companyfacts(320193)
    assert len(responses.calls) == 4


@responses.activate
def test_non_json_body_not_cached(tmp_path):
    responses.get(FACTS_URL, body="<html>maintenance</html>")
    client, _ = make_client(tmp_path)
    with pytest.raises(SecError, match="non JSON"):
        client.companyfacts(320193)
    assert client.snapshots() == []


@pytest.mark.network
def test_real_company_tickers(tmp_path):
    from qcs.data.sec_client import SecClient as Real

    client = Real.from_env()
    data = client.company_tickers()
    assert any(row["ticker"] == "AAPL" for row in data.values())


@responses.activate
def test_document_is_cached_raw_and_names_are_validated(tmp_path):
    url = "https://www.sec.gov/Archives/edgar/data/320193/000032019323000106/aapl-20230930.htm"
    responses.get(url, body="<html>10-K</html>")
    client, _ = make_client(tmp_path)
    args = (320193, "0000320193-23-000106", "aapl-20230930.htm")
    assert client.document(*args) == b"<html>10-K</html>"
    assert client.document(*args) == b"<html>10-K</html>" and len(responses.calls) == 1
    for bad in ["../x.htm", "a.exe", "a/b.htm"]:
        with pytest.raises(ValueError):
            client.document(320193, "0000320193-23-000106", bad)

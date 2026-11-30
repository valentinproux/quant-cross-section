import datetime as dt
from pathlib import Path

import pytest

from qcs.config import PROJECT_ROOT, load_config


def test_base_config_loads():
    cfg = load_config()
    assert cfg.seed == 42
    assert cfg.period.start == dt.date(2010, 1, 1)
    assert cfg.paths.raw == PROJECT_ROOT / "data" / "raw"
    assert cfg.sec.max_requests_per_second <= 10


def _write(tmp_path: Path, text: str) -> Path:
    p = tmp_path / "cfg.yaml"
    p.write_text(text, encoding="utf-8")
    return p


BASE = """
project: {seed: 1}
period: {start: 2010-01-01, end: 2020-12-31, evaluation_start: 2011-01-01}
paths: {raw: r, interim: i, processed: p}
sec: {max_requests_per_second: %s, timeout_seconds: 5, max_retries: 1, backoff_base_seconds: 0.1}
universe: {repo: a/b, commit: "0000000000000000000000000000000000000000", file: f.csv}
yahoo:
  max_requests_per_second: 1
  timeout_seconds: 5
  max_retries: 1
  backoff_base_seconds: 0.1
  history_start: 2008-01-01
"""


def test_relative_paths_resolved_against_root(tmp_path):
    cfg = load_config(_write(tmp_path, BASE % 8), root=tmp_path)
    assert cfg.paths.raw == tmp_path / "r"


def test_sec_rate_above_limit_rejected(tmp_path):
    with pytest.raises(ValueError, match="limite SEC"):
        load_config(_write(tmp_path, BASE % 11), root=tmp_path)


def test_inverted_period_rejected(tmp_path):
    text = (BASE % 8).replace("start: 2010-01-01", "start: 2021-01-01")
    with pytest.raises(ValueError, match="après"):
        load_config(_write(tmp_path, text), root=tmp_path)


def test_config_is_immutable():
    cfg = load_config()
    with pytest.raises(AttributeError):
        cfg.seed = 0  # type: ignore[misc]

import pandas as pd
import pytest

from qcs.data.universe import load_snapshots, members_on, membership_intervals, normalize_ticker


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("BRK.B", "BRK-B"), ("brk/b", "BRK-B"), (" aapl ", "AAPL"), ("BF-B", "BF-B")],
)
def test_normalize_ticker(raw, expected):
    assert normalize_ticker(raw) == expected


def _csv(tmp_path, rows):
    p = tmp_path / "hist.csv"
    lines = ["date,tickers"] + [f'{d},"{t}"' for d, t in rows]
    p.write_text("\n".join(lines) + "\n")
    return p


@pytest.fixture
def snapshots(tmp_path):
    # AAA présent tout du long ; BBB sort le 2010-03-01 puis revient le 2010-06-01 ;
    # CCC.B entre le 2010-03-01.
    rows = [
        ("2010-01-04", "AAA,BBB"),
        ("2010-03-01", "AAA,CCC.B"),
        ("2010-06-01", "AAA,BBB,CCC.B"),
    ]
    return load_snapshots(_csv(tmp_path, rows))


def test_load_snapshots_long_and_normalized(snapshots):
    assert set(snapshots.columns) == {"date", "ticker"}
    assert "CCC-B" in set(snapshots["ticker"])
    assert len(snapshots) == 7


def test_duplicate_dates_rejected(tmp_path):
    with pytest.raises(ValueError, match="dupliquées"):
        load_snapshots(_csv(tmp_path, [("2010-01-04", "A"), ("2010-01-04", "B")]))


def test_membership_intervals_half_open_and_reentry(snapshots):
    iv = membership_intervals(snapshots).set_index(["ticker", "start"])
    # BBB : [2010-01-04, 2010-03-01) puis [2010-06-01, encore membre)
    assert iv.loc[("BBB", pd.Timestamp("2010-01-04")), "end"] == pd.Timestamp("2010-03-01")
    assert pd.isna(iv.loc[("BBB", pd.Timestamp("2010-06-01")), "end"])
    assert pd.isna(iv.loc[("AAA", pd.Timestamp("2010-01-04")), "end"])
    assert len(iv) == 4


def test_members_on_uses_only_past_snapshots(snapshots):
    # Le 2010-02-28, le changement du 2010-03-01 n'est pas encore en vigueur.
    assert members_on(snapshots, "2010-02-28") == ["AAA", "BBB"]
    assert members_on(snapshots, "2010-03-01") == ["AAA", "CCC-B"]
    with pytest.raises(ValueError):
        members_on(snapshots, "2009-12-31")

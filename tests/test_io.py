import os

import pytest

from qcs.io import write_once


def test_write_once_creates_read_only_file(tmp_path):
    target = tmp_path / "sub" / "f.json"
    write_once(target, b"abc")
    assert target.read_bytes() == b"abc"
    assert not os.access(target, os.W_OK)


def test_write_once_refuses_overwrite(tmp_path):
    target = tmp_path / "f.json"
    write_once(target, b"v1")
    with pytest.raises(FileExistsError):
        write_once(target, b"v2")
    assert target.read_bytes() == b"v1"


def test_write_once_leaves_no_temp_file(tmp_path):
    target = tmp_path / "f.json"
    write_once(target, b"x")
    with pytest.raises(FileExistsError):
        write_once(target, b"y")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["f.json"]

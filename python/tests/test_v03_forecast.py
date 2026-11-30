"""Exercise the formal forecast entry with synthetic inputs only."""

import os

import pytest

from validation.holdout import sha256
from validation.v03_forecast import store_ir

FIRST = b'{"body":1}'
SECOND = b'{"body":2}'


def test_ir_store_writes_exact_bytes_under_their_digest(tmp_path):
    bodies = {sha256(FIRST): FIRST, sha256(SECOND): SECOND}
    store_ir(tmp_path, bodies)
    assert {path.name: path.read_bytes() for path in (tmp_path / "ir").iterdir()} == {
        f"{digest}.json": raw for digest, raw in bodies.items()
    }
    store_ir(tmp_path, {sha256(FIRST): FIRST})
    assert len(list((tmp_path / "ir").iterdir())) == 2


@pytest.mark.parametrize("change", ("digest", "name", "existing", "symlink-file", "symlink-root"))
def test_ir_store_rejects_substitution(tmp_path, change):
    digest = sha256(FIRST)
    directory = tmp_path / "ir"
    if change == "digest":
        bodies = {digest: SECOND}
    elif change == "name":
        bodies = {"../" + digest[3:]: FIRST}
    else:
        bodies = {digest: FIRST}
    if change == "existing":
        directory.mkdir()
        (directory / f"{digest}.json").write_bytes(SECOND)
    if change == "symlink-file":
        directory.mkdir()
        (tmp_path / "elsewhere.json").write_bytes(FIRST)
        os.symlink(tmp_path / "elsewhere.json", directory / f"{digest}.json")
    if change == "symlink-root":
        (tmp_path / "elsewhere").mkdir()
        os.symlink(tmp_path / "elsewhere", directory)
    with pytest.raises((ValueError, OSError)):
        store_ir(tmp_path, bodies)
    if change == "symlink-root":
        assert not list((tmp_path / "elsewhere").iterdir())
    if change == "existing":
        assert (directory / f"{digest}.json").read_bytes() == SECOND

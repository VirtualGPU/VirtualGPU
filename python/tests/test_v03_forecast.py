"""Exercise the formal forecast entry with synthetic inputs only."""

import os

import pytest

from validation.holdout import sha256
from validation.v03_forecast import store_ir, verify_ir_store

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


@pytest.mark.parametrize(
    "raw",
    (b'{"body": 1}', b'{"b":1,"a":2}', b'{"body":1}\n', b"null", b"[1]", b'{"body":1e999}', b"{"),
)
def test_ir_store_writes_nothing_for_bytes_that_are_not_a_canonical_object(tmp_path, raw):
    with pytest.raises(ValueError):
        store_ir(tmp_path, {sha256(FIRST): FIRST, sha256(raw): raw})
    assert not (tmp_path / "ir").exists()
    store_ir(tmp_path, {sha256(FIRST): FIRST})
    (tmp_path / "ir" / f"{sha256(raw)}.json").write_bytes(raw)
    with pytest.raises(ValueError):
        verify_ir_store(tmp_path, {"c": {"k": {"x": {"status": "ok", "sha256": sha256(raw)}}}})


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


def _index(*bodies):
    rows = {f"config-{n}": {"status": "ok", "sha256": sha256(raw)} for n, raw in enumerate(bodies)}
    rows["failed"] = {"status": "failed", "stage": "capture_aot", "reason": "fixture"}
    return {"gb10-gemm": {"case": rows}}


def test_stored_ir_matches_the_official_index(tmp_path):
    store_ir(tmp_path, {sha256(FIRST): FIRST, sha256(SECOND): SECOND})
    verify_ir_store(tmp_path, _index(FIRST, SECOND, FIRST))


@pytest.mark.parametrize(
    "change",
    ("unreferenced", "missing", "changed", "noncanonical", "overflow", "symlink", "directory"),
)
def test_ir_store_that_differs_from_the_index_is_rejected(tmp_path, change):
    spaced = b'{"body": 1}'
    second = {"noncanonical": spaced, "overflow": b'{"body":1e999}'}.get(change, SECOND)
    bodies = [FIRST, second]
    store_ir(tmp_path, {sha256(FIRST): FIRST})
    (tmp_path / "ir" / f"{sha256(second)}.json").write_bytes(second)
    target = tmp_path / "ir" / f"{sha256(SECOND)}.json"
    if change == "unreferenced":
        (tmp_path / "ir" / "extra.json").write_bytes(FIRST)
    if change == "missing":
        target.unlink()
    if change == "changed":
        target.chmod(0o600)
        target.write_bytes(FIRST)
    if change == "symlink":
        target.unlink()
        (tmp_path / "copy.json").write_bytes(SECOND)
        os.symlink(tmp_path / "copy.json", target)
    if change == "directory":
        target.unlink()
        target.mkdir()
    with pytest.raises((ValueError, OSError)):
        verify_ir_store(tmp_path, _index(*bodies))


@pytest.mark.parametrize(
    "raw",
    (
        b"\xef\xbb\xbf" + FIRST,
        FIRST.decode().encode("utf-16"),
        FIRST.decode().encode("utf-16-le"),
        FIRST.decode().encode("utf-32-le"),
        b'{"body":"\xed\xa0\x80"}',
        b'{"body":"\xc0\xaf"}',
        b'{"body":"\xe2\x82"}',
    ),
)
def test_stored_ir_must_be_strict_utf8_even_with_a_matching_digest(tmp_path, raw):
    with pytest.raises(ValueError):
        store_ir(tmp_path, {sha256(raw): raw})
    assert not (tmp_path / "ir").exists()
    (tmp_path / "ir").mkdir()
    (tmp_path / "ir" / f"{sha256(raw)}.json").write_bytes(raw)
    with pytest.raises(ValueError):
        verify_ir_store(tmp_path, _index(raw))

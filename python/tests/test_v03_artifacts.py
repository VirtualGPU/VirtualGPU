"""Check frozen archive intake and score publication using temporary fixtures."""

import errno
import json
import os

import pytest

from validation import v03_artifacts as artifacts
from validation.holdout import sha256


def reference(path, raw):
    return {"path": path, "sha256": sha256(raw)}


def test_distinct_archives_allow_identical_bytes(tmp_path):
    raw = b"{}"
    for name in ("first.json", "second.json"):
        (tmp_path / name).write_bytes(raw)
    assert artifacts.load_archives(
        tmp_path, {"official": reference("first.json", raw), "other": reference("second.json", raw)}
    ) == {"official": {}, "other": {}}


@pytest.mark.parametrize("alias", ("hardlink", "symlink", "directory-symlink", "lexical", "same"))
def test_archive_aliases_are_rejected(tmp_path, alias):
    raw = b"{}"
    original = tmp_path / "first.json"
    original.write_bytes(raw)
    path = "second.json"
    if alias == "hardlink":
        os.link(original, tmp_path / path)
    elif alias == "symlink":
        (tmp_path / path).symlink_to(original)
    elif alias == "directory-symlink":
        (tmp_path / "link").symlink_to(tmp_path, target_is_directory=True)
        path = "link/first.json"
    elif alias == "lexical":
        path = "./first.json"
    else:
        path = "first.json"
    with pytest.raises((ValueError, OSError)):
        artifacts.load_archives(
            tmp_path, {"official": reference("first.json", raw), "other": reference(path, raw)}
        )


def test_archive_identity_bytes_and_digest_use_the_same_open_file(tmp_path, monkeypatch):
    path = tmp_path / "archive.json"
    raw = b'{"value":1}'
    path.write_bytes(raw)
    fstat = os.fstat

    def replace_after_open(fd):
        path.unlink()
        path.write_bytes(b'{"value":2}')
        return fstat(fd)

    monkeypatch.setattr(artifacts.os, "fstat", replace_after_open)
    assert artifacts.load_archives(tmp_path, {"official": reference(path.name, raw)}) == {
        "official": {"value": 1}
    }


def test_attempt_marker_rejects_reentry(tmp_path):
    marker = tmp_path / "attempt.json"
    artifacts.reserve_attempt(marker, {"freeze": "fixture"})
    with pytest.raises(FileExistsError):
        artifacts.reserve_attempt(marker, {"freeze": "different"})
    assert json.loads(marker.read_bytes()) == {"freeze": "fixture"}


def test_hard_link_probe_rejects_unsupported_output(tmp_path, monkeypatch):
    def unsupported(*args):
        raise OSError(errno.EOPNOTSUPP, "hard links are unavailable")

    monkeypatch.setattr(artifacts.os, "link", unsupported)
    with pytest.raises(OSError) as failure:
        artifacts.require_hard_links(tmp_path)
    assert failure.value.errno == errno.EOPNOTSUPP
    assert not list(tmp_path.iterdir())


def test_publication_never_overwrites(tmp_path):
    result = tmp_path / "result.json"
    artifacts.publish_result(result, {"score": "first"})
    with pytest.raises(FileExistsError) as failure:
        artifacts.publish_result(result, {"score": "second"})
    assert failure.value.errno == errno.EEXIST
    assert json.loads(result.read_bytes()) == {"score": "first"}
    (partial,) = tmp_path.glob("*.partial")
    assert json.loads(partial.read_bytes()) == {"score": "second"}


@pytest.mark.parametrize("interrupt", ("before-link", "after-link", "directory-fsync"))
def test_publication_failure_preserves_evidence(tmp_path, monkeypatch, interrupt):
    result = tmp_path / "result.json"
    marker = tmp_path / "attempt.json"
    artifacts.reserve_attempt(marker, {"freeze": "fixture"})

    def interrupt_publication(*args):
        raise OSError(errno.EIO, "injected publication interruption")

    if interrupt == "before-link":
        monkeypatch.setattr(artifacts.os, "link", interrupt_publication)
    elif interrupt == "after-link":
        monkeypatch.setattr(artifacts.os, "unlink", interrupt_publication)
    else:
        monkeypatch.setattr(artifacts, "sync_directory", interrupt_publication)
    with pytest.raises(OSError, match="injected"):
        artifacts.publish_result(result, {"score": 1})
    assert marker.is_file()
    partials = list(tmp_path.glob("*.partial"))
    if interrupt == "before-link":
        assert not result.exists()
        assert len(partials) == 1
    elif interrupt == "after-link":
        assert len(partials) == 1 and partials[0].samefile(result)
        assert json.loads(result.read_bytes()) == {"score": 1}
    else:
        assert not partials
        assert json.loads(result.read_bytes()) == {"score": 1}
    with pytest.raises(FileExistsError):
        artifacts.reserve_attempt(marker, {"freeze": "fixture"})

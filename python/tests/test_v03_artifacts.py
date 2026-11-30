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


@pytest.mark.parametrize(
    "raw",
    (
        b'{"a": {"b": [1, NaN]}}',
        b'{"a": [{"b": Infinity}]}',
        b'{"a": {"b": -Infinity}}',
        b'{"a": [0, {"b": 1e999}]}',
        b'{"a": {"b": [-1e999]}}',
        b'{"a": 1.0E+400}',
        b'{"a": {"b": 1, "b": 1}}',
        b'[{"a": 1, "a": 2}]',
        b'{"a": 1',
        b"",
        b'{"a": "\xff"}',
        b'{"a": ' + b"9" * 5000 + b"}",
        b"[" * 100000,
    ),
)
def test_strict_json_rejects_ambiguous_or_non_finite_input(tmp_path, raw):
    with pytest.raises(ValueError) as caught:
        artifacts.strict_json(raw)
    assert str(caught.value) in ("Duplicate JSON field", "Non-finite JSON number", "Invalid JSON")
    assert caught.value.__cause__ is None and caught.value.__suppress_context__
    (tmp_path / "archive.json").write_bytes(raw)
    with pytest.raises(ValueError) as loaded:
        artifacts.load_archives(tmp_path, {"official": reference("archive.json", raw)})
    assert str(tmp_path) not in str(loaded.value)


def test_strict_json_keeps_ordinary_values_exactly():
    import math
    import struct

    raw = (
        b'{"int": 9007199254740993, "negative": -7, "float": 0.1, "zero": -0.0, '
        b'"tiny": 5e-324, "large": 1.7976931348623157e308, "exponent": 1E2, '
        b'"text": "\\u00e9\\u4e2d", "raw": "\xc3\xa9", "nested": [true, null, {"k": []}]}'
    )
    value = artifacts.strict_json(raw)
    assert value == json.loads(raw)
    assert type(value["int"]) is int and value["int"] == 9007199254740993
    assert type(value["exponent"]) is float and type(value["negative"]) is int
    assert math.copysign(1.0, value["zero"]) == -1.0
    for key in ("float", "zero", "tiny", "large"):
        assert struct.pack("<d", value[key]) == struct.pack("<d", json.loads(raw)[key])
    assert value["tiny"] > 0 and value["text"] == "\u00e9\u4e2d" and value["raw"] == "\u00e9"
    escaped = artifacts.strict_json(
        b'{"lone": "\\ud800", "pair": "\\ud83d\\ude00", "mark": "\\ufeff"}'
    )
    assert escaped == {"lone": "\ud800", "pair": "\U0001f600", "mark": "\ufeff"}
    assert artifacts.strict_json("\U0001f600 \u00e9".join(('{"k": "', '"}')).encode()) == {
        "k": "\U0001f600 \u00e9"
    }


ENCODED = '{"key": "value", "n": 1.5}'


@pytest.mark.parametrize(
    "raw",
    (
        b"\xef\xbb\xbf" + ENCODED.encode(),
        ENCODED.encode("utf-16"),
        ENCODED.encode("utf-16-le"),
        ENCODED.encode("utf-16-be"),
        b"\xff\xfe" + ENCODED.encode("utf-16-le"),
        b"\xfe\xff" + ENCODED.encode("utf-16-be"),
        ENCODED.encode("utf-32"),
        ENCODED.encode("utf-32-le"),
        ENCODED.encode("utf-32-be"),
        b"\xff\xfe\x00\x00" + ENCODED.encode("utf-32-le"),
        b"\x00\x00\xfe\xff" + ENCODED.encode("utf-32-be"),
        b'{"a":"\xed\xa0\x80"}',
        b'{"a":"\xed\xb0\x80"}',
        b'{"a":"\xed\xa0\xbd\xed\xb8\x80"}',
        b'{"a":"\xc0\xaf"}',
        b'{"a":"\xe0\x80\xaf"}',
        b'{"a":"\xf0\x80\x80\xaf"}',
        b'{"a":"\xc1\xbf"}',
        b'{"a":"\xe2\x82"}',
        b'{"a":"\xf0\x9f\x98"}',
        b'{"a":"\xc3',
        b'{"a":"\x80"}',
        b'{"a":"\xf8\x88\x80\x80\x80"}',
        b'{"a":"\xf4\x90\x80\x80"}',
        b'{"a":"\xff"}',
    ),
)
def test_strict_json_requires_plain_strict_utf8(tmp_path, raw):
    with pytest.raises(ValueError) as caught:
        artifacts.strict_json(raw)
    assert str(caught.value) == "Invalid JSON"
    assert caught.value.__cause__ is None and caught.value.__suppress_context__
    (tmp_path / "archive.json").write_bytes(raw)
    with pytest.raises(ValueError) as loaded:
        artifacts.load_archives(tmp_path, {"official": reference("archive.json", raw)})
    assert str(loaded.value) == "Invalid JSON" and str(tmp_path) not in str(loaded.value)


@pytest.mark.parametrize(
    "value", (ENCODED, bytearray(ENCODED.encode()), memoryview(ENCODED.encode()), None, {}, 1)
)
def test_strict_json_accepts_only_bytes(value):
    with pytest.raises(ValueError, match="Invalid JSON"):
        artifacts.strict_json(value)

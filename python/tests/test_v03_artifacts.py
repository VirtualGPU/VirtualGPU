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


# Canonical records, descriptor reads and write-once publication for new files.


def test_canonical_json_is_sorted_compact_ascii_with_one_newline():
    value = {"b": [1, 2.5, -0.0, True, None], "a": {"z": "\u00e9", "y": 1e-7}, "c": 10**20}
    raw = artifacts.canonical_json(value)
    assert raw == (
        b'{"a":{"y":1e-07,"z":"\\u00e9"},"b":[1,2.5,-0.0,true,null],"c":100000000000000000000}\n'
    )
    assert artifacts.read_canonical(raw) == value
    with pytest.raises(ValueError, match="Out of range float values are not JSON compliant"):
        artifacts.canonical_json({"a": float("nan")})


@pytest.mark.parametrize(
    "raw",
    (
        b'{"a":1}',
        b'{"a":1}\n\n',
        b'{"a": 1}\n',
        b'{"b":1,"a":2}\n',
        b'{\n  "a": 1\n}\n',
        b'{"a":1.0e0}\n',
        b'{"a":1.50}\n',
        b'{"a":"\xc3\xa9"}\n',
        b'{"a":"\\u00E9"}\n',
        b'{"a":1}\r\n',
        b" " + b'{"a":1}\n',
    ),
)
def test_valid_json_in_another_byte_form_is_not_canonical(raw):
    assert artifacts.strict_json(raw) is not None
    with pytest.raises(ValueError, match="not canonical"):
        artifacts.read_canonical(raw)


@pytest.mark.parametrize(
    "raw",
    (
        b'{"a":1,"a":1}\n',
        b'{"a":NaN}\n',
        b'{"a":1e999}\n',
        b"\xef\xbb\xbf{}\n",
        b"{}\n".decode().encode("utf-16"),
        b"",
    ),
)
def test_canonical_reader_keeps_the_strict_parser_rules(raw):
    with pytest.raises(ValueError, match="Invalid JSON|Duplicate|Non-finite"):
        artifacts.read_canonical(raw)


@pytest.mark.parametrize(
    "value",
    (
        "/a",
        "/a/b.c/d_e/f+g/h-i",
        "/.cache/x",
        "/0/1",
    ),
)
def test_private_path_accepts_registered_spelling(value):
    assert artifacts.private_path(value)


@pytest.mark.parametrize(
    "value",
    (
        "/",
        "",
        "a/b",
        "//a",
        "/a//b",
        "/a/./b",
        "/a/../b",
        "/a/b/",
        "/a/b/.",
        "/a b",
        "/a\tb",
        "/a\nb",
        "/a/\u00e9",
        "/a/+b",
        "/a/-b",
        "/-a",
        "/a,b",
        "/a:b",
        "/a'b",
        "/a\\b",
        b"/a",
        None,
    ),
)
def test_private_path_rejects_other_spellings(value):
    assert not artifacts.private_path(value)


def test_private_reads_never_follow_a_link(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    (real / "record.json").write_bytes(b"{}\n")
    assert artifacts.read_private_file(str(real / "record.json")) == b"{}\n"
    descriptor = artifacts.open_directory(str(real))
    raw, identity = artifacts.read_regular(descriptor, "record.json")
    details = (real / "record.json").stat()
    assert raw == b"{}\n" and identity == (details.st_dev, details.st_ino)
    (tmp_path / "alias").symlink_to(real)
    (real / "link.json").symlink_to(real / "record.json")
    (real / "pipe").mkdir()
    written = "A private path is not written canonically"
    for path, message in (
        (str(tmp_path / "alias" / "record.json"), "A private directory is missing or reached"),
        (str(real / "link.json"), "A required file is missing or is a link"),
        (str(real / "absent.json"), "A required file is missing or is a link"),
        (str(real / "pipe"), "A required file is not a regular file"),
        (str(real) + "//record.json", written),
        ("record.json", written),
        ("/record.json", "A private file must be inside a directory"),
    ):
        with pytest.raises(ValueError, match=message) as caught:
            artifacts.read_private_file(path)
        assert str(tmp_path) not in str(caught.value)
    name_written = "A file name is not written canonically"
    for name, message in (
        ("link.json", "A required file is missing or is a link"),
        ("absent.json", "A required file is missing or is a link"),
        ("pipe", "A required file is not a regular file"),
        ("../real/record.json", name_written),
        ("a/b", name_written),
        ("", name_written),
    ):
        with pytest.raises(ValueError, match=message):
            artifacts.read_regular(descriptor, name)
    with pytest.raises(ValueError, match="A private directory is missing or reached through"):
        artifacts.open_directory(str(tmp_path / "alias"))
    assert (
        os.fstat(artifacts.open_child(descriptor, "pipe")).st_ino == (real / "pipe").stat().st_ino
    )
    os.close(descriptor)


def test_exclusive_marker_and_publication_never_replace(tmp_path):
    descriptor = artifacts.open_directory(str(tmp_path))
    artifacts.create_exclusive(descriptor, ".marker.json", b"first\n")
    artifacts.publish_exclusive(descriptor, "result.json", b"first\n")
    for write in (artifacts.create_exclusive, artifacts.publish_exclusive):
        for name in (".marker.json", "result.json"):
            with pytest.raises(FileExistsError):
                write(descriptor, name, b"second\n")
    (tmp_path / "dangling.json").symlink_to(tmp_path / "absent")
    for write in (artifacts.create_exclusive, artifacts.publish_exclusive):
        with pytest.raises(FileExistsError):
            write(descriptor, "dangling.json", b"second\n")
    assert sorted(os.listdir(tmp_path)) == [".marker.json", "dangling.json", "result.json"]
    assert (tmp_path / "result.json").read_bytes() == b"first\n"
    assert (tmp_path / "result.json").stat().st_mode & 0o777 == 0o444
    for name in ("a/b.json", "../b.json", "", "+b.json"):
        with pytest.raises(ValueError, match="A file name is not written canonically"):
            artifacts.publish_exclusive(descriptor, name, b"x")
    os.close(descriptor)


@pytest.mark.parametrize("step", ("write", "sync-file", "link", "unlink", "sync-directory"))
def test_interrupted_publication_keeps_what_exists_and_says_so(tmp_path, monkeypatch, step):
    descriptor = artifacts.open_directory(str(tmp_path))
    real = {name: getattr(os, name) for name in ("fsync", "link", "unlink", "open")}
    calls = {"fsync": 0}

    def fail(*args, **kwargs):
        raise OSError(errno.EIO, "injected failure at /private/location")

    def fsync(target):
        calls["fsync"] += 1
        if (step == "sync-file" and calls["fsync"] == 1) or (
            step == "sync-directory" and calls["fsync"] == 2
        ):
            fail()
        return real["fsync"](target)

    monkeypatch.setattr(os, "fsync", fsync)
    if step == "write":
        monkeypatch.setattr(os, "open", fail)
    if step in ("link", "unlink"):
        monkeypatch.setattr(os, step, fail)
    with pytest.raises(artifacts.PublicationInterrupted) as caught:
        artifacts.publish_exclusive(descriptor, "result.json", b"complete\n")
    monkeypatch.undo()
    assert "private" not in str(caught.value) and caught.value.__cause__ is None
    names = sorted(os.listdir(tmp_path))
    target = "result.json" in names
    temporary = [name for name in names if name.endswith(".partial")]
    assert (target, len(temporary)) == {
        "write": (False, 0),
        "sync-file": (False, 1),
        "link": (False, 1),
        "unlink": (True, 1),
        "sync-directory": (True, 0),
    }[step]
    if target:
        assert (tmp_path / "result.json").read_bytes() == b"complete\n"
    # Nothing is cleaned up and a second call never replaces what the first one left.
    if target:
        with pytest.raises(FileExistsError):
            artifacts.publish_exclusive(descriptor, "result.json", b"other\n")
        assert sorted(os.listdir(tmp_path)) == names
    os.close(descriptor)


def test_target_that_appears_during_publication_is_kept(tmp_path, monkeypatch):
    descriptor = artifacts.open_directory(str(tmp_path))
    real_link = os.link

    def racing_link(source, target, **kwargs):
        (tmp_path / "result.json").write_bytes(b"other writer\n")
        return real_link(source, target, **kwargs)

    monkeypatch.setattr(os, "link", racing_link)
    with pytest.raises(FileExistsError):
        artifacts.publish_exclusive(descriptor, "result.json", b"complete\n")
    monkeypatch.undo()
    assert os.listdir(tmp_path) == ["result.json"]
    assert (tmp_path / "result.json").read_bytes() == b"other writer\n"
    os.close(descriptor)


@pytest.mark.parametrize("step", ("write", "sync-file", "sync-directory"))
def test_interrupted_marker_is_reported_and_kept(tmp_path, monkeypatch, step):
    descriptor = artifacts.open_directory(str(tmp_path))
    real_fsync = os.fsync
    calls = {"fsync": 0}

    def fail(*args, **kwargs):
        raise OSError(errno.ENOSPC, "injected failure")

    def fsync(target):
        calls["fsync"] += 1
        if calls["fsync"] == {"sync-file": 1, "sync-directory": 2}.get(step):
            fail()
        return real_fsync(target)

    monkeypatch.setattr(os, "fsync", fsync)
    if step == "write":
        monkeypatch.setattr(os, "open", fail)
    with pytest.raises(artifacts.PublicationInterrupted):
        artifacts.create_exclusive(descriptor, ".marker.json", b"started\n")
    monkeypatch.undo()
    assert ((tmp_path / ".marker.json").exists()) == (step != "write")
    if step != "write":
        with pytest.raises(FileExistsError):
            artifacts.create_exclusive(descriptor, ".marker.json", b"started\n")
    os.close(descriptor)


def test_earlier_writers_keep_their_byte_layout(tmp_path):
    record = {"b": 1, "a": {"c": [1, 2]}}
    artifacts.publish_result(tmp_path / "legacy.json", record)
    artifacts.reserve_attempt(tmp_path / "legacy-marker.json", record)
    expected = (json.dumps(record, indent=2, allow_nan=False) + "\n").encode()
    assert (tmp_path / "legacy.json").read_bytes() == expected
    assert (tmp_path / "legacy-marker.json").read_bytes() == expected
    assert expected != artifacts.canonical_json(record)


def test_failed_directory_and_file_opens_leave_no_open_descriptor(tmp_path):
    real = tmp_path / "real"
    (real / "inner").mkdir(parents=True)
    (real / "inner" / "file.json").write_bytes(b"{}\n")
    (tmp_path / "alias").symlink_to(real)
    (real / "linked").symlink_to(real / "inner")
    failing = (
        lambda: artifacts.open_directory(str(real / "absent" / "deeper" / "deepest")),
        lambda: artifacts.open_directory(str(tmp_path / "alias" / "inner")),
        lambda: artifacts.open_directory(str(real / "linked")),
        lambda: artifacts.open_directory(str(real / "inner" / "file.json")),
        lambda: artifacts.read_private_file(str(real / "absent" / "file.json")),
        lambda: artifacts.read_private_file(str(real / "inner" / "absent.json")),
        lambda: artifacts.read_private_file(str(real / "linked" / "file.json")),
        lambda: artifacts.read_private_file(str(real / "inner")),
    )
    directory = "A private directory is missing or reached through a link"
    messages = (
        directory,
        directory,
        directory,
        directory,
        directory,
        "A required file is missing or is a link",
        directory,
        "A required file is not a regular file",
    )
    before = len(os.listdir("/proc/self/fd"))
    for call, message in zip(failing, messages, strict=True):
        for _ in range(8):
            with pytest.raises(ValueError, match=message):
                call()
    assert len(os.listdir("/proc/self/fd")) == before
    descriptor = artifacts.open_directory(str(real / "inner"))
    assert len(os.listdir("/proc/self/fd")) == before + 1
    for name, message in (
        ("absent.json", "A required file is missing or is a link"),
        ("../inner/file.json", "A file name is not written canonically"),
        ("file.json/", "A file name is not written canonically"),
    ):
        with pytest.raises(ValueError, match=message):
            artifacts.read_regular(descriptor, name)
    assert artifacts.read_regular(descriptor, "file.json")[0] == b"{}\n"
    os.close(descriptor)
    assert len(os.listdir("/proc/self/fd")) == before

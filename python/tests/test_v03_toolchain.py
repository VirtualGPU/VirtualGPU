"""Exercise audited wheel, import, environment and assembler bindings with local fixtures."""

import csv
import hashlib
import io
import stat
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile, ZipInfo

import pytest

from validation.v03_ptxas import PtxasPin
from validation.v03_toolchain import (
    NativePin,
    WheelPin,
    _encoded,
    observe_ptxas,
    require_unchanged_toolchain,
    verify_environment,
    verify_imports,
    verify_startup,
    verify_toolchain,
)


@pytest.fixture
def wheel(tmp_path):
    files = {"triton/__init__.py": b"version = '3.9.0'\n", "triton/_C/native.so": b"fake ELF"}
    files["triton-3.9.0.dist-info/METADATA"] = b"Name: triton\nVersion: 3.9.0\n"
    record = "triton-3.9.0.dist-info/RECORD"
    rows = io.StringIO()
    writer = csv.writer(rows)
    writer.writerows(
        (name, f"sha256={_encoded(hashlib.sha256(raw).digest())}", len(raw))
        for name, raw in files.items()
    )
    writer.writerow((record, "", ""))
    files[record] = rows.getvalue().encode()
    root = tmp_path / "unpacked"
    source = tmp_path / "fixture.whl"
    with ZipFile(source, "w") as handle:
        for name, raw in files.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
            entry = ZipInfo(name)
            entry.external_attr = (stat.S_IFREG | 0o644) << 16
            handle.writestr(entry, raw)
    return WheelPin(
        source,
        hashlib.sha256(source.read_bytes()).hexdigest(),
        root,
        "triton",
        "3.9.0",
        (("triton", "triton/__init__.py"), ("triton._C.native", "triton/_C/native.so")),
    )


@pytest.mark.parametrize("mutation", ["extra", "missing", "changed", "bytecode", "pth", "link"])
def test_reject_wheel_tree_mutation(tmp_path, wheel, mutation):
    assert len(wheel.verify()) == 4
    path = wheel.root / "triton/_C/native.so"
    if mutation == "missing":
        path.unlink()
    elif mutation == "changed":
        path.write_bytes(b"other bytes")
    elif mutation == "link":
        source = tmp_path / "private"
        source.write_bytes(path.read_bytes())
        path.unlink()
        path.symlink_to(source)
    else:
        name = {"extra": "extra.so", "bytecode": "__pycache__/foo.pyc", "pth": "external.pth"}[
            mutation
        ]
        extra = wheel.root / name
        extra.parent.mkdir(exist_ok=True)
        extra.write_bytes(b"extra content")
    with pytest.raises(ValueError, match="[Ww]heel"):
        wheel.verify()


def test_reject_path_shadow_and_unreviewed_environment(wheel, tmp_path):
    package = wheel.root / "triton"
    modules = {
        "triton": SimpleNamespace(__file__=str(package / "__init__.py"), __path__=[str(package)]),
        "triton._C.native": SimpleNamespace(__file__=str(package / "_C/native.so")),
    }
    paths = (str(wheel.root),)
    verify_imports((wheel,), modules, paths, paths)
    with pytest.raises(ValueError, match="import path"):
        verify_imports((wheel,), modules, (str(tmp_path), *paths), paths)
    modules["triton"].__file__ = str(tmp_path / "__init__.py")
    with pytest.raises(ValueError, match="import origin"):
        verify_imports((wheel,), modules, paths, paths)
    frozen = {"TRITON_BACKENDS_IN_TREE": "1", "CUDA_VISIBLE_DEVICES": ""}
    verify_environment(frozen, frozen)
    with pytest.raises(ValueError, match="environment"):
        verify_environment({**frozen, "PTXAS_OPTIONS": "-g"}, frozen)
    with pytest.raises(ValueError, match="unreviewed override"):
        verify_environment({"PYTHONPATH": str(tmp_path)}, {"PYTHONPATH": str(tmp_path)})


def test_reject_two_assemblers_and_detect_boundary_changes(tmp_path):
    tool = tmp_path / "ptxas"
    tool.write_bytes(b'#!/bin/sh\nprintf full\nprintf " version" >&2\n')
    tool.chmod(0o700)
    pin = PtxasPin(tool, hashlib.sha256(tool.read_bytes()).hexdigest(), b"full version", "sm_89")
    before = observe_ptxas(pin, tool, tool)
    with pytest.raises(ValueError, match="same frozen"):
        observe_ptxas(pin, tool, tmp_path / "different")
    with pytest.raises(ValueError, match="complete ptxas version"):
        observe_ptxas(replace(pin, version_output=b"short"), tool, tool)
    replacement = tmp_path / "replacement"
    replacement.write_bytes(tool.read_bytes())
    replacement.chmod(0o700)
    replacement.replace(tool)
    after = observe_ptxas(pin, tool, tool)
    with pytest.raises(ValueError, match="identities changed"):
        require_unchanged_toolchain(before, after)


@pytest.mark.parametrize("mutation", ["missing-row", "wrong-size", "wrong-digest"])
def test_reject_inconsistent_wheel_record(wheel, tmp_path, mutation):
    source = tmp_path / "bad.whl"
    with ZipFile(wheel.archive) as original, ZipFile(source, "w") as changed:
        for member in original.infolist():
            raw = original.read(member)
            if member.filename.endswith("/RECORD"):
                lines = raw.splitlines(keepends=True)
                if mutation == "missing-row":
                    del lines[0]
                elif mutation == "wrong-size":
                    lines[0] = lines[0].rsplit(b",", 1)[0] + b",0\r\n"
                else:
                    lines[0] = lines[0].replace(b"sha256=", b"sha256=A")
                raw = b"".join(lines)
            changed.writestr(member, raw)
    pin = replace(wheel, archive=source, sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="RECORD"):
        pin.verify()


def test_dedicated_startup_checks_isolation_and_empty_cache(tmp_path):
    flags = SimpleNamespace(isolated=True, no_site=True, dont_write_bytecode=True)
    environment = {"TRITON_BACKENDS_IN_TREE": "1", "CUDA_VISIBLE_DEVICES": ""}
    for key in ("HOME", "TMPDIR", "TRITON_CACHE_DIR"):
        path = tmp_path / key
        path.mkdir(mode=0o700)
        environment[key] = str(path)
    paths = (str(tmp_path),)
    verify_startup(flags, environment, dict(environment), paths, paths)
    flags.no_site = False
    with pytest.raises(ValueError, match="dedicated Python"):
        verify_startup(flags, environment, dict(environment), paths, paths)
    flags.no_site = True
    (Path(environment["TRITON_CACHE_DIR"]) / "unreviewed").touch()
    with pytest.raises(ValueError, match="TRITON_CACHE_DIR"):
        verify_startup(flags, environment, dict(environment), paths, paths)


def test_reviewed_distribution_version_is_required(wheel):
    with pytest.raises(ValueError, match="audited identity"):
        replace(wheel, version="3.9.1").verify()


def test_native_boundary_check_detects_change(wheel, tmp_path):
    native = tmp_path / "library.so"
    native.write_bytes(b"original")
    pins = (NativePin(native, hashlib.sha256(native.read_bytes()).hexdigest()),)
    paths = (str(wheel.root),)
    modules = {
        name: SimpleNamespace(
            __file__=str(wheel.root / path), __path__=[str(wheel.root / "triton")]
        )
        for name, path in wheel.module_files
    }
    frozen = {"TRITON_BACKENDS_IN_TREE": "1", "CUDA_VISIBLE_DEVICES": ""}
    before = verify_toolchain((wheel,), modules, paths, paths, dict(frozen), frozen, (), pins)
    assert before == verify_toolchain(
        (wheel,), modules, paths, paths, dict(frozen), frozen, (), pins
    )
    native.write_bytes(b"modified")
    with pytest.raises(ValueError, match="Native toolchain file"):
        verify_toolchain((wheel,), modules, paths, paths, dict(frozen), frozen, (), pins)

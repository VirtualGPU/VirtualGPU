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


def _wheel(directory, distribution, version, module):
    files = {f"{module}/__init__.py": b"value = 1\n"}
    files[f"{distribution}-{version}.dist-info/METADATA"] = (
        f"Name: {distribution}\nVersion: {version}\n".encode()
    )
    record = f"{distribution}-{version}.dist-info/RECORD"
    rows = io.StringIO()
    writer = csv.writer(rows)
    writer.writerows(
        (name, f"sha256={_encoded(hashlib.sha256(raw).digest())}", len(raw))
        for name, raw in files.items()
    )
    writer.writerow((record, "", ""))
    files[record] = rows.getvalue().encode()
    root = directory / f"{distribution}-unpacked"
    archive = directory / f"{distribution}.whl"
    with ZipFile(archive, "w") as handle:
        for name, raw in files.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
            entry = ZipInfo(name)
            entry.external_attr = (stat.S_IFREG | 0o644) << 16
            handle.writestr(entry, raw)
    return archive, root


@pytest.fixture
def bound_toolchain(tmp_path):
    """A complete synthetic expectation, private binding and matching process state."""
    import base64
    import json

    from validation.v03_toolchain import STARTUP_FLAGS

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    wheels, modules, expected, local = {}, {}, [], []
    for distribution, module in (("numpy", "numpy"), ("triton", "triton"), ("core", "virtualgpu")):
        archive, root = _wheel(tmp_path, distribution, "1.0", module)
        wheels[distribution] = archive, root
        package = root / module
        modules[module] = SimpleNamespace(
            __file__=str(package / "__init__.py"), __path__=[str(package)]
        )
        row = {
            "distribution": distribution,
            "archive": str(archive),
            "root": str(root),
            "modules": [[module, f"{module}/__init__.py"]],
        }
        if distribution == "core":
            core = {**row, "version": "1.0"}
        else:
            local.append(row)
            expected.append(
                {"distribution": distribution, "version": "1.0", "sha256": digest(archive)}
            )
    assemblers, selected, assembler_rows = [], {}, []
    for target, basename in (("sm_121", "ptxas-blackwell"), ("sm_89", "ptxas")):
        tool = tmp_path / target / basename
        tool.parent.mkdir()
        tool.write_bytes(f"#!/bin/sh\nprintf '{basename} 1.0'\n".encode())
        tool.chmod(0o700)
        output = f"{basename} 1.0".encode()
        assemblers.append(
            {
                "target": target,
                "basename": basename,
                "sha256": digest(tool),
                "version_output_sha256": hashlib.sha256(output).hexdigest(),
            }
        )
        assembler_rows.append(
            {
                "target": target,
                "path": str(tool),
                "version_output": base64.b64encode(output).decode(),
            }
        )
        selected[target] = (tool, tool)
    interpreter = tmp_path / "python"
    interpreter.write_bytes(b"interpreter")
    private = {}
    for key in ("HOME", "TMPDIR", "TRITON_CACHE_DIR"):
        (tmp_path / key).mkdir(mode=0o700)
        private[key] = str(tmp_path / key)
    private["PATH"] = str(tmp_path / "sm_89")
    expectation = {
        "status": "prediction_toolchain_expected",
        "python": {"implementation": "cpython", "version": "3.12.3"},
        "startup_flags": STARTUP_FLAGS,
        "wheels": expected,
        "assemblers": assemblers,
        "native_files": [{"role": "interpreter", "sha256": digest(interpreter)}],
        "environment": PUBLIC_ENVIRONMENT,
    }
    paths = [str(root) for _, root in wheels.values()]
    binding = {
        "nonce": "ab" * 16,
        "wheels": local,
        "core": core,
        "import_paths": paths,
        "assemblers": assembler_rows,
        "native_files": [{"role": "interpreter", "path": str(interpreter)}],
        "environment": private,
    }
    runtime = SimpleNamespace(
        flags=SimpleNamespace(isolated=1, no_site=1, dont_write_bytecode=1),
        environment={**PUBLIC_ENVIRONMENT, **private},
        import_paths=paths,
        modules=modules,
        implementation="cpython",
        version="3.12.3",
        executable=str(interpreter),
        assemblers=selected,
    )
    return expectation, binding, runtime, (lambda record: json.dumps(record).encode())


PUBLIC_ENVIRONMENT = {
    "CUDA_VISIBLE_DEVICES": "",
    "LANG": "fixture-language",
    "LC_ALL": "fixture-locale",
    "TRITON_BACKENDS_IN_TREE": "1",
    "TZ": "fixture-zone",
}
IDENTITY = {
    "revision": "1" * 40,
    "tag_object": "2" * 40,
    "build": {"commit": "1" * 40, "dirty": False, "result_class": "formal"},
}


def test_matching_toolchain_produces_a_receipt_without_private_values(tmp_path, bound_toolchain):
    from validation.v03_toolchain import (
        load_expectation,
        load_private_binding,
        observe_boundary,
        toolchain_receipt,
        verify_receipt,
    )

    expectation, binding, runtime, encode = bound_toolchain
    public_raw, private_raw = encode(expectation), encode(binding)
    public = load_expectation(public_raw)
    toolchain = load_private_binding(private_raw, public)
    before, core = observe_boundary(public, toolchain, runtime)
    after, core_after = observe_boundary(public, toolchain, runtime)
    require_unchanged_toolchain((before, core), (after, core_after))
    assert core == hashlib.sha256(Path(binding["core"]["archive"]).read_bytes()).hexdigest()
    receipt = toolchain_receipt(public_raw, private_raw, "3" * 64, IDENTITY, core)
    assert verify_receipt(receipt, public_raw, IDENTITY) == receipt
    published = encode(receipt).decode()
    assert str(tmp_path) not in published and binding["nonce"] not in published
    assert receipt["private_binding_sha256"] == hashlib.sha256(private_raw).hexdigest()
    for change in (
        {"extra": "/private/path"},
        {"observed": {**receipt["observed"], "wheels": []}},
        {"build": {**IDENTITY["build"], "dirty": True}},
        {"boundary_checks": {"before": "matched"}},
        {"core_wheel_sha256": "unknown"},
        {"expectation_sha256": "4" * 64},
    ):
        with pytest.raises(ValueError, match="Toolchain receipt"):
            verify_receipt({**receipt, **change}, public_raw, IDENTITY)
    with pytest.raises(ValueError, match="Toolchain receipt"):
        verify_receipt(receipt, public_raw, {**IDENTITY, "tag_object": "5" * 40})


@pytest.mark.parametrize(
    "change",
    (
        "unknown-field",
        "status",
        "missing-time-zone",
        "visible-device",
        "startup",
        "unsorted-wheels",
        "duplicate-wheel",
        "short-digest",
        "missing-target",
        "no-interpreter",
        "path-field",
    ),
)
def test_expectation_with_unreviewed_content_is_rejected(bound_toolchain, change):
    from validation.v03_toolchain import load_expectation

    expectation, _, _, encode = bound_toolchain
    if change == "unknown-field":
        expectation["hostname"] = "fixture"
    if change == "status":
        expectation["status"] = "fixture"
    if change == "missing-time-zone":
        expectation["environment"] = {
            key: value for key, value in expectation["environment"].items() if key != "TZ"
        }
    if change == "visible-device":
        expectation["environment"] = {**expectation["environment"], "CUDA_VISIBLE_DEVICES": "0"}
    if change == "startup":
        expectation["startup_flags"] = {**expectation["startup_flags"], "no_site": False}
    if change == "unsorted-wheels":
        expectation["wheels"].reverse()
    if change == "duplicate-wheel":
        expectation["wheels"].append(expectation["wheels"][-1])
    if change == "short-digest":
        expectation["wheels"][0]["sha256"] = "abc"
    if change == "missing-target":
        expectation["assemblers"].pop()
    if change == "no-interpreter":
        expectation["native_files"][0]["role"] = "loader"
    if change == "path-field":
        expectation["wheels"][0]["archive"] = "/private/wheel"
    with pytest.raises(ValueError, match="expectation|Wheels|Assemblers|Native|CUDA"):
        load_expectation(encode(expectation))


@pytest.mark.parametrize("raw", (b"", b"[]", b'{"status": 1, "status": 2}', b'{"status": NaN}'))
def test_expectation_requires_strict_json(raw):
    from validation.v03_toolchain import load_expectation

    with pytest.raises(ValueError):
        load_expectation(raw)


@pytest.mark.parametrize(
    "change",
    ("nonce", "extra-wheel", "role", "version-output", "environment", "modules", "core"),
)
def test_private_binding_must_cover_exactly_the_expectation(bound_toolchain, change):
    from validation.v03_toolchain import load_expectation, load_private_binding

    expectation, binding, _, encode = bound_toolchain
    if change == "nonce":
        binding["nonce"] = "ab"
    if change == "extra-wheel":
        binding["wheels"].append({**binding["wheels"][0], "distribution": "zzz"})
    if change == "role":
        binding["native_files"][0]["role"] = "loader"
    if change == "version-output":
        binding["assemblers"][0]["version_output"] = "b3RoZXI="
    if change == "environment":
        binding["environment"]["LD_PRELOAD"] = "/private/library.so"
    if change == "modules":
        binding["wheels"][0]["modules"] = [["numpy"]]
    if change == "core":
        del binding["core"]["version"]
    with pytest.raises(ValueError, match="Private toolchain binding"):
        load_private_binding(encode(binding), load_expectation(encode(expectation)))


@pytest.mark.parametrize(
    "change", ("flags", "version", "executable", "environment", "assembler", "wheel", "core")
)
def test_process_that_differs_from_the_expectation_is_rejected(tmp_path, bound_toolchain, change):
    from validation.v03_toolchain import load_expectation, load_private_binding, observe_boundary

    expectation, binding, runtime, encode = bound_toolchain
    public = load_expectation(encode(expectation))
    toolchain = load_private_binding(encode(binding), public)
    if change == "flags":
        runtime.flags.no_site = 0
    if change == "version":
        runtime.version = "3.12.9"
    if change == "executable":
        runtime.executable = str(tmp_path / "other-python")
    if change == "environment":
        runtime.environment["PTXAS_OPTIONS"] = "-g"
    if change == "assembler":
        runtime.assemblers["sm_89"] = (tmp_path / "elsewhere", tmp_path / "elsewhere")
    if change == "wheel":
        Path(binding["wheels"][0]["archive"]).write_bytes(b"replaced")
    if change == "core":
        (Path(binding["core"]["root"]) / "virtualgpu/extra.py").write_bytes(b"unreviewed")
    with pytest.raises(ValueError):
        observe_boundary(public, toolchain, runtime)

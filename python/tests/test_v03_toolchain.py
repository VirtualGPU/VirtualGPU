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


SENTINEL = "private-sentinel"
STARTUP = {"isolated": True, "no_site": True, "dont_write_bytecode": True}
PUBLIC_ENVIRONMENT = {
    "CUDA_VISIBLE_DEVICES": "",
    "LANG": "C.UTF-8",
    "LC_ALL": "C.UTF-8",
    "TRITON_BACKENDS_IN_TREE": "1",
    "TZ": "UTC",
}
REVIEWED = ("validation/v03_forecast.py",)
IDENTITY = {
    "revision": "1" * 40,
    "tag_object": "2" * 40,
    "build": {"commit": "1" * 40, "dirty": False, "result_class": "formal"},
}


def _wheel(directory, distribution, version, files):
    files = dict(files)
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


def _module(path, package=False):
    module = SimpleNamespace(__file__=str(path), __spec__=SimpleNamespace(origin=str(path)))
    if package:
        module.__path__ = [str(path.parent)]
    return module


@pytest.fixture
def bound_toolchain(tmp_path, monkeypatch):
    """A complete synthetic expectation, private binding and matching process state."""
    import base64
    import json

    from validation import v03_toolchain

    tmp_path = tmp_path / SENTINEL
    tmp_path.mkdir()
    monkeypatch.setattr(v03_toolchain, "REPO_ROOT", tmp_path / "checkout")
    monkeypatch.setattr(v03_toolchain, "SCORE_CODE", REVIEWED)

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    layout = {
        "numpy": {"numpy/__init__.py": b"value = 1\n", "numpy/linalg.py": b"value = 2\n"},
        "triton": {"triton/__init__.py": b"value = 1\n"},
        "virtualgpu": {"virtualgpu/__init__.py": b"", "virtualgpu/_core.abi3.so": b"native"},
    }
    bound = {
        "numpy": [["numpy", "numpy/__init__.py"]],
        "triton": [["triton", "triton/__init__.py"]],
        "virtualgpu": [
            ["virtualgpu", "virtualgpu/__init__.py"],
            ["virtualgpu._core", "virtualgpu/_core.abi3.so"],
        ],
    }
    modules, expected, local, paths = {}, [], [], []
    for distribution, files in layout.items():
        archive, root = _wheel(tmp_path, distribution, "1.0", files)
        paths.append(str(root))
        for name in files:
            dotted = name.removesuffix(".py").removesuffix(".abi3.so").replace("/", ".")
            package = dotted.endswith(".__init__")
            modules[dotted.removesuffix(".__init__")] = _module(root / name, package)
        row = {
            "distribution": distribution,
            "archive": str(archive),
            "root": str(root),
            "modules": bound[distribution],
        }
        if distribution == "virtualgpu":
            core = {**row, "version": "1.0"}
        else:
            local.append(row)
            expected.append(
                {"distribution": distribution, "version": "1.0", "sha256": digest(archive)}
            )
    repository, library = tmp_path / "checkout", tmp_path / "lib"
    for path in (repository / REVIEWED[0], library / "json/__init__.py", library / "os.py"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
    modules["validation.v03_forecast"] = _module(repository / REVIEWED[0])
    modules["json"] = _module(library / "json/__init__.py", True)
    modules["os"] = SimpleNamespace(
        __file__=str(library / "os.py"), __spec__=SimpleNamespace(origin="frozen")
    )
    modules["sys"] = SimpleNamespace(__spec__=SimpleNamespace(origin="built-in"))
    assemblers, selected, assembler_rows = [], {}, []
    for target, basename in (("sm_121", "ptxas-blackwell"), ("sm_89", "ptxas")):
        tool = tmp_path / target / basename
        tool.parent.mkdir()
        tool.write_bytes(f"#!/bin/sh\nprintf '{basename} {SENTINEL}'\n".encode())
        tool.chmod(0o700)
        output = f"{basename} {SENTINEL}".encode()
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
        "startup_flags": dict(STARTUP),
        "wheels": expected,
        "assemblers": assemblers,
        "native_files": [{"role": "interpreter", "sha256": digest(interpreter)}],
        "environment": dict(PUBLIC_ENVIRONMENT),
    }
    binding = {
        "nonce": "ab" * 16,
        "wheels": local,
        "core": core,
        "import_paths": paths,
        "assemblers": assembler_rows,
        "native_files": [{"role": "interpreter", "path": str(interpreter)}],
        "environment": private,
        "standard_library": [str(library)],
    }
    runtime = SimpleNamespace(
        flags=SimpleNamespace(isolated=1, no_site=1, dont_write_bytecode=1),
        environment={**PUBLIC_ENVIRONMENT, **private},
        import_paths=list(paths),
        modules=modules,
        implementation="cpython",
        version="3.12.3",
        executable=str(interpreter),
        standard_library=[str(library)],
        assemblers=selected,
    )
    return expectation, binding, runtime, (lambda record: json.dumps(record).encode())


def CHECKOUT(binding):
    return Path(binding["standard_library"][0]).parent / "checkout"


def _loaded(bound_toolchain):
    from validation.v03_toolchain import load_expectation, load_private_binding

    expectation, binding, runtime, encode = bound_toolchain
    public = load_expectation(encode(expectation))
    return public, load_private_binding(encode(binding), public), runtime


def test_matching_toolchain_produces_a_receipt_without_private_values(bound_toolchain):
    from validation.v03_toolchain import observe_boundary, toolchain_receipt, verify_receipt

    expectation, binding, runtime, encode = bound_toolchain
    public_raw, private_raw = encode(expectation), encode(binding)
    public, toolchain, _ = _loaded(bound_toolchain)
    before = observe_boundary(public, toolchain, runtime)
    require_unchanged_toolchain(before, observe_boundary(public, toolchain, runtime))
    core = before[1]
    assert core == hashlib.sha256(Path(binding["core"]["archive"]).read_bytes()).hexdigest()
    receipt = toolchain_receipt(public_raw, private_raw, "3" * 64, IDENTITY, core)
    assert verify_receipt(receipt, public_raw, IDENTITY) == receipt
    published = encode(receipt).decode()
    assert SENTINEL not in published and binding["nonce"] not in published
    assert receipt["private_binding_sha256"] == hashlib.sha256(private_raw).hexdigest()
    flags = {**receipt["observed"]["startup_flags"], "no_site": 1}
    for change in (
        {"extra": "/private/path"},
        {"observed": {**receipt["observed"], "wheels": []}},
        {"observed": {**receipt["observed"], "startup_flags": flags}},
        {"build": {**IDENTITY["build"], "dirty": True}},
        {"build": {**IDENTITY["build"], "dirty": 0}},
        {"build": {**IDENTITY["build"], "path": "/private/build"}},
        {"build": "formal"},
        {"boundary_checks": {"before": "matched"}},
        {"core_wheel_sha256": "unknown"},
        {"authorization_sha256": "/private/authorization"},
        {"expectation_sha256": "4" * 64},
    ):
        with pytest.raises(ValueError, match="Toolchain receipt"):
            verify_receipt({**receipt, **change}, public_raw, IDENTITY)
    invalid = (
        {**IDENTITY, "tag_object": "/private/tag"},
        {**IDENTITY, "build": {**IDENTITY["build"], "dirty": 0}},
    )
    for identity in ({**IDENTITY, "tag_object": "5" * 40}, *invalid):
        with pytest.raises(ValueError, match="Toolchain receipt"):
            verify_receipt(receipt, public_raw, identity)
    for identity in invalid:
        with pytest.raises(ValueError, match="Toolchain receipt"):
            toolchain_receipt(public_raw, private_raw, "3" * 64, identity, core)
    with pytest.raises(ValueError, match="Toolchain receipt"):
        toolchain_receipt(public_raw, private_raw, "/private/authorization", IDENTITY, core)


@pytest.mark.parametrize(
    "change",
    (
        "unknown-field",
        "status",
        "time-zone",
        "locale",
        "visible-device",
        "startup-off",
        "startup-integer",
        "startup-extra",
        "implementation",
        "python-version-text",
        "unsorted-wheels",
        "duplicate-wheel",
        "short-digest",
        "uppercase-digest",
        "missing-target",
        "role-unregistered",
        "role-path",
        "role-control",
        "distribution-path",
        "distribution-control",
        "version-path",
        "version-text",
        "path-field",
        "integer-version",
    ),
)
def test_expectation_with_unreviewed_content_is_rejected(bound_toolchain, change):
    from validation.v03_toolchain import load_expectation

    expectation, _, _, encode = bound_toolchain
    environment, flags = expectation["environment"], expectation["startup_flags"]
    wheel, native = expectation["wheels"][0], expectation["native_files"][0]
    if change == "unknown-field":
        expectation["hostname"] = "fixture"
    if change == "status":
        expectation["status"] = "fixture"
    if change == "time-zone":
        environment["TZ"] = "Local/Zone"
    if change == "locale":
        environment["LANG"] = "C"
    if change == "visible-device":
        environment["CUDA_VISIBLE_DEVICES"] = "0"
    if change == "startup-off":
        flags["no_site"] = False
    if change == "startup-integer":
        flags["isolated"] = 1
    if change == "startup-extra":
        flags["safe_path"] = True
    if change == "implementation":
        expectation["python"]["implementation"] = "/opt/private/python"
    if change == "python-version-text":
        expectation["python"]["version"] = "3.12.3 (main)"
    if change == "unsorted-wheels":
        expectation["wheels"].reverse()
    if change == "duplicate-wheel":
        expectation["wheels"].append(expectation["wheels"][-1])
    if change == "short-digest":
        wheel["sha256"] = "abc"
    if change == "uppercase-digest":
        wheel["sha256"] = wheel["sha256"].upper().replace("0", "A")
    if change == "missing-target":
        expectation["assemblers"].pop()
    if change == "role-unregistered":
        native["role"] = "loader"
    if change == "role-path":
        expectation["native_files"].insert(0, {**native, "role": "/private/lib/libm.so.6"})
    if change == "role-control":
        native["role"] = "interpreter\n"
    if change == "distribution-path":
        wheel["distribution"] = "/private/wheels/numpy"
    if change == "distribution-control":
        wheel["distribution"] = "num\x1bpy"
    if change == "version-path":
        wheel["version"] = "1.0/../private"
    if change == "version-text":
        wheel["version"] = "built on a private host"
    if change == "path-field":
        wheel["archive"] = "/private/wheel"
    if change == "integer-version":
        wheel["version"] = 1
    with pytest.raises(ValueError, match="expectation|Wheels|Assemblers|Native") as caught:
        load_expectation(encode(expectation))
    assert "/private" not in str(caught.value)


@pytest.mark.parametrize(
    "raw",
    (b"", b"[]", b'{"status": 1, "status": 2}', b'{"status": NaN}', b'{"status": 1e999}'),
)
def test_expectation_requires_strict_json(raw):
    from validation.v03_toolchain import load_expectation

    with pytest.raises(ValueError):
        load_expectation(raw)


@pytest.mark.parametrize(
    "change",
    (
        "nonce",
        "extra-wheel",
        "role",
        "version-output",
        "environment",
        "modules-empty",
        "modules-short",
        "modules-duplicate",
        "module-name",
        "core-field",
        "core-without-native",
        "core-modules-empty",
        "import-path-empty",
        "import-path-duplicate",
        "import-path-relative",
        "import-paths-none",
        "library-empty",
        "library-relative",
        "space-in-archive",
        "quote-in-root",
        "comma-in-assembler",
        "unicode-in-native",
        "dot-segment-in-import-path",
        "double-slash-in-library",
        "trailing-slash-in-home",
        "colon-in-cache",
        "relative-entry-in-path-list",
    ),
)
def test_private_binding_must_cover_exactly_the_expectation(bound_toolchain, change):
    from validation.v03_toolchain import load_expectation, load_private_binding

    expectation, binding, _, encode = bound_toolchain
    wheel, core, paths = binding["wheels"][0], binding["core"], binding["import_paths"]
    if change == "nonce":
        binding["nonce"] = "ab"
    if change == "extra-wheel":
        binding["wheels"].append({**wheel, "distribution": "zzz"})
    if change == "role":
        binding["native_files"][0]["role"] = "loader"
    if change == "version-output":
        binding["assemblers"][0]["version_output"] = "b3RoZXI="
    if change == "environment":
        binding["environment"]["LD_PRELOAD"] = "/private/library.so"
    if change == "modules-empty":
        wheel["modules"] = []
    if change == "modules-short":
        wheel["modules"] = [["numpy"]]
    if change == "modules-duplicate":
        wheel["modules"] = wheel["modules"] * 2
    if change == "module-name":
        wheel["modules"] = [["/private/numpy", "numpy/__init__.py"]]
    if change == "core-field":
        del core["version"]
    if change == "core-without-native":
        core["modules"] = core["modules"][:1]
    if change == "core-modules-empty":
        core["modules"] = []
    if change == "import-path-empty":
        paths.append("")
    if change == "import-path-duplicate":
        paths.append(paths[0])
    if change == "import-path-relative":
        paths[0] = "relative/root"
    if change == "import-paths-none":
        paths.clear()
    if change == "library-empty":
        binding["standard_library"] = []
    if change == "library-relative":
        binding["standard_library"] = ["lib"]
    if change == "space-in-archive":
        wheel["archive"] = "/srv/my wheels/numpy.whl"
    if change == "quote-in-root":
        core["root"] = "/srv/it's/unpacked"
    if change == "comma-in-assembler":
        binding["assemblers"][0]["path"] = "/srv/a,b/ptxas-blackwell"
    if change == "unicode-in-native":
        binding["native_files"][0]["path"] = "/srv/pyth\u00f6n"
    if change == "dot-segment-in-import-path":
        paths[0] = "/srv/a/../b"
    if change == "double-slash-in-library":
        binding["standard_library"] = ["/usr//lib"]
    if change == "trailing-slash-in-home":
        binding["environment"]["HOME"] = "/srv/home/"
    if change == "colon-in-cache":
        binding["environment"]["TRITON_CACHE_DIR"] = "/srv/cache:other"
    if change == "relative-entry-in-path-list":
        binding["environment"]["PATH"] = "/usr/bin:bin"
    with pytest.raises(ValueError, match="Private toolchain binding") as caught:
        load_private_binding(encode(binding), load_expectation(encode(expectation)))
    assert "/private" not in str(caught.value) and SENTINEL not in str(caught.value)


@pytest.mark.parametrize(
    ("change", "rule"),
    (
        ("flags", "interpreter"),
        ("flag-two", "interpreter"),
        ("version", "interpreter"),
        ("executable", "interpreter"),
        ("standard-library-elsewhere", "interpreter"),
        ("standard-library-extra", "interpreter"),
        ("environment", "environment"),
        ("wheel-archive", "wheels"),
        ("wheel-missing", "wheels"),
        ("core-extra-file", "wheels"),
        ("import-path-added", "wheel-modules"),
        ("import-path-repeated", "wheel-modules"),
        ("bound-module-elsewhere", "wheel-modules"),
        ("bound-module-not-loaded", "wheel-modules"),
        ("core-not-loaded", "wheel-modules"),
        ("module-outside", "loaded-modules"),
        ("module-unreviewed-source", "loaded-modules"),
        ("module-site-packages", "loaded-modules"),
        ("module-symlink", "loaded-modules"),
        ("module-relative", "loaded-modules"),
        ("module-namespace", "loaded-modules"),
        ("module-without-origin", "loaded-modules"),
        ("module-not-in-wheel", "wheel-modules"),
        ("assembler-selected", "assemblers"),
        ("assembler-output", "assemblers"),
        ("native-changed", "native-files"),
    ),
)
def test_process_that_differs_from_the_expectation_is_rejected(bound_toolchain, change, rule):
    from validation.v03_toolchain import ToolchainMismatch, observe_boundary

    _, binding, _, _ = bound_toolchain
    public, toolchain, runtime = _loaded(bound_toolchain)
    root = CHECKOUT(binding).parent
    library = Path(binding["standard_library"][0])
    modules = runtime.modules
    if change == "flags":
        runtime.flags.no_site = 0
    if change == "flag-two":
        runtime.flags.isolated = 2
    if change == "version":
        runtime.version = "3.12.9"
    if change == "executable":
        runtime.executable = str(root / "other-python")
    if change == "standard-library-elsewhere":
        runtime.standard_library = [str(root / "other-lib")]
    if change == "standard-library-extra":
        runtime.standard_library.append(str(root / "lib-dynload"))
    if change == "environment":
        runtime.environment["PTXAS_OPTIONS"] = "-g"
    if change == "wheel-archive":
        Path(binding["wheels"][0]["archive"]).write_bytes(b"replaced")
    if change == "wheel-missing":
        Path(binding["wheels"][0]["archive"]).unlink()
    if change == "core-extra-file":
        (Path(binding["core"]["root"]) / "virtualgpu/extra.py").write_bytes(b"unreviewed")
    if change == "import-path-added":
        runtime.import_paths.insert(0, str(root))
    if change == "import-path-repeated":
        runtime.import_paths.append(runtime.import_paths[0])
    if change == "bound-module-elsewhere":
        (root / "numpy").mkdir()
        (root / "numpy/__init__.py").write_bytes(b"")
        modules["numpy"] = _module(root / "numpy/__init__.py", True)
    if change == "bound-module-not-loaded":
        del modules["triton"]
    if change == "core-not-loaded":
        del modules["virtualgpu._core"]
    if change == "module-outside":
        (root / "helper.py").write_bytes(b"")
        modules["helper"] = _module(root / "helper.py")
    if change == "module-unreviewed-source":
        path = CHECKOUT(binding) / "validation/unreviewed.py"
        path.write_bytes(b"")
        modules["validation.unreviewed"] = _module(path)
    if change == "module-site-packages":
        path = library / "site-packages/extra/__init__.py"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"")
        modules["extra"] = _module(path, True)
    if change == "module-symlink":
        (library / "alias.py").symlink_to(library / "os.py")
        modules["alias"] = _module(library / "alias.py")
    if change == "module-relative":
        modules["relative"] = SimpleNamespace(__file__="os.py", __spec__=None)
    if change == "module-namespace":
        modules["space"] = SimpleNamespace(
            __path__=[str(library)], __spec__=SimpleNamespace(origin=None)
        )
    if change == "module-without-origin":
        modules["unknown"] = SimpleNamespace()
    if change == "module-not-in-wheel":
        path = Path(binding["wheels"][0]["root"]) / "numpy/linalg.py"
        modules["numpy.other"] = _module(path.with_name("missing.py"))
    if change == "assembler-selected":
        runtime.assemblers["sm_89"] = (root / "elsewhere", root / "elsewhere")
    if change == "assembler-output":
        tool = Path(binding["assemblers"][0]["path"])
        tool.write_bytes(tool.read_bytes())
        tool.write_bytes(b"#!/bin/sh\nprintf 'raw tool output'\n")
    if change == "native-changed":
        Path(binding["native_files"][0]["path"]).write_bytes(b"other interpreter")
    with pytest.raises(ToolchainMismatch) as caught:
        observe_boundary(public, toolchain, runtime)
    assert str(caught.value) == f"Prediction toolchain check failed: {rule}"
    assert caught.value.__cause__ is None and caught.value.__suppress_context__
    assert caught.value.detail is not None


def test_empty_module_binding_cannot_hide_a_package_loaded_elsewhere(bound_toolchain):
    """An earlier binding with no modules let a loaded package come from any directory."""
    from validation.v03_toolchain import (
        ToolchainMismatch,
        load_expectation,
        load_private_binding,
        observe_boundary,
    )

    expectation, binding, runtime, encode = bound_toolchain
    public = load_expectation(encode(expectation))
    unbound = {**binding, "wheels": [{**wheel, "modules": []} for wheel in binding["wheels"]]}
    with pytest.raises(ValueError, match="registered module files"):
        load_private_binding(encode(unbound), public)
    _, toolchain, _ = _loaded(bound_toolchain)
    outside = CHECKOUT(binding).parent / "outside/triton/__init__.py"
    outside.parent.mkdir(parents=True)
    outside.write_bytes(b"")
    runtime.modules["triton.runtime"] = _module(outside)
    with pytest.raises(ToolchainMismatch, match="wheel-modules"):
        observe_boundary(public, toolchain, runtime)


@pytest.mark.parametrize("target", ("wheel-member", "wheel-archive", "assembler", "native"))
def test_same_bytes_in_a_replaced_file_change_the_boundary_identity(bound_toolchain, target):
    from validation.v03_toolchain import observe_boundary

    _, binding, _, _ = bound_toolchain
    public, toolchain, runtime = _loaded(bound_toolchain)
    before = observe_boundary(public, toolchain, runtime)
    path = {
        "wheel-member": Path(binding["wheels"][0]["root"]) / "numpy/linalg.py",
        "wheel-archive": Path(binding["core"]["archive"]),
        "assembler": Path(binding["assemblers"][1]["path"]),
        "native": Path(binding["native_files"][0]["path"]),
    }[target]
    copy = path.with_name(path.name + ".copy")
    copy.write_bytes(path.read_bytes())
    copy.chmod(path.stat().st_mode)
    copy.replace(path)
    after = observe_boundary(public, toolchain, runtime)
    with pytest.raises(ValueError, match="identities changed"):
        require_unchanged_toolchain(before, after)


@pytest.mark.parametrize("record", ("expectation", "binding"))
@pytest.mark.parametrize("encoding", ("bom", "utf-16", "utf-16-le", "utf-32-be", "surrogate"))
def test_toolchain_records_must_be_strict_utf8(bound_toolchain, record, encoding):
    from validation.v03_toolchain import load_expectation, load_private_binding

    expectation, binding, _, encode = bound_toolchain
    public = load_expectation(encode(expectation))
    load_private_binding(encode(binding), public)
    raw = encode(expectation if record == "expectation" else binding)
    if encoding == "bom":
        raw = b"\xef\xbb\xbf" + raw
    elif encoding == "surrogate":
        raw = raw.replace(b'"status"', b'"st\xed\xa0\x80"').replace(b'"nonce"', b'"n\xed\xa0\x80"')
    else:
        raw = raw.decode().encode(encoding)
    with pytest.raises(ValueError, match="Invalid JSON"):
        if record == "expectation":
            load_expectation(raw)
        else:
            load_private_binding(raw, public)


PATH_FIELDS = (
    "wheel-archive",
    "wheel-root",
    "core-archive",
    "core-root",
    "import-path",
    "assembler",
    "native",
    "HOME",
    "TMPDIR",
    "TRITON_CACHE_DIR",
    "PATH-first",
    "PATH-last",
    "standard-library",
)
BAD_SPELLINGS = {
    "double-slash": "/fixture//payload",
    "leading-double-slash": "//fixture/payload",
    "dot-level": "/fixture/./payload",
    "parent-level": "/fixture/../payload",
    "trailing-slash": "/fixture/payload/",
    "trailing-dot-level": "/fixture/payload/.",
    "root-only": "/",
    "relative": "fixture/payload",
    "empty": "",
    "space": "/fixture/pay load",
    "non-ascii": "/fixture/paýload",
    "control": "/fixture/pay\x1fload",
    "newline": "/fixture/payload\n",
    "comma": "/fixture/pay,load",
    "colon": "/fixture/pay:load",
    "quote": "/fixture/pay'load",
    "backslash": "/fixture/pay\\load",
    "leading-plus": "/fixture/+payload",
    "leading-hyphen": "/fixture/-payload",
    "leading-hyphen-first-level": "/-fixture/payload",
}
GOOD_SPELLINGS = ("/fixture/payload", "/fixture/.cache/pay_load", "/f/a+b/c-d/e.f", "/0/1.2-3+4")


def _set_path(binding, field, value):
    if field.startswith("wheel-"):
        binding["wheels"][0][field.removeprefix("wheel-")] = value
    elif field.startswith("core-"):
        binding["core"][field.removeprefix("core-")] = value
    elif field == "import-path":
        binding["import_paths"][1] = value
    elif field == "assembler":
        binding["assemblers"][0]["path"] = value
    elif field == "native":
        binding["native_files"][0]["path"] = value
    elif field == "PATH-first":
        binding["environment"]["PATH"] = f"{value}:/usr/bin"
    elif field == "PATH-last":
        binding["environment"]["PATH"] = f"/usr/bin:{value}"
    elif field == "standard-library":
        binding["standard_library"] = [value]
    else:
        binding["environment"][field] = value


@pytest.mark.parametrize("field", PATH_FIELDS)
@pytest.mark.parametrize("spelling", sorted(BAD_SPELLINGS))
def test_every_bound_path_is_checked_as_written(bound_toolchain, field, spelling):
    from validation.v03_toolchain import load_expectation, load_private_binding

    expectation, binding, _, encode = bound_toolchain
    value = BAD_SPELLINGS[spelling]
    if field.startswith("PATH-") and spelling == "colon":
        value = "/fixture/payload::/other"
    _set_path(binding, field, value)
    with pytest.raises(ValueError, match="Private toolchain binding") as caught:
        load_private_binding(encode(binding), load_expectation(encode(expectation)))
    assert "fixture" not in str(caught.value) and "payload" not in str(caught.value)


@pytest.mark.parametrize("field", PATH_FIELDS)
@pytest.mark.parametrize("value", GOOD_SPELLINGS)
def test_every_bound_path_accepts_the_registered_characters(bound_toolchain, field, value):
    from validation.v03_toolchain import load_expectation, load_private_binding

    expectation, binding, _, encode = bound_toolchain
    _set_path(binding, field, value)
    toolchain = load_private_binding(encode(binding), load_expectation(encode(expectation)))
    assert toolchain.environment["PATH"].split(":")[0]


@pytest.mark.parametrize(
    "value",
    (
        "/usr/lib/site-packages",
        "/opt/dist-packages/python3",
        "/site-packages",
        "/usr/lib/python3.12/site-packages",
    ),
)
def test_a_package_directory_cannot_be_bound_as_the_standard_library(bound_toolchain, value):
    from validation.v03_toolchain import load_expectation, load_private_binding

    expectation, binding, _, encode = bound_toolchain
    binding["standard_library"] = [value]
    with pytest.raises(ValueError, match="Private toolchain binding"):
        load_private_binding(encode(binding), load_expectation(encode(expectation)))


@pytest.mark.parametrize(
    "change",
    (
        "duplicate",
        "dot-level",
        "double-slash",
        "trailing-slash",
        "missing-directory",
        "extra-directory",
        "wrong-order",
        "not-a-list",
        "not-text",
        "absent-on-disk",
        "regular-file",
        "symlink-root",
        "symlink-ancestor",
        "replaced-by-symlink",
    ),
)
def test_standard_library_directories_are_compared_as_written(bound_toolchain, change):
    from validation.v03_toolchain import (
        ToolchainMismatch,
        load_expectation,
        load_private_binding,
        observe_boundary,
    )

    expectation, binding, runtime, encode = bound_toolchain
    public = load_expectation(encode(expectation))
    library = Path(binding["standard_library"][0])
    second = library.parent / "lib-dynload"
    second.mkdir()
    binding["standard_library"] = [str(library), str(second)]
    runtime.standard_library = [str(library), str(second)]
    if change in ("symlink-root", "symlink-ancestor"):
        real = library.parent / "real"
        (real / "nested").mkdir(parents=True)
        link = library.parent / "link"
        link.symlink_to(real / "nested" if change == "symlink-root" else real)
        bound = str(link) if change == "symlink-root" else str(link / "nested")
        binding["standard_library"] = [str(library), bound]
        runtime.standard_library = [str(library), bound]
    toolchain = load_private_binding(encode(binding), public)
    if change not in ("symlink-root", "symlink-ancestor"):
        observe_boundary(public, toolchain, runtime)
    observed = runtime.standard_library
    if change == "duplicate":
        observed.append(observed[0])
    if change == "dot-level":
        observed[1] = str(library.parent / "." / "lib-dynload").replace(
            "/lib-dynload", "/./lib-dynload"
        )
    if change == "double-slash":
        observed[1] = str(second).replace("/lib-dynload", "//lib-dynload")
    if change == "trailing-slash":
        observed[1] += "/"
    if change == "missing-directory":
        observed.pop()
    if change == "extra-directory":
        (library.parent / "other").mkdir()
        observed.append(str(library.parent / "other"))
    if change == "wrong-order":
        observed.reverse()
    if change == "not-a-list":
        runtime.standard_library = tuple(observed)
    if change == "not-text":
        observed[1] = second
    if change == "absent-on-disk":
        second.rmdir()
    if change == "regular-file":
        second.rmdir()
        second.write_bytes(b"")
    if change == "replaced-by-symlink":
        second.rmdir()
        (library.parent / "moved").mkdir()
        second.symlink_to(library.parent / "moved")
    with pytest.raises(ToolchainMismatch, match="interpreter") as caught:
        observe_boundary(public, toolchain, runtime)
    assert SENTINEL not in str(caught.value)

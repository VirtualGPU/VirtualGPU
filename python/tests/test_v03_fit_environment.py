"""Test the runtime observer without an approved environment or real training input."""

import os
from hashlib import sha256
from pathlib import Path

import pytest

from validation import v03_fit_environment as environment


def dispatch_table():
    return {
        operation: {signature: {"current": "BASE", "available": "FAST BASE"}}
        for operation, signature in environment._FLOAT64_DISPATCH.items()
    }


def test_observer_uses_exact_float64_signature(monkeypatch):
    table = dispatch_table()
    table["add"]["fff"] = {"current": "FAST", "available": "FAST BASE"}
    table["log"] = {"dd": {"current": "FAST", "available": "FAST BASE"}}
    monkeypatch.setattr(environment, "opt_func_info", lambda: table)
    observed = environment.numpy_dispatch()
    assert observed["add"] == {"signature": "ddd", "current": "BASE", "available": "FAST BASE"}
    assert "log" not in observed and "matmul" not in observed


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"available": "FAST"}, "inconsistent"),
        ({"current": ""}, "unavailable"),
        ({"current": None}, "unavailable"),
        ({"available": None}, "unavailable"),
    ],
)
def test_malformed_dispatch_observation_is_rejected(monkeypatch, change, reason):
    table = dispatch_table()
    table["minimum"]["ddd"].update(change)
    monkeypatch.setattr(environment, "opt_func_info", lambda: table)
    with pytest.raises(ValueError, match=f"dispatch is {reason} for minimum/ddd"):
        environment.numpy_dispatch()


def test_missing_float64_signature_is_not_filled_from_float32(monkeypatch):
    table = dispatch_table()
    table["sqrt"]["ff"] = table["sqrt"].pop("dd")
    monkeypatch.setattr(environment, "opt_func_info", lambda: table)
    with pytest.raises(ValueError, match="unavailable for sqrt/dd"):
        environment.numpy_dispatch()


def test_file_digest_is_bound_to_mapping_identity(tmp_path):
    library = tmp_path / "library"
    library.write_bytes(b"fixture")
    stat = library.stat()
    mapping = (library, stat.st_dev, stat.st_ino)
    assert environment._mapped_sha(mapping, "fixture") == sha256(b"fixture").hexdigest()
    replacement = tmp_path / "replacement"
    replacement.write_bytes(b"fixture")
    replacement.replace(library)
    with pytest.raises(ValueError, match="Mapped file changed for fixture"):
        environment._mapped_sha(mapping, "fixture")


@pytest.mark.parametrize("threads", [1, 2])
def test_openblas_identity_uses_vendor_getters_without_loading_a_new_library(monkeypatch, threads):
    values = {"get_config": b"fixture config", "get_corename": b"fixture dispatch"}
    values["get_num_threads"] = threads
    library = type(
        "Library",
        (),
        {
            f"scipy_openblas_{name}64_": (lambda value=value: value)
            for name, value in values.items()
        },
    )

    def check_load(path, *, mode):
        assert path == "fixture" and mode == os.RTLD_NOLOAD
        return library

    monkeypatch.setattr(environment.ctypes, "CDLL", check_load)
    if threads != 1:
        with pytest.raises(ValueError, match="one effective OpenBLAS worker"):
            environment._openblas_receipt("fixture")
    else:
        assert environment._openblas_receipt("fixture") == {
            "configuration": "fixture config",
            "corename": "fixture dispatch",
            "threads": 1,
        }


def test_absent_thread_environment_rejected_before_opening_mappings(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
    monkeypatch.setattr(
        environment, "_mapped_files", lambda: pytest.fail("unexpected mapping read")
    )
    with pytest.raises(ValueError, match="OPENBLAS_NUM_THREADS=1"):
        environment.observe_runtime()


def test_runtime_prototype_rejects_ambiguous_blas_library_mapping(monkeypatch):
    from numpy import _core, linalg

    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    paths = {
        Path(environment.sys.executable).resolve(),
        Path(_core._multiarray_umath.__file__).resolve(),
        Path(linalg._umath_linalg.__file__).resolve(),
        Path("libm.so.6"),
        Path("numpy.libs/libscipy_openblas64_fixture.so"),
        Path("numpy/linalg/lapack_lite.fixture.so"),
    }
    monkeypatch.setattr(environment, "_mapped_files", lambda: {(path, 1, 1) for path in paths})
    monkeypatch.setattr(
        environment.ctypes, "CDLL", lambda *args, **kwargs: pytest.fail("library queried")
    )
    with pytest.raises(ValueError, match="^Expected one mapped library for BLAS/LAPACK$"):
        environment.observe_runtime()


def test_exact_wheel_paths_and_record(tmp_path):
    import base64
    from zipfile import ZipFile

    wheel_path = tmp_path / "numpy.whl"
    unpacked = tmp_path / "unpacked"
    unpacked.mkdir()
    record = "numpy-2.5.5.dist-info/RECORD"
    files = {
        "numpy/__init__.py": b"# synthetic\n",
        "numpy-2.5.5.dist-info/METADATA": b"Name: numpy\nVersion: 2.5.5\n",
    }
    rows = []
    for path, value in files.items():
        digest = base64.urlsafe_b64encode(sha256(value).digest()).rstrip(b"=").decode("ascii")
        rows.append(f"{path},sha256={digest},{len(value)}\n")
    files[record] = ("".join(rows) + f"{record},,\n").encode()
    with ZipFile(wheel_path, "w") as wheel:
        for path, value in files.items():
            wheel.writestr(path, value)
            destination = unpacked / path
            destination.parent.mkdir(exist_ok=True)
            destination.write_bytes(value)
    identity = sha256(wheel_path.read_bytes()).hexdigest()
    members = environment._wheel_archive(str(wheel_path), identity, "numpy", "2.5.5")
    environment._require_extraction(str(unpacked), members)
    extra = unpacked / "validation.py"
    extra.write_text("# shadow")
    with pytest.raises(ValueError, match="shadow"):
        environment._require_extraction(str(unpacked), members)
    extra.unlink()
    with ZipFile(wheel_path, "a") as wheel:
        wheel.writestr("validation/__init__.py", "")
    with pytest.raises(ValueError, match="archive SHA"):
        environment._wheel_archive(str(wheel_path), identity, "numpy", "2.5.5")
    with pytest.raises(ValueError, match="shadow"):
        environment._wheel_archive(
            str(wheel_path), sha256(wheel_path.read_bytes()).hexdigest(), "numpy", "2.5.5"
        )


@pytest.mark.parametrize(
    "member", ["foo/../x.py", "numpy.pth", "validation.so", "a/__pycache__/x.pyc"]
)
def test_wheel_members_refuse_overrides(member):
    with pytest.raises(ValueError):
        environment._wheel_member(member)


def test_import_list_accepts_only_two_wheel_roots_and_checkout_last(monkeypatch):
    monkeypatch.setattr(environment, "_stdlib_roots", lambda: ["/example/stdlib"])
    monkeypatch.setattr(environment, "require_standard_zip", lambda *_: None)
    default = ["/example/stdlib", "/example/stdlib/lib-dynload"]
    wheel = "/private/numpy"
    formal = "/private/formal"
    checkout = "/private/checkout"
    for order in [(wheel, formal), (formal, wheel)]:
        approved = [*default, *order, checkout]
        assert environment._import_paths(approved, default, wheel, formal, checkout) == approved
    for rejected in (
        [checkout, *default, wheel, formal],
        [*reversed(default), wheel, formal, checkout],
        [*default, wheel, wheel, checkout],
        [*default, wheel, formal, "/private/unapproved", checkout],
    ):
        with pytest.raises(ValueError, match="import paths"):
            environment._import_paths(rejected, default, wheel, formal, checkout)


def test_private_observation_public_receipt_does_not_copy_private_paths():
    import json

    runtime = environment.ProducerRuntime.__new__(environment.ProducerRuntime)
    runtime.baseline = {"private": "/private/fixture", "cpu_dispatch": "private-fixture"}
    runtime.expectation_ref = {"path": "validation/v03-fit-environment.json", "sha256": "1" * 64}
    runtime.expected = {
        "python": {},
        "numpy": {},
        "threads": {"openblas": 1, "omp_num_threads_env": "1"},
        "libraries": {"libm": "2" * 64, "openblas": {"sha256": "3" * 64}},
        "openblas_version": "fixture",
    }
    runtime.runtime = {"runtime_expectation_sha256": "4" * 64}
    private, public = runtime.receipts("matrix", runtime.baseline, runtime.baseline)
    assert b"/private/fixture" in private and b"private-fixture" in private
    assert b"/private/fixture" not in public and b"private-fixture" not in public
    receipt = json.loads(public)
    assert receipt["private_environment_sha256"] == sha256(private).hexdigest()
    runtime.require_receipt(receipt, "matrix")
    receipt["runtime_expectation_sha256"] = "9" * 64
    with pytest.raises(ValueError, match="upstream producer environment"):
        runtime.require_receipt(receipt, "matrix")
    with pytest.raises(ValueError, match="observations differ"):
        runtime.receipts("fit", runtime.baseline, {**runtime.baseline, "cpu_dispatch": "new"})


def test_isolated_file_entry_loads_no_numerical_modules_before_authority(tmp_path):
    import subprocess
    import sys

    repo = tmp_path / "checkout"
    validation = repo / "validation"
    validation.mkdir(parents=True)
    entry = validation / "v03_fit_historical.py"
    real = Path(__file__).resolve().parents[2] / "validation" / entry.name
    entry.write_bytes(real.read_bytes())
    (repo / "json.py").write_text("raise RuntimeError('checkout shadow was imported')\n")
    (validation / "v03_fit_environment.py").write_text(
        "import json\n"
        "import sys\n"
        "def run_producer(checkout, stage, deployment, default_paths):\n"
        "    assert stage == 'matrix'\n"
        "    assert sys.path == [*default_paths, checkout]\n"
        "    assert not any(name.split('.')[0] in ('numpy', 'virtualgpu', 'torch', 'triton')\n"
        "                   for name in sys.modules)\n"
        "    assert not json.__file__.startswith(checkout)\n"
        "    print('synthetic authority boundary reached')\n"
    )
    process = subprocess.run(
        [sys.executable, "-I", "-S", "-B", str(entry), "matrix", "/private/deployment.json"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert (process.returncode, process.stdout, process.stderr) == (
        0,
        "synthetic authority boundary reached\n",
        "",
    )
    invalid = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            "-B",
            str(entry),
            "matrix",
            "/private/deployment.json",
            "/private/secret",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert invalid.returncode == 2
    assert "/private/" not in invalid.stdout + invalid.stderr


def test_tagged_source_binding_detects_missing_import_or_changed_checkout(tmp_path):
    checkout = str(tmp_path)
    contents = {
        "validation/v03_fit_environment.py": b"from validation import dependency\n",
        "validation/v03_fit_historical.py": b"",
        "validation/v03_historical_fit.py": b"",
        "validation/dependency.py": b"LIMIT = 1\n",
        "validation/legal_independent.py": b"",
    }
    for name, raw in contents.items():
        target = tmp_path / name
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(raw)
    hashes = {name: sha256(raw).hexdigest() for name, raw in contents.items()}
    fit = {name: digest for name, digest in hashes.items() if "independent" not in name}
    comparison = {"validation/legal_independent.py": hashes["validation/legal_independent.py"]}

    class History:
        pin = "main"

        def entry(self, revision, path):
            assert revision == "tag"
            return (b"100644", "synthetic") if path in contents else None

        def blob(self, revision, path):
            if revision == "main" and path == "validation/v03-approvals/matrix.json":
                return environment.canonical_json(
                    {"fit_code_sha256": fit, "comparison_code_sha256": comparison}
                )
            assert revision == "tag"
            return contents[path]

    history = History()
    assert environment._tagged_source_bindings(checkout, history, "tag")["fit"] == fit
    name = "validation/dependency.py"
    omitted = fit.pop(name)
    with pytest.raises(ValueError, match="recursive closure"):
        environment._tagged_source_bindings(checkout, history, "tag")
    fit[name] = omitted
    (tmp_path / name).write_bytes(b"LIMIT = 2\n")
    with pytest.raises(ValueError, match="running checkout"):
        environment._tagged_source_bindings(checkout, history, "tag")


@pytest.mark.parametrize(
    "where", ["authorization", "deployment", "runtime", "interruption", "existing", "write_fails"]
)
def test_producer_writes_private_failure_only_after_deployment(tmp_path, monkeypatch, where):
    import json
    from types import SimpleNamespace

    from validation.v03_approvals import provision_root

    private = tmp_path / "evidence"
    private.mkdir()
    identity = {
        "path": str(private),
        "root_id_sha256": provision_root(str(private), "private_evidence"),
    }
    marker = private / "v03-matrix-failure.json"
    original = (
        KeyboardInterrupt("/private/interrupt")
        if where == "interruption"
        else ValueError("/private/first failure")
    )
    authority = SimpleNamespace(
        authorizations={"matrix": ({"fit_code_sha256": {}, "comparison_code_sha256": {}}, {})},
        deployment_sha256="a" * 64,
        extra={"fit": {}, "comparison": {}},
    )

    def verify_authority(*_, **kwargs):
        if where == "authorization":
            raise original
        return authority

    def verify_deployment(*_):
        if where == "deployment":
            raise original
        return {"private_evidence_root": identity}

    def fail_runtime(*_):
        try:
            raise OSError("synthetic original cause")
        except OSError as cause:
            raise original from cause

    monkeypatch.setattr(environment, "read_authority", verify_authority)
    monkeypatch.setattr(environment, "load_deployment", verify_deployment)
    monkeypatch.setattr(environment, "_run_deployment", fail_runtime)
    monkeypatch.setattr(environment, "_stdlib_roots", lambda: ["/std"])
    monkeypatch.setattr(environment, "_stdlib_module", lambda *_: None)
    monkeypatch.setattr(environment, "require_standard_zip", lambda *_: None)
    monkeypatch.setattr(environment.sys, "path", ["/std", "/checkout"])
    if where == "existing":
        marker.write_bytes(b"earlier failure")
    if where == "write_fails":

        def cannot_write(*_):
            raise OSError("private publication failed")

        monkeypatch.setattr(environment, "write_private_evidence", cannot_write)
    with pytest.raises(type(original)) as caught:
        environment.run_producer("/checkout", "matrix", "/private/deployment", ["/std"])
    assert caught.value is original
    if where in ("authorization", "deployment", "write_fails"):
        assert not marker.exists()
    elif where == "existing":
        assert marker.read_bytes() == b"earlier failure"
    else:
        raw = marker.read_bytes()
        record = json.loads(raw)
        assert raw == environment.canonical_json(record)
        assert record.keys() == {"stage", "public_reason", "exception"}
        assert record["stage"] == "matrix"
        assert "/private/" not in record["public_reason"]
        assert str(original) in "".join(record["exception"])
        assert "synthetic original cause" in "".join(record["exception"])


def test_command_line_interruption_hides_private_traceback(tmp_path):
    import subprocess
    import sys

    validation = tmp_path / "validation"
    validation.mkdir()
    entry = validation / "v03_fit_historical.py"
    entry.write_bytes(
        (Path(__file__).resolve().parents[2] / "validation" / entry.name).read_bytes()
    )
    (validation / "v03_fit_environment.py").write_text(
        "def run_producer(*args):\n    raise KeyboardInterrupt('/private/sensitive')\n"
    )
    process = subprocess.run(
        [sys.executable, "-I", "-S", "-B", str(entry), "matrix", "/private/deployment"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert process.returncode in (130, -2)
    assert process.stdout == ""
    assert process.stderr == environment.PUBLIC_FAILURE + "\n"


def _test_wheel(parent, directory, distribution, version, content):
    """Write an exact synthetic archive and its own complete extraction."""
    import base64
    from zipfile import ZipFile

    root = parent / directory
    root.mkdir()
    archive = parent / (directory + ".whl")
    record = f"{directory}-1.dist-info/RECORD"
    files = {
        **content,
        record.removesuffix("RECORD")
        + "METADATA": f"Name: {distribution}\nVersion: {version}\n".encode(),
    }
    rows = []
    for name, data in files.items():
        digest = base64.urlsafe_b64encode(sha256(data).digest()).decode().rstrip("=")
        rows.append(f"{name},sha256={digest},{len(data)}\n")
    files[record] = ("".join(rows) + f"{record},,\n").encode()
    with ZipFile(archive, "w") as wheel:
        for name, data in files.items():
            wheel.writestr(name, data)
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    return str(archive), str(root), sha256(archive.read_bytes()).hexdigest()


def test_producer_dependency_gate_with_real_package_sources(tmp_path, monkeypatch):
    import subprocess
    import sys
    from types import SimpleNamespace

    checkout = Path(__file__).resolve().parents[2]
    package = {
        member.relative_to(checkout / "python").as_posix(): member.read_bytes()
        for member in (checkout / "python/virtualgpu").rglob("*.py")
    }
    package["virtualgpu/_core.py"] = b"__version__ = 'fixture'\n"
    formal_wheel, formal_root, formal_sha = _test_wheel(
        tmp_path, "formal", "virtualgpu", "1", package
    )
    json_wheel, json_root, json_sha = _test_wheel(
        tmp_path,
        "jsonschema",
        "jsonschema",
        "1",
        {"jsonschema/__init__.py": b"class Draft202012Validator: pass\n"},
    )
    numpy_content = {
        "numpy/core.so": b"fixture core",
        "numpy/linalg.so": b"fixture linalg",
        "numpy/openblas.so": b"fixture OpenBLAS",
    }
    np_wheel, np_root, np_sha = _test_wheel(tmp_path, "numpy", "numpy", "2.5.5", numpy_content)
    libs = {
        role: {
            "distribution": "numpy",
            "member": f"numpy/{name}.so",
            "sha256": sha256(numpy_content[f"numpy/{name}.so"]).hexdigest(),
        }
        for role, name in (
            ("numpy_core", "core"),
            ("numpy_linalg", "linalg"),
            ("openblas", "openblas"),
        )
    }
    expectation = {
        "python": {"version": "3.12.3", "implementation": "cpython", "executable_sha256": "1" * 64},
        "git": {},
        "numpy": {"version": "2.5.5", "wheel_sha256": np_sha},
        "libraries": {"libm": "2" * 64, **libs},
        "openblas_version": "fixture",
        "threads": {"openblas": 1, "omp_num_threads_env": "1"},
        "dependency_wheels": [
            {"distribution": "jsonschema", "version": "1", "wheel_sha256": json_sha, "roles": []}
        ],
    }
    authority = SimpleNamespace(
        identity={"build": {"wheel_sha256": formal_sha}},
        expectation=environment.canonical_json(expectation),
        authorizations={"matrix": ({"environment_expectation": {}}, {})},
        extra={
            "tagged_sources": {
                f"python/{name}": sha256(data).hexdigest() for name, data in package.items()
            }
        },
    )
    modules = sorted(
        [name.removesuffix(".py").removesuffix("/__init__").replace("/", "."), name]
        for name in package
    )
    default = ["/fixture/stdlib"]
    runtime = {
        "interpreter": "/fixture/python",
        "numpy_wheel": np_wheel,
        "numpy_root": np_root,
        "formal_wheel": {
            "distribution": "virtualgpu",
            "version": "1",
            "archive": formal_wheel,
            "root": formal_root,
            "modules": modules,
        },
        "dependency_wheels": [],
        "libraries": {
            "libm": "/fixture/libm.so",
            **{role: f"{np_root}/{pin['member']}" for role, pin in libs.items()},
        },
        "standard_library": {"roots": default},
        "import_paths": [*default, formal_root, np_root, str(checkout)],
        "expectation": str(tmp_path / "v03-fit-private-runtime.json"),
        "runtime_expectation_sha256": "3" * 64,
    }
    deployment = {
        "checkout": str(checkout),
        "runtime": runtime,
        "input_roots": {"build": {"path": str(tmp_path)}},
        "output_root": {"path": str(tmp_path / "output")},
        "private_evidence_root": {"path": str(tmp_path / "evidence")},
    }
    monkeypatch.setattr(environment, "require_standard_zip", lambda *_: None)
    monkeypatch.setattr(environment, "_stdlib", lambda *_: default)
    monkeypatch.setattr(environment.ProducerRuntime, "_interpreter", lambda *_: None)
    monkeypatch.setattr(environment.ProducerRuntime, "_baseline", lambda *_: {})
    with pytest.raises(
        ValueError, match="^The deployed dependency wheels differ from the tagged pins$"
    ):
        environment.ProducerRuntime(authority, deployment, default)

    runtime["dependency_wheels"] = [
        {"distribution": "jsonschema", "wheel": json_wheel, "root": json_root}
    ]
    runtime["import_paths"].insert(-1, json_root)
    verified = environment.ProducerRuntime(authority, deployment, default)
    assert set(verified.dependency_members) == {json_root}
    assert list(verified.paths) == runtime["import_paths"]

    # Use the real checkout package bytes carried inside the synthetic wheel.
    # Only the native extension and the separately provided test dependency
    # are substitutes. Import succeeds with no ambient site-packages.
    probe = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            "-B",
            "-c",
            "import sys; sys.path.extend(sys.argv[1:]); "
            "from virtualgpu import _core; import jsonschema; "
            "assert _core.__version__ == 'fixture'; print(jsonschema.__file__)",
            formal_root,
            json_root,
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert (probe.returncode, probe.stdout.strip()) == (0, f"{json_root}/jsonschema/__init__.py")
    Path(json_root, "jsonschema/__init__.py").write_text("modified\n")
    with pytest.raises(ValueError, match="Unpacked numerical wheel differs"):
        verified._wheels()


def test_dependency_native_members_are_checked_as_an_exact_set(tmp_path):
    member = "fixture/native.so"
    data = b"\x7fELFsynthetic"
    wheel, root, digest = _test_wheel(tmp_path, "dependency", "fixture", "1", {member: data})
    good = {member: sha256(data).hexdigest()}
    archive = environment._wheel_archive(wheel, digest, "fixture", "1", native_roles=good)
    environment._require_extraction(root, archive)
    for roles in ({}, {member: "2" * 64}, {**good, "fixture/extra.so": "3" * 64}):
        with pytest.raises(ValueError, match="native members differ"):
            environment._wheel_archive(wheel, digest, "fixture", "1", native_roles=roles)
    with pytest.raises(ValueError, match="archive SHA-256 differs"):
        environment._wheel_archive(wheel, "4" * 64, "fixture", "1", native_roles=good)


def test_dependency_roles_check_actual_mapped_identity(tmp_path):
    module = tmp_path / "native.so"
    module.write_bytes(b"fixture")
    status = module.stat()
    runtime = environment.ProducerRuntime.__new__(environment.ProducerRuntime)
    runtime.dependency_members = {str(tmp_path): {"native.so": ()}}
    runtime.dependency_native = {str(module): sha256(b"fixture").hexdigest()}
    mappings = {(module, status.st_dev, status.st_ino)}
    runtime._dependency_mappings(mappings, {str(module)})
    with pytest.raises(ValueError, match="no verified file mapping"):
        runtime._dependency_mappings(set(), {str(module)})
    module.write_bytes(b"changed")
    with pytest.raises(ValueError, match="native member differs"):
        runtime._dependency_mappings(mappings, {str(module)})


def test_dependency_wheels_cannot_shadow_another_wheel_or_the_checkout():
    with pytest.raises(ValueError, match="shadowing importable"):
        environment._require_disjoint_wheel_modules(
            {
                "/formal": {"virtualgpu/__init__.py": ()},
                "/dependency": {"virtualgpu.py": ()},
            }
        )
    with pytest.raises(ValueError, match="shadow repository"):
        environment._wheel_member("validation/__init__.py")


def test_dependency_pin_and_deployment_sets_are_exact_and_independently_ordered():
    pins = [
        {"distribution": name, "version": "1", "wheel_sha256": "a" * 64, "roles": []}
        for name in ("alpha", "beta")
    ]
    private = [
        {"distribution": "beta", "wheel": "/wheels/beta.whl", "root": "/extract/a"},
        {"distribution": "alpha", "wheel": "/wheels/alpha.whl", "root": "/extract/b"},
    ]
    ordered = environment._dependency_pins(pins)
    assert environment._dependency_paths(private, ordered) == (
        (private[0], pins[1]),
        (private[1], pins[0]),
    )
    with pytest.raises(ValueError, match="pins are not ordered"):
        environment._dependency_pins(list(reversed(pins)))
    with pytest.raises(ValueError, match="pin is invalid"):
        environment._dependency_pins([pins[0], pins[0]])
    with pytest.raises(ValueError, match="roots are not unique and ordered"):
        environment._dependency_paths(list(reversed(private)), ordered)
    with pytest.raises(ValueError, match="roots are not unique and ordered"):
        environment._dependency_paths(
            [private[0], {**private[1], "root": private[0]["root"]}], ordered
        )
    with pytest.raises(ValueError, match="differ from the tagged pins"):
        environment._dependency_paths(
            [private[0], {**private[1], "distribution": "gamma"}], ordered
        )


def test_dependency_path_order_requires_every_wheel_root_once(monkeypatch):
    monkeypatch.setattr(environment, "require_standard_zip", lambda *_: None)
    default = ["/stdlib"]
    wheel, formal, checkout = "/numpy", "/formal", "/checkout"
    deps = ("/dep-a", "/dep-b")
    good = [*default, deps[1], wheel, deps[0], formal, checkout]
    assert environment._import_paths(good, default, wheel, formal, checkout, deps) == good
    with pytest.raises(ValueError, match="approved import paths|Approved import paths"):
        environment._import_paths(good[1:], default, wheel, formal, checkout, deps)
    with pytest.raises(ValueError, match="Approved import paths"):
        environment._import_paths(
            [*good[:-1], "/other", checkout], default, wheel, formal, checkout, deps
        )
    with pytest.raises(ValueError, match="aliased wheel extraction roots"):
        environment._import_paths(good, default, wheel, formal, checkout, ("/formal/child",))


def test_dependency_cannot_shadow_standard_library():
    with pytest.raises(ValueError, match="shadowing importable"):
        environment._require_disjoint_wheel_modules({"/dependency": {"argparse.py": ()}})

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

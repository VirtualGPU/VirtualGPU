"""Observe the numerical runtime without authorizing or executing a fit."""

import ctypes
import os
import re
import sys
from hashlib import file_digest
from pathlib import Path

import numpy as np
from numpy.lib.introspect import opt_func_info

EXPECTATION_PATH = "validation/v03-fit-environment.json"

# These are registered NumPy loops, not an instruction-level trace. In
# particular, the float64 ufunc entries do not attest the reduction kernels.
_FLOAT64_DISPATCH = {
    "add": "ddd",
    "divide": "ddd",
    "maximum": "ddd",
    "minimum": "ddd",
    "multiply": "ddd",
    "sqrt": "dd",
    "subtract": "ddd",
}

# The mapped OpenBLAS configuration describes its runtime dispatch. It does
# not identify each kernel entered by an individual BLAS or LAPACK call.
_OPENBLAS_GETTERS = {
    "configuration": ("get_config", ctypes.c_char_p),
    "corename": ("get_corename", ctypes.c_char_p),
    "threads": ("get_num_threads", ctypes.c_int),
}


def numpy_dispatch():
    """Return the selected and available targets for the relevant float64 loops."""
    info = opt_func_info()
    result = {}
    for operation, signature in _FLOAT64_DISPATCH.items():
        entry = info.get(operation, {}).get(signature, {})
        current, available = entry.get("current"), entry.get("available")
        if type(current) is not str or not current or type(available) is not str or not available:
            raise ValueError(f"NumPy dispatch is unavailable for {operation}/{signature}")
        if current not in available.split():
            raise ValueError(f"NumPy dispatch is inconsistent for {operation}/{signature}")
        result[operation] = {"signature": signature, "current": current, "available": available}
    return result


def _mapped_files():
    """Keep only the private paths and kernel file identities of file mappings."""
    files = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) != 6 or not fields[5].startswith("/"):
            continue
        major, minor = (int(part, 16) for part in fields[3].split(":"))
        files.add((Path(fields[5]), os.makedev(major, minor), int(fields[4])))
    return files


def _only_match(files, role, matches):
    matched = [item for item in files if matches(item[0])]
    if len(matched) != 1:
        raise ValueError(f"Expected one mapped library for {role}")
    return matched[0]


def _mapped_sha(mapping, role):
    path, device, inode = mapping
    try:
        with path.open("rb") as stream:
            identity = os.fstat(stream.fileno())
            if (identity.st_dev, identity.st_ino) != (device, inode):
                raise ValueError(f"Mapped file changed for {role}")
            return file_digest(stream, "sha256").hexdigest()
    except OSError:
        raise ValueError(f"Unable to hash mapped file for {role}") from None


def _openblas_receipt(path):
    try:
        library = ctypes.CDLL(str(path), mode=os.RTLD_NOLOAD)
        result = {}
        for field, (symbol, result_type) in _OPENBLAS_GETTERS.items():
            fn = getattr(library, f"scipy_openblas_{symbol}64_")
            fn.argtypes = ()
            fn.restype = result_type
            value = fn()
            result[field] = value.decode("ascii") if result_type is ctypes.c_char_p else value
    except (OSError, AttributeError, TypeError, UnicodeError):
        raise ValueError("Unable to query the mapped OpenBLAS runtime") from None
    if not result["configuration"] or not result["corename"]:
        raise ValueError("OpenBLAS runtime identity is unavailable")
    if result["threads"] != 1:
        raise ValueError("Expected one effective OpenBLAS worker")
    return result


def observe_runtime():
    """Query a private snapshot using the loaded modules and vendor runtime getters.

    No formal stage consumes this prototype. The expected environment file,
    public projection, and cross-stage identity checks require reviewed schemas.
    OMP_NUM_THREADS is checked only as an environment setting. The worker
    count is queried from the loaded OpenBLAS library.
    """
    if any(os.environ.get(key) != "1" for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")):
        raise ValueError(
            "Expected environment settings OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1"
        )
    files = _mapped_files()
    interpreter = Path(sys.executable).resolve(strict=True)
    core = Path(np._core._multiarray_umath.__file__).resolve(strict=True)
    linalg = Path(np.linalg._umath_linalg.__file__).resolve(strict=True)
    libraries = {
        "interpreter": _only_match(files, "interpreter", lambda p: p == interpreter),
        "libm": _only_match(files, "libm", lambda p: bool(re.fullmatch(r"libm\.so\.\d+", p.name))),
        "openblas": _only_match(
            files, "BLAS/LAPACK", lambda p: bool(re.search(r"blas|lapack", p.name, re.I))
        ),
        "numpy_core": _only_match(files, "NumPy core", lambda p: p == core),
        "numpy_linalg": _only_match(files, "NumPy linalg", lambda p: p == linalg),
    }
    blas_path = libraries["openblas"][0]
    if blas_path.parent.name != "numpy.libs" or not blas_path.name.startswith(
        "libscipy_openblas64_"
    ):
        raise ValueError("Unexpected mapped BLAS/LAPACK library")
    return {
        "python": {
            "implementation": sys.implementation.name,
            "version": tuple(sys.version_info[:3]),
        },
        "numpy": np.__version__,
        "mapped_sha256": {role: _mapped_sha(mapping, role) for role, mapping in libraries.items()},
        "numpy_dispatch": numpy_dispatch(),
        "openblas": _openblas_receipt(blas_path),
    }

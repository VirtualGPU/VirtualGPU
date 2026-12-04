#!/usr/bin/env python3
"""Independent stdlib-only foundation for v0.3 fit verification (SCHEMAS-v10 Part 1).

Strictly stdlib-only plus ``validation.v03_fit_checker`` (whose numerical rules
are never modified). Does NOT import ``v03_approvals``, ``v03_artifacts``,
``v03_plan``, ``numpy``, or any producer/solver/legacy-reader module.

Implemented in Part 1 (per SCHEMAS-v10 §§1, 2, 4, 5, 6, 8, 10, 12,
DECISIONS-11/11A, and DECISIONS-16):
  - Strict UTF-8 / JSON decoding, canonical JSON bytes, and binary64 round-trip
  - Lexical private-path (raw str only, no Path pre-normalization) and
    repo-relative path validation, no-follow fd I/O
  - Verified directory handles, ``.v03-root-id.json`` verification, and
    write-once canonical publication obeying the unified §12 failure semantics
  - Bootstrap checks (``-I -S -B``, full loaded-module whitelist rejecting
    ``-c``/unlisted/producer modules, ``/usr/bin/git`` SHA-256 and fixed
    ``PATH=/usr/bin:/bin``, checker-applicable CPython/libm/arch verification
    with ``/proc/self/maps`` & ``/proc/self/exe`` ``(dev, ino)`` checks,
    ``StandardLibrary``, and DECISIONS-16 A2 checker ``sys.path`` derivation)
  - Offline repository admission (exact ``.git/config`` bytes, DECISIONS-16 A1
    ``commondir``/``gitdir`` and fixed-ref symlink rejections, plus format-0
    extension/worktree/alternates/shallow/grafts/promisor/replace rejections)
  - Six-command offline strict Git reader with multiplexed stdout/stderr I/O
    and cumulative 64 MiB / 64 KiB caps, trailing-stdout rejection, permanent
    invalidation on failure/close, SHA-1 object verification, full-parent
    reachability graph, first-parent single-addition immutability (including
    DECISIONS-11A N5 pending-owner-approval rename-into-path rule), and K15
    ``v0.2-final`` tag check
  - Common ``Identity``, matrix/fit post-tag authorizations (both code maps
    checked against tagged blobs), and private deployment checks
  - Strict v10 Stage 1 and Stage 2 receipt schema validators (shape/semantic
    checks only; does not replace full comparison or v9 cross-checks)

Formal Stage 1/2 comparison entry points and historical source R/K & R04/R05
checks are intentionally NOT exposed in Part 1.
"""

from __future__ import annotations

import _imp
from collections import deque
import copy
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import importlib.machinery
import json
import math
import os
import platform
import re
import secrets
import selectors
import signal
import stat
import subprocess
import sys
import sysconfig
from typing import Any, Callable


def _get_fit_checker() -> Any:
    """Lazily import validation.v03_fit_checker after stdlib-only bootstrap appends checkout."""
    from validation import v03_fit_checker as _checker

    return _checker


class CheckError(ValueError):
    """Structured checker validation, Git, or I/O error (no receipt written)."""


# ---------------------------------------------------------------------------
# Fixed v10 / DECISIONS-11 / DECISIONS-16 constants
# ---------------------------------------------------------------------------

FORMAL_GIT_EXECUTABLE = "/usr/bin/git"
FORMAL_GIT_PATH = "/usr/bin:/bin"
FORMAL_REMOTE_URL = "https://github.com/VirtualGPU/VirtualGPU.git"
FORMAL_GIT_CONFIG_BYTES = (
    "[core]\n"
    "\trepositoryformatversion = 0\n"
    "\tfilemode = true\n"
    "\tbare = false\n"
    "\tlogallrefupdates = true\n"
    "[remote \"origin\"]\n"
    f"\turl = {FORMAL_REMOTE_URL}\n"
    "\tfetch = +refs/heads/*:refs/remotes/origin/*\n"
    "[branch \"main\"]\n"
    "\tremote = origin\n"
    "\tmerge = refs/heads/main\n"
).encode("ascii")

GIT_STDOUT_LIMIT = 64 * 1024 * 1024  # 64 MiB
GIT_STDERR_LIMIT = 64 * 1024  # 64 KiB

LOCAL_MAIN_PIN_REF = "refs/remotes/origin/main"
V03_TAG_REF = "refs/tags/v0.3-final"
K15_V02_TAG_REF = "refs/tags/v0.2-final"
K15_V02_TAG_OBJECT = "ea2ced7e13023f528b859e7ad8860f9373d773e8"
K15_V02_TAG_COMMIT = "e70824b9c3ea5d6818a5bef306ee21c9e5d2d74a"

HISTORICAL_INPUTS_SHA256 = "e0128ad31f379973ea23bc06572dd1040bf4a348670bae1c04ee05dffd26c79b"

SCOPE_REGISTRATION_PATH = "validation/v03-training-profile-amendment.md"
SCOPE_REGISTRATION_COMMIT = "df3bb765aa50a23d767a5d4ea985d182c584ddd7"
SCOPE_REGISTRATION_SHA256 = "c28b92dafabcf34da8fd551a2f33c0ca7ca21c06752ac6c5a2ea689f9a29b9e3"
EXECUTION_REGISTRATION_PATH = "validation/v03-training-execution-amendment.md"

APPROVED_PROFILES: dict[str, tuple[str, str]] = {
    "gb10": (
        "profiles/gb10-0.23.0.json",
        "f5fa8ecccc7900bf409a2c06f6119fd57c1c915c5d97d537d152335612ab0006",
    ),
    "rtx4070": (
        "validation/v03-prediction-profiles/rtx4070-carry-over.json",
        "507149c3f2a56d38eff34eba1561a7a445eb9a35b0b3f1e17c22ab874a84d021",
    ),
}

AUTH_PATHS: dict[str, str] = {
    "matrix": "validation/v03-approvals/matrix.json",
    "fit": "validation/v03-approvals/fit.json",
    "prediction": "validation/v03-approvals/prediction.json",
}

AUTH_STATUSES: dict[str, str] = {
    "matrix": "matrix_approved",
    "fit": "fit_approved",
}

STAGE_OUTPUT_NAMES: dict[str, list[str]] = {
    "matrix": [
        "v03-fit-matrix.json",
        "v03-fit-row-inventory.json",
        "v03-matrix-environment-receipt.json",
        "v03-matrix-run.json",
    ],
    "fit": [
        "v03-fit-bundle.json",
        "v03-fit-environment-receipt.json",
        "v03-fit-run.json",
    ],
}

PRIVATE_RUNTIME_FILENAME = "v03-fit-private-runtime.json"
ROOT_ID_FILENAME = ".v03-root-id.json"
ROOT_ID_SCHEMA = "v03-root-id-v1"
ALLOWED_ROOT_PURPOSES = frozenset({"public_output", "private_evidence"})

EXPECTED_FAMILIES = ("gemm", "attention")
FAMILY_ROW_COUNTS: dict[str, int] = {"gemm": 3612, "attention": 1128}
FAMILY_FEATURE_WIDTH: dict[str, int] = {"gemm": 13, "attention": 14}
FORMAL_SAMPLE_COUNT = 30
FORMAL_EPSILON_STR = "0.000001"
FORMAL_EPSILON_DEC = Decimal(FORMAL_EPSILON_STR)
FORMAL_PENALTY_STR = "1.0"

SOURCE_EXPECTED_META: dict[str, tuple[str, str, str]] = {
    "gb10-phase2-primary": ("gemm", "gb10", "development"),
    "gb10-phase2-secondary": ("gemm", "gb10", "holdout"),
    "gb10-v02-gemm": ("gemm", "gb10", "holdout"),
    "rtx4070-m2-development": ("gemm", "rtx4070", "development"),
    "rtx4070-phase1-workload": ("gemm", "rtx4070", "holdout"),
    "rtx4070-v02-gemm": ("gemm", "rtx4070", "holdout"),
    "gb10-v02-attention": ("attention", "gb10", "holdout"),
    "rtx4070-attention-development": ("attention", "rtx4070", "development"),
    "rtx4070-attention-holdout": ("attention", "rtx4070", "holdout"),
}

FORBIDDEN_PREAUTH_MODULES = frozenset(
    {
        "numpy",
        "torch",
        "triton",
        "virtualgpu",
        "_core",
        "virtualgpu._core",
        "validation.v03_approvals",
        "validation.v03_artifacts",
        "validation.v03_plan",
        "validation.v03_historical_fit",
        "validation.v03_fit_historical",
        "validation.v03_fit_environment",
        "validation.v03_historical_features",
        "validation.v03_fits",
        "validation.v03_predict",
        "validation.v03_geometry",
        "validation.v03_archives",
        "validation.v03_score",
        "validation.neusight",
        "validation.baseline",
        "validation.attention_baseline",
        "validation.holdout",
        "validation.score",
        "validation.runner",
    }
)

FIT_REQUIRED_CODE_PATHS = frozenset(
    {
        "validation/v03_historical_fit.py",
        "validation/v03_fit_historical.py",
        "validation/v03_fit_environment.py",
    }
)

CHECKER_REQUIRED_CODE_PATHS = frozenset(
    {
        "validation/v03_fit_checker.py",
        "validation/v03_check_fit.py",
    }
)

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
NONCE_RE = re.compile(r"^[0-9a-f]{32}$")
DECIMAL_RE = re.compile(r"^-?[0-9]+(?:\.[0-9]+)?(?:E[+-][0-9]+)?$")
UTC_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{6}\+00:00$")
PATH_COMPONENT_RE = re.compile(r"^[A-Za-z0-9._+-]+$")
PYTHON_ZIP_RE = re.compile(r"^python[0-9]+\.zip$")
INDEX_TOKEN_RE = re.compile(r"^(?:0|[1-9][0-9]*)$")
HEX_DEV_RE = re.compile(r"^[0-9a-fA-F]+:[0-9a-fA-F]+$")

_UTF8_BOM = b"\xef\xbb\xbf"


# ---------------------------------------------------------------------------
# §1 Primitive type validators & strict JSON / canonical bytes
# ---------------------------------------------------------------------------

def is_sha256_hex(value: Any) -> bool:
    return type(value) is str and SHA256_RE.fullmatch(value) is not None


def is_commit_hex(value: Any) -> bool:
    return type(value) is str and COMMIT_RE.fullmatch(value) is not None


def is_nonce_hex(value: Any) -> bool:
    return type(value) is str and NONCE_RE.fullmatch(value) is not None


def is_exact_int(value: Any) -> bool:
    return type(value) is int


def is_finite_float(value: Any) -> bool:
    return type(value) is float and math.isfinite(value)


def is_valid_decimal_str(value: Any) -> bool:
    if type(value) is not str or DECIMAL_RE.fullmatch(value) is None:
        return False
    try:
        dec = Decimal(value)
    except InvalidOperation:
        return False
    return dec.is_finite()


def is_valid_utc(value: Any) -> bool:
    if type(value) is not str or UTC_RE.fullmatch(value) is None:
        return False
    try:
        dt = datetime.fromisoformat(value)
    except ValueError:
        return False
    if dt.tzinfo != timezone.utc:
        return False
    return dt.isoformat(timespec="microseconds") == value


def _require_exact_keys(obj: Any, expected: frozenset[str], *, label: str) -> dict[str, Any]:
    if type(obj) is not dict:
        raise CheckError(f"{label}: expected JSON object")
    if set(obj.keys()) != expected:
        raise CheckError(f"{label}: object keys do not match exact schema")
    return obj


def _validate_path_component(comp: str, *, label: str) -> None:
    if not comp or comp in (".", ".."):
        raise CheckError(f"{label}: invalid path component")
    if comp[0] in ("+", "-"):
        raise CheckError(f"{label}: path component must not start with '+' or '-'")
    if PATH_COMPONENT_RE.fullmatch(comp) is None:
        raise CheckError(f"{label}: path component contains disallowed characters")


def validate_private_abs_path(path: Any, *, label: str = "path") -> tuple[str, ...]:
    """Validate canonical POSIX absolute private path per §1 without leaking input."""
    if type(path) is not str or not path:
        raise CheckError(f"{label}: expected non-empty path string")
    if not path.startswith("/") or path == "/" or path.startswith("//") or path.endswith("/"):
        raise CheckError(f"{label}: non-canonical absolute path")
    parts = path[1:].split("/")
    for comp in parts:
        _validate_path_component(comp, label=label)
    if os.path.normpath(path) != path:
        raise CheckError(f"{label}: path failed normpath equality")
    return tuple(parts)


def validate_repo_relative_path(path: Any, *, label: str = "relative_path") -> tuple[str, ...]:
    """Validate canonical repo-relative path per §1 component grammar."""
    if type(path) is not str or not path:
        raise CheckError(f"{label}: expected non-empty relative path")
    if path.startswith("/") or path.endswith("/"):
        raise CheckError(f"{label}: relative path must not start or end with '/'")
    parts = path.split("/")
    for comp in parts:
        _validate_path_component(comp, label=label)
    if os.path.normpath(path) != path:
        raise CheckError(f"{label}: relative path failed normpath equality")
    return tuple(parts)


def validate_wheel_member_path(path: Any, *, label: str = "wheel_member") -> tuple[str, ...]:
    """Validate wheel member path per SCHEMAS-v10 §9 / DECISIONS-20 §1 (NOT §1 private charset).

    Requires a non-empty POSIX relative path with no leading/trailing '/', no empty
    segments, no '.' or '..', no backslash, and no NUL byte.
    """
    if type(path) is not str or not path:
        raise CheckError(f"{label}: expected non-empty wheel member path")
    if "\x00" in path or "\\" in path:
        raise CheckError(f"{label}: wheel member path contains disallowed backslash or NUL")
    if path.startswith("/") or path.endswith("/"):
        raise CheckError(f"{label}: wheel member path must be relative without leading/trailing '/'")
    parts = path.split("/")
    for comp in parts:
        if not comp or comp in (".", ".."):
            raise CheckError(f"{label}: wheel member path contains empty, '.', or '..' segment")
    return tuple(parts)


def _is_test_path(rel_path: str) -> bool:
    parts = rel_path.split("/")
    if "tests" in parts:
        return True
    leaf = parts[-1]
    return leaf.startswith("test_") or leaf.endswith("_test.py")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise CheckError("Duplicate JSON key rejected")
        out[k] = v
    return out


def _reject_nonfinite_constant(_token: str) -> Any:
    raise CheckError("Non-standard JSON constant rejected")


def _parse_finite_float(token: str) -> float:
    val = float(token)
    if not math.isfinite(val):
        raise CheckError("Non-finite JSON float rejected")
    return val


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize canonical JSON bytes per §1 (sorted keys, ASCII escaping, single LF)."""
    try:
        return (
            json.dumps(
                obj,
                allow_nan=False,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
            ).encode("utf-8")
            + b"\n"
        )
    except (TypeError, ValueError, RecursionError) as exc:
        raise CheckError("Object is not canonically JSON-serializable") from exc


def parse_strict_json_bytes(
    raw: bytes,
    *,
    role: str = "input",
    expected_sha256: str | None = None,
    require_canonical: bool = True,
) -> tuple[Any, str]:
    """Strictly decode UTF-8 and parse JSON bytes without quoting input or private paths."""
    if type(raw) is not bytes:
        raise CheckError(f"{role}: raw input must be bytes")
    if type(role) is not str or not role:
        raise CheckError("role must be a non-empty str")
    if type(require_canonical) is not bool:
        raise CheckError(f"{role}: require_canonical must be bool")
    if expected_sha256 is not None and not is_sha256_hex(expected_sha256):
        raise CheckError(f"{role}: expected SHA-256 must be 64 lowercase hex characters")

    actual_sha = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise CheckError(f"{role}: SHA-256 mismatch (expected {expected_sha256}, got {actual_sha})")

    if raw.startswith(_UTF8_BOM):
        raise CheckError(f"{role}: UTF-8 BOM rejected")

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CheckError(f"{role}: invalid UTF-8") from exc

    try:
        obj = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_nonfinite_constant,
            parse_float=_parse_finite_float,
        )
    except CheckError as exc:
        raise CheckError(f"{role}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise CheckError(f"{role}: invalid JSON syntax") from exc
    except RecursionError as exc:
        raise CheckError(f"{role}: JSON nesting depth exceeded") from exc
    except ValueError as exc:
        raise CheckError(f"{role}: invalid JSON numeric value") from exc

    if require_canonical:
        try:
            canon = canonical_json_bytes(obj)
        except CheckError as exc:
            raise CheckError(f"{role}: object is not canonically JSON-serializable") from exc
        if raw != canon:
            raise CheckError(f"{role}: non-canonical JSON bytes")
        try:
            _get_fit_checker().verify_json_float_roundtrip(obj)
        except RecursionError as exc:
            raise CheckError(f"{role}: JSON nesting depth exceeded during canonical verification") from exc
        except ValueError as exc:
            raise CheckError(f"{role}: float round-trip verification failed") from exc

    return obj, actual_sha


# ---------------------------------------------------------------------------
# §1, §5, §12 Safe no-follow filesystem I/O, VerifiedDirectory & publication
# ---------------------------------------------------------------------------

def _open_dir_nofollow_parts(parts: tuple[str, ...]) -> tuple[int, tuple[int, int]]:
    """Open an absolute directory component-by-component with O_NOFOLLOW."""
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    try:
        dir_fd = os.open("/", dir_flags)
    except OSError as exc:
        raise CheckError("Cannot open root directory safely") from exc

    succeeded = False
    try:
        for comp in parts:
            try:
                next_fd = os.open(comp, dir_flags, dir_fd=dir_fd)
            except OSError as exc:
                raise CheckError("Rejected missing, non-directory, or symlink path component") from exc
            os.close(dir_fd)
            dir_fd = next_fd
        try:
            st = os.fstat(dir_fd)
        except OSError as exc:
            raise CheckError("Cannot inspect opened directory") from exc
        if not stat.S_ISDIR(st.st_mode):
            raise CheckError("Target path is not a directory")
        succeeded = True
        return dir_fd, (st.st_dev, st.st_ino)
    finally:
        if not succeeded:
            try:
                os.close(dir_fd)
            except OSError:
                pass


def _read_regular_at_with_stat(dir_fd: int, filename: str, *, role: str) -> tuple[bytes, str, os.stat_result]:
    """Read a regular non-symlink file inside dir_fd and return (bytes, sha256, fstat)."""
    _validate_path_component(filename, label=role)
    file_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    try:
        fd = os.open(filename, file_flags, dir_fd=dir_fd)
    except OSError as exc:
        raise CheckError(f"{role}: cannot open regular file without following symlinks") from exc

    fd_owned = False
    try:
        try:
            st = os.fstat(fd)
        except OSError as exc:
            raise CheckError(f"{role}: cannot inspect opened file") from exc
        if not stat.S_ISREG(st.st_mode):
            raise CheckError(f"{role}: path is not a regular file")
        stream = os.fdopen(fd, "rb")
        fd_owned = True
        with stream:
            raw = stream.read()
    except OSError as exc:
        raise CheckError(f"{role}: failed reading regular file") from exc
    finally:
        if not fd_owned:
            try:
                os.close(fd)
            except OSError:
                pass

    return raw, hashlib.sha256(raw).hexdigest(), st


def _read_regular_at(dir_fd: int, filename: str, *, role: str) -> tuple[bytes, str]:
    raw, digest, _ = _read_regular_at_with_stat(dir_fd, filename, role=role)
    return raw, digest


def _read_regular_bytes_with_stat(path: str, *, role: str = "input") -> tuple[bytes, str, os.stat_result]:
    parts = validate_private_abs_path(path, label=role)
    dir_fd, _ = _open_dir_nofollow_parts(parts[:-1])
    try:
        return _read_regular_at_with_stat(dir_fd, parts[-1], role=role)
    finally:
        try:
            os.close(dir_fd)
        except OSError:
            pass


def read_regular_bytes(path: str, *, role: str = "input") -> tuple[bytes, str]:
    """Read raw bytes and SHA-256 from a canonical absolute regular, non-symlink file (raw str only)."""
    if type(path) is not str:
        raise CheckError(f"{role}: file path must be a raw str")
    raw, digest, _ = _read_regular_bytes_with_stat(path, role=role)
    return raw, digest


def read_strict_json_file(
    path: str,
    *,
    role: str = "input",
    expected_sha256: str | None = None,
    require_canonical: bool = True,
) -> tuple[Any, str, bytes]:
    """Read and strictly validate a JSON file from a single no-follow fd (raw str path only)."""
    if type(path) is not str:
        raise CheckError(f"{role}: file path must be a raw str")
    if type(role) is not str or not role:
        raise CheckError("role must be a non-empty str")
    if type(require_canonical) is not bool:
        raise CheckError(f"{role}: require_canonical must be bool")
    if expected_sha256 is not None and not is_sha256_hex(expected_sha256):
        raise CheckError(f"{role}: expected SHA-256 must be 64 lowercase hex characters")

    raw, _ = read_regular_bytes(path, role=role)
    obj, actual_sha = parse_strict_json_bytes(
        raw,
        role=role,
        expected_sha256=expected_sha256,
        require_canonical=require_canonical,
    )
    return obj, actual_sha, raw


def validate_root_id_object(obj: Any, *, expected_purpose: str) -> dict[str, Any]:
    """Validate canonical RootId schema per §5."""
    if expected_purpose not in ALLOWED_ROOT_PURPOSES:
        raise CheckError("Invalid expected root purpose")
    rec = _require_exact_keys(obj, frozenset({"schema", "purpose", "nonce"}), label="root_id")
    if rec["schema"] != ROOT_ID_SCHEMA:
        raise CheckError("root_id: unexpected schema")
    if rec["purpose"] != expected_purpose:
        raise CheckError("root_id: purpose mismatch")
    if not is_nonce_hex(rec["nonce"]):
        raise CheckError("root_id: invalid nonce")
    return rec


class VerifiedDirectory:
    """Held no-follow directory descriptor pinned to (dev, ino) and optional .v03-root-id.json."""

    def __init__(
        self,
        abs_path: str,
        *,
        expected_purpose: str | None = None,
        expected_root_id_sha256: str | None = None,
        label: str = "directory",
    ) -> None:
        if (expected_purpose is None) != (expected_root_id_sha256 is None):
            raise CheckError(f"{label}: expected_purpose and expected_root_id_sha256 must be provided together")
        if expected_root_id_sha256 is not None and not is_sha256_hex(expected_root_id_sha256):
            raise CheckError(f"{label}: invalid expected root_id_sha256")
        parts = validate_private_abs_path(abs_path, label=label)
        dir_fd, dir_id = _open_dir_nofollow_parts(parts)
        self._abs_path = abs_path
        self._parts = parts
        self._dir_fd: int | None = dir_fd
        self._dir_id = dir_id
        self._expected_purpose = expected_purpose
        self._expected_root_id_sha256 = expected_root_id_sha256
        self._label = label
        self._root_id_obj: dict[str, Any] | None = None
        if expected_purpose is not None:
            ok = False
            try:
                self._root_id_obj = self._verify_root_id_on_fd(dir_fd)
                ok = True
            finally:
                if not ok:
                    self.close()

    @property
    def abs_path(self) -> str:
        return self._abs_path

    @property
    def dir_fd(self) -> int:
        if self._dir_fd is None:
            raise CheckError(f"{self._label}: directory handle is closed")
        return self._dir_fd

    @property
    def dir_id(self) -> tuple[int, int]:
        return self._dir_id

    @property
    def root_id(self) -> dict[str, Any] | None:
        return copy.deepcopy(self._root_id_obj) if self._root_id_obj is not None else None

    def _verify_root_id_on_fd(self, fd: int) -> dict[str, Any]:
        assert self._expected_purpose is not None and self._expected_root_id_sha256 is not None
        raw, _ = _read_regular_at(fd, ROOT_ID_FILENAME, role=f"{self._label}.root_id")
        obj, _ = parse_strict_json_bytes(
            raw,
            role=f"{self._label}.root_id",
            expected_sha256=self._expected_root_id_sha256,
            require_canonical=True,
        )
        return validate_root_id_object(obj, expected_purpose=self._expected_purpose)

    def recheck(self) -> None:
        """Re-open path no-follow and verify unchanged (dev, ino) and root-id."""
        fd = self.dir_fd
        recheck_fd, new_id = _open_dir_nofollow_parts(self._parts)
        try:
            if new_id != self._dir_id:
                raise CheckError(f"{self._label}: directory was replaced during operation")
            if self._expected_purpose is not None:
                self._verify_root_id_on_fd(fd)
                self._verify_root_id_on_fd(recheck_fd)
        finally:
            try:
                os.close(recheck_fd)
            except OSError:
                pass

    def read_regular_file(self, filename: str, *, role: str = "file") -> tuple[bytes, str]:
        return _read_regular_at(self.dir_fd, filename, role=role)

    def read_strict_json(
        self,
        filename: str,
        *,
        role: str = "file",
        expected_sha256: str | None = None,
        require_canonical: bool = True,
    ) -> tuple[Any, str, bytes]:
        raw, _ = self.read_regular_file(filename, role=role)
        obj, sha = parse_strict_json_bytes(
            raw,
            role=role,
            expected_sha256=expected_sha256,
            require_canonical=require_canonical,
        )
        return obj, sha, raw

    def close(self) -> None:
        if self._dir_fd is not None:
            fd = self._dir_fd
            self._dir_fd = None
            try:
                os.close(fd)
            except OSError:
                pass

    def __enter__(self) -> VerifiedDirectory:
        return self

    def __exit__(self, _exc_type: Any, _exc_val: Any, _exc_tb: Any) -> None:
        self.close()


def publish_canonical_json_once(
    directory: VerifiedDirectory,
    filename: str,
    payload: dict[str, Any],
    *,
    role: str = "artifact",
) -> tuple[str, bytes]:
    """Publish canonical JSON once into a VerifiedDirectory per §6 and §12 failure rules.

    Pre-link failures attempt temporary file cleanup without masking the error.
    Post-link failures (unlink, dir fsync, or directory/root-id recheck) preserve
    whatever exists on disk without deleting the target or retrying automatically.
    """
    if not isinstance(directory, VerifiedDirectory):
        raise CheckError(f"{role}: directory must be a VerifiedDirectory")
    _validate_path_component(filename, label=f"{role}.filename")
    if type(payload) is not dict:
        raise CheckError(f"{role}: payload must be a JSON object")
    if "owner_approved" in payload:
        raise CheckError(f"{role}: payload must not contain owner_approved")

    raw = canonical_json_bytes(payload)
    try:
        _get_fit_checker().verify_json_float_roundtrip(payload)
    except (ValueError, RecursionError) as exc:
        raise CheckError(f"{role}: payload failed float round-trip check") from exc
    digest = hashlib.sha256(raw).hexdigest()

    directory.recheck()
    dir_fd = directory.dir_fd

    try:
        os.stat(filename, dir_fd=dir_fd, follow_symlinks=False)
    except FileNotFoundError:
        pass
    except OSError as exc:
        raise CheckError(f"{role}: destination inspection failed") from exc
    else:
        raise CheckError(f"{role}: destination already exists")

    tmp_name = f".{filename}.{secrets.token_hex(8)}.partial"
    try:
        tmp_fd = os.open(
            tmp_name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o444,
            dir_fd=dir_fd,
        )
    except OSError as exc:
        raise CheckError(f"{role}: publication failed during temporary file creation") from exc

    linked = False
    succeeded = False
    fd_owned_by_stream = False
    try:
        try:
            stream = os.fdopen(tmp_fd, "wb")
            fd_owned_by_stream = True
            with stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
        except OSError as exc:
            raise CheckError(f"{role}: publication failed during temporary file sync") from exc

        try:
            os.link(tmp_name, filename, src_dir_fd=dir_fd, dst_dir_fd=dir_fd, follow_symlinks=False)
            linked = True
        except FileExistsError as exc:
            raise CheckError(f"{role}: destination already exists") from exc
        except OSError as exc:
            raise CheckError(f"{role}: publication failed during link") from exc

        try:
            os.unlink(tmp_name, dir_fd=dir_fd)
        except OSError as exc:
            raise CheckError(
                f"{role}: publication interrupted during temporary file cleanup; target may exist"
            ) from exc

        try:
            os.fsync(dir_fd)
        except OSError as exc:
            raise CheckError(
                f"{role}: publication interrupted during directory fsync; target may exist"
            ) from exc

        try:
            directory.recheck()
        except CheckError as exc:
            raise CheckError(
                f"{role}: publication interrupted during post-publish directory recheck; target may remain in former directory"
            ) from exc
        succeeded = True
    finally:
        if not fd_owned_by_stream:
            try:
                os.close(tmp_fd)
            except OSError:
                pass
        if not succeeded and not linked:
            try:
                os.unlink(tmp_name, dir_fd=dir_fd)
            except OSError:
                pass

    return digest, raw


# ---------------------------------------------------------------------------
# §5, §8, §10 Bootstrap, Git pin, environment, stdlib, sys.path & module whitelist
# ---------------------------------------------------------------------------

def _has_site_or_dist_packages(parts: tuple[str, ...]) -> bool:
    return any(comp in ("site-packages", "dist-packages") for comp in parts)


def verify_isolated_startup_flags() -> None:
    """Verify interpreter was started with -I -S -B per §10."""
    if not (sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode):
        raise CheckError("Interpreter must be started with -I -S -B")


def verify_no_forbidden_preauth_modules() -> None:
    """Verify no known producer/numerical/third-party modules are loaded before authorization."""
    for name in list(sys.modules):
        if type(name) is not str:
            continue
        top = name.split(".", 1)[0]
        if name in FORBIDDEN_PREAUTH_MODULES or top in FORBIDDEN_PREAUTH_MODULES:
            raise CheckError(f"Forbidden pre-authorization module loaded: {name}")


def _resolve_git_in_path(path_env: str) -> str | None:
    """Resolve 'git' along path_env; reject shadowing symlink dirs/entries or empty PATH segments."""
    if type(path_env) is not str or not path_env:
        raise CheckError("git_pin: fixed PATH must be a non-empty string")
    for entry in path_env.split(":"):
        if not entry:
            raise CheckError("git_pin: empty entry in fixed PATH rejected")
        dir_parts = validate_private_abs_path(entry, label="git_pin.PATH")
        try:
            dir_fd, _ = _open_dir_nofollow_parts(dir_parts)
        except CheckError:
            # Missing directory in PATH is allowed to be skipped, but an existing symlink
            # or non-directory component earlier in PATH must be rejected.
            cur = ""
            for comp in dir_parts:
                cur = f"{cur}/{comp}"
                try:
                    st_c = os.lstat(cur)
                except FileNotFoundError:
                    break
                except OSError as exc:
                    raise CheckError("git_pin: failed inspecting PATH directory") from exc
                if stat.S_ISLNK(st_c.st_mode) or not stat.S_ISDIR(st_c.st_mode):
                    raise CheckError("git_pin: symlink or non-directory PATH component rejected")
            continue
        try:
            try:
                st = os.lstat("git", dir_fd=dir_fd)
            except FileNotFoundError:
                continue
            except OSError as exc:
                raise CheckError("git_pin: failed inspecting git entry in PATH") from exc
            if stat.S_ISLNK(st.st_mode):
                raise CheckError("git_pin: symlink git entry in PATH rejected")
            if stat.S_ISREG(st.st_mode) and bool(st.st_mode & 0o111):
                return f"{entry}/git"
        finally:
            try:
                os.close(dir_fd)
            except OSError:
                pass
    return None


def verify_git_pin(git_pin: Any) -> str:
    """Verify GitPin schema, /usr/bin/git real-file SHA-256, and FORMAL_GIT_PATH resolution.

    Per DECISIONS-11A N1, no-follow symlink checks apply only to /usr/bin/git and its
    parent directories; the second PATH entry (/bin, often a symlink on merged-/usr) is
    not inspected once /usr/bin/git resolves first.
    """
    pin = _require_exact_keys(git_pin, frozenset({"executable", "sha256"}), label="git_pin")
    if pin["executable"] != FORMAL_GIT_EXECUTABLE:
        raise CheckError("git_pin: executable must be /usr/bin/git")
    if not is_sha256_hex(pin["sha256"]):
        raise CheckError("git_pin: invalid sha256")

    _, actual_sha = read_regular_bytes(FORMAL_GIT_EXECUTABLE, role="git_executable")
    if actual_sha != pin["sha256"]:
        raise CheckError(
            f"git_pin: /usr/bin/git SHA-256 mismatch (expected {pin['sha256']}, got {actual_sha})"
        )

    if _resolve_git_in_path(FORMAL_GIT_PATH) != FORMAL_GIT_EXECUTABLE:
        raise CheckError("git_pin: fixed PATH does not resolve git to /usr/bin/git")
    return actual_sha


_PEP503_RUN_RE = re.compile(r"[-_.]+")
_PEP508_NAME_RE = re.compile(r"\A(?:[A-Za-z0-9]|[A-Za-z0-9][A-Za-z0-9._-]*[A-Za-z0-9])\Z", re.ASCII)
_RESERVED_DEP_DIST_NORMS = frozenset({"numpy", "virtualgpu"})
REQUIRED_ENV_LIBRARY_ROLES = frozenset({"libm", "numpy_core", "numpy_linalg", "openblas"})


def _normalize_pep503_name(name: str) -> str:
    return _PEP503_RUN_RE.sub("-", name).lower()


def validate_fit_environment_expectation(obj: Any) -> dict[str, Any]:
    """Validate complete SCHEMAS-v10 §8 & DECISIONS-29A schema of validation/v03-fit-environment.json."""
    rec = _require_exact_keys(
        obj,
        frozenset(
            {"python", "git", "numpy", "dependency_wheels", "libraries", "openblas_version", "threads"}
        ),
        label="environment_expectation",
    )
    py_exp = _require_exact_keys(
        rec["python"],
        frozenset({"implementation", "version", "executable_sha256"}),
        label="environment_expectation.python",
    )
    if py_exp["implementation"] != "cpython":
        raise CheckError("environment_expectation.python.implementation: must be 'cpython'")
    if type(py_exp["version"]) is not str or not py_exp["version"]:
        raise CheckError("environment_expectation.python.version: expected non-empty str")
    if not is_sha256_hex(py_exp["executable_sha256"]):
        raise CheckError("environment_expectation.python.executable_sha256: invalid sha256")

    git_pin = _require_exact_keys(
        rec["git"], frozenset({"executable", "sha256"}), label="environment_expectation.git"
    )
    if git_pin["executable"] != FORMAL_GIT_EXECUTABLE or not is_sha256_hex(git_pin["sha256"]):
        raise CheckError("environment_expectation.git: invalid GitPin")

    np_exp = _require_exact_keys(
        rec["numpy"],
        frozenset({"version", "wheel_sha256"}),
        label="environment_expectation.numpy",
    )
    if type(np_exp["version"]) is not str or not np_exp["version"]:
        raise CheckError("environment_expectation.numpy.version: expected non-empty str")
    if not is_sha256_hex(np_exp["wheel_sha256"]):
        raise CheckError("environment_expectation.numpy.wheel_sha256: invalid sha256")

    dep_wheels = rec["dependency_wheels"]
    if type(dep_wheels) is not list:
        raise CheckError("environment_expectation.dependency_wheels: expected list")
    prev_dist: str | None = None
    seen_norm_dists: set[str] = set()
    for idx, dw_raw in enumerate(dep_wheels):
        dw = _require_exact_keys(
            dw_raw,
            frozenset({"distribution", "version", "wheel_sha256", "roles"}),
            label=f"environment_expectation.dependency_wheels[{idx}]",
        )
        if type(dw["distribution"]) is not str or _PEP508_NAME_RE.fullmatch(dw["distribution"]) is None:
            raise CheckError(
                f"environment_expectation.dependency_wheels[{idx}].distribution: invalid PEP 508 distribution name"
            )
        norm_dist = _normalize_pep503_name(dw["distribution"])
        if norm_dist in _RESERVED_DEP_DIST_NORMS:
            raise CheckError(
                f"environment_expectation.dependency_wheels[{idx}].distribution: reserved distribution name rejected"
            )
        if type(dw["version"]) is not str or not dw["version"]:
            raise CheckError(
                f"environment_expectation.dependency_wheels[{idx}].version: expected non-empty str"
            )
        if not is_sha256_hex(dw["wheel_sha256"]):
            raise CheckError(
                f"environment_expectation.dependency_wheels[{idx}].wheel_sha256: invalid sha256"
            )
        roles = dw["roles"]
        if type(roles) is not list:
            raise CheckError(f"environment_expectation.dependency_wheels[{idx}].roles: expected list")
        seen_role_members: set[str] = set()
        for r_idx, role_raw in enumerate(roles):
            wr = _require_exact_keys(
                role_raw,
                frozenset({"distribution", "member", "sha256"}),
                label=f"environment_expectation.dependency_wheels[{idx}].roles[{r_idx}]",
            )
            if wr["distribution"] != dw["distribution"]:
                raise CheckError(
                    f"environment_expectation.dependency_wheels[{idx}].roles[{r_idx}].distribution: must equal parent distribution"
                )
            validate_wheel_member_path(
                wr["member"],
                label=f"environment_expectation.dependency_wheels[{idx}].roles[{r_idx}].member",
            )
            if wr["member"] in seen_role_members:
                raise CheckError(
                    f"environment_expectation.dependency_wheels[{idx}].roles: duplicate member rejected"
                )
            seen_role_members.add(wr["member"])
            if not is_sha256_hex(wr["sha256"]):
                raise CheckError(
                    f"environment_expectation.dependency_wheels[{idx}].roles[{r_idx}].sha256: invalid"
                )
        if prev_dist is not None and not (prev_dist < dw["distribution"]):
            raise CheckError(
                "environment_expectation.dependency_wheels: must be strictly sorted by unique distribution"
            )
        if norm_dist in seen_norm_dists:
            raise CheckError(
                "environment_expectation.dependency_wheels: duplicate distribution after PEP 503 normalization rejected"
            )
        prev_dist = dw["distribution"]
        seen_norm_dists.add(norm_dist)

    libs = rec["libraries"]
    if type(libs) is not dict or not REQUIRED_ENV_LIBRARY_ROLES.issubset(libs.keys()):
        raise CheckError(
            "environment_expectation.libraries: must be object containing required roles "
            "(libm, numpy_core, numpy_linalg, openblas)"
        )
    if not is_sha256_hex(libs["libm"]):
        raise CheckError("environment_expectation.libraries.libm: invalid sha256")
    for role_name, role_val in libs.items():
        if type(role_name) is not str or not role_name:
            raise CheckError("environment_expectation.libraries: invalid role key")
        if role_name == "libm":
            continue
        wr = _require_exact_keys(
            role_val,
            frozenset({"distribution", "member", "sha256"}),
            label=f"environment_expectation.libraries.{role_name}",
        )
        if type(wr["distribution"]) is not str or not wr["distribution"]:
            raise CheckError(f"environment_expectation.libraries.{role_name}.distribution: invalid")
        validate_wheel_member_path(
            wr["member"], label=f"environment_expectation.libraries.{role_name}.member"
        )
        if not is_sha256_hex(wr["sha256"]):
            raise CheckError(f"environment_expectation.libraries.{role_name}.sha256: invalid")

    if type(rec["openblas_version"]) is not str or not rec["openblas_version"]:
        raise CheckError("environment_expectation.openblas_version: expected non-empty str")

    threads = _require_exact_keys(
        rec["threads"],
        frozenset({"openblas", "omp_num_threads_env"}),
        label="environment_expectation.threads",
    )
    if not is_exact_int(threads["openblas"]) or threads["openblas"] != 1:
        raise CheckError("environment_expectation.threads.openblas: must be exact int 1")
    if threads["omp_num_threads_env"] != "1":
        raise CheckError("environment_expectation.threads.omp_num_threads_env: must be '1'")

    return rec


def _parse_proc_maps_libm(maps_text: str) -> list[tuple[str, int, int, int]]:
    """Parse /proc/self/maps lines mentioning libm.so*, preserving full path (incl. ' (deleted)').

    Returns list of ``(full_pathname, dev_major, dev_minor, inode)``.
    """
    entries: list[tuple[str, int, int, int]] = []
    for line in maps_text.splitlines():
        parts = line.split(None, 5)
        if len(parts) < 6:
            continue
        dev_str = parts[3]
        ino_str = parts[4]
        pathname = parts[5].strip()
        if not pathname.startswith("/"):
            continue
        # Match any mapping whose path basename starts with libm.so (supports spaces in parent dirs and ' (deleted)')
        base_candidate = os.path.basename(pathname)
        if not base_candidate.startswith("libm.so"):
            continue
        if HEX_DEV_RE.fullmatch(dev_str) is None or INDEX_TOKEN_RE.fullmatch(ino_str) is None:
            raise CheckError("checker_env.libm: malformed device/inode in /proc/self/maps")
        maj_hex, min_hex = dev_str.split(":", 1)
        entries.append((pathname, int(maj_hex, 16), int(min_hex, 16), int(ino_str)))
    return entries


def observe_and_verify_checker_environment(
    env_expectation: Any,
    deployment: dict[str, Any],
) -> dict[str, Any]:
    """Observe and verify checker-applicable CPython, libm, and x86_64 pins per §8 & DECISIONS-16 B-6.

    Validates full ``v03-fit-environment.json`` schema and exact library role set equality
    with deployment, verifies ``/proc/self/exe`` and ``/proc/self/maps`` ``(dev, ino)``
    without skipping mismatches, and rejects `` (deleted)`` mappings.
    Does NOT load NumPy or OpenBLAS and does NOT require producer-only thread env vars.
    """
    env_rec = validate_fit_environment_expectation(env_expectation)
    py_exp = env_rec["python"]
    libs_exp = env_rec["libraries"]
    expected_libm_sha = libs_exp["libm"]

    dep_rt = deployment["runtime"]
    dep_interp = dep_rt["interpreter"]
    dep_libs = dep_rt["libraries"]
    if set(libs_exp.keys()) != set(dep_libs.keys()):
        raise CheckError("checker_env: deployment library role set disagrees with environment expectation")
    dep_libm = dep_libs["libm"]

    exp_dep_dists = {dw["distribution"] for dw in env_rec["dependency_wheels"]}
    dep_dw = dep_rt.get("dependency_wheels")
    if type(dep_dw) is not list:
        raise CheckError("checker_env: deployment dependency_wheels missing or not a list")
    priv_dep_dists: set[str] = set()
    for dw in dep_dw:
        if type(dw) is not dict or type(dw.get("distribution")) is not str or not dw["distribution"]:
            raise CheckError("checker_env: invalid deployment dependency_wheels entry")
        if dw["distribution"] in priv_dep_dists:
            raise CheckError("checker_env: duplicate distribution in deployment dependency_wheels")
        priv_dep_dists.add(dw["distribution"])
    if priv_dep_dists != exp_dep_dists:
        raise CheckError(
            "checker_env: deployment dependency_wheels distribution set disagrees with environment expectation"
        )

    # 1. Architecture
    if platform.machine() != "x86_64":
        raise CheckError("checker_env: architecture must be x86_64")

    # 2. Actual running interpreter path, /proc/self/exe identity, implementation, version, SHA-256
    actual_exe = sys.executable
    validate_private_abs_path(actual_exe, label="checker_env.python.path")
    if actual_exe != dep_interp:
        raise CheckError("checker_env.python.path: running interpreter disagrees with deployment")
    if sys.implementation.name != "cpython":
        raise CheckError("checker_env.python.implementation: running interpreter is not cpython")
    actual_ver = platform.python_version()
    if actual_ver != py_exp["version"]:
        raise CheckError("checker_env.python.version: running version disagrees with expectation")

    _, actual_py_sha, exe_st = _read_regular_bytes_with_stat(actual_exe, role="checker_env.python")
    if actual_py_sha != py_exp["executable_sha256"]:
        raise CheckError("checker_env.python.sha256: running interpreter SHA-256 mismatch")

    try:
        proc_exe_link = os.readlink("/proc/self/exe")
        proc_exe_st = os.stat("/proc/self/exe")
    except OSError as exc:
        raise CheckError("checker_env.python: cannot inspect /proc/self/exe") from exc
    if proc_exe_link != actual_exe or (proc_exe_st.st_dev, proc_exe_st.st_ino) != (
        exe_st.st_dev,
        exe_st.st_ino,
    ):
        raise CheckError("checker_env.python: /proc/self/exe disagrees with opened interpreter binary")

    # 3. Actual mapped libm path (full field incl. '(deleted)'), (dev, ino), and real-file SHA-256
    validate_private_abs_path(dep_libm, label="checker_env.libm.path")
    try:
        with open("/proc/self/maps", "r", encoding="utf-8") as maps_fh:
            maps_text = maps_fh.read()
    except OSError as exc:
        raise CheckError("checker_env.libm: cannot read /proc/self/maps") from exc

    libm_entries = _parse_proc_maps_libm(maps_text)
    if not libm_entries:
        raise CheckError("checker_env.libm: no libm mapping observed in /proc/self/maps")

    _, actual_libm_sha, libm_st = _read_regular_bytes_with_stat(dep_libm, role="checker_env.libm")
    expected_dev_maj = os.major(libm_st.st_dev)
    expected_dev_min = os.minor(libm_st.st_dev)
    expected_ino = libm_st.st_ino

    for pathname, maj, min_, ino in libm_entries:
        if pathname != dep_libm:
            raise CheckError("checker_env.libm: mapped libm path disagrees or is marked deleted")
        if (maj, min_, ino) != (expected_dev_maj, expected_dev_min, expected_ino):
            raise CheckError("checker_env.libm: mapped libm device/inode disagrees with opened file")

    if actual_libm_sha != expected_libm_sha:
        raise CheckError("checker_env.libm.sha256: libm SHA-256 mismatch")

    return {
        "python": {
            "path": actual_exe,
            "implementation": "cpython",
            "version": actual_ver,
            "sha256": actual_py_sha,
        },
        "libm": {
            "path": dep_libm,
            "sha256": actual_libm_sha,
        },
        "architecture": "x86_64",
    }


def derive_actual_stdlib_roots() -> list[str]:
    """Independently derive actual ordered stdlib roots per §5."""
    stdlib = sysconfig.get_path("stdlib")
    platstdlib = sysconfig.get_path("platstdlib")
    if type(stdlib) is not str or type(platstdlib) is not str:
        raise CheckError("Interpreter failed to report stdlib/platstdlib paths")
    candidates = [stdlib, platstdlib, f"{platstdlib}/lib-dynload"]
    deduped: list[str] = []
    for item in candidates:
        if item not in deduped:
            deduped.append(item)
    return deduped


def _validate_real_stdlib_roots_list(roots: list[str], *, label: str) -> list[str]:
    if type(roots) is not list or not roots:
        raise CheckError(f"{label}: expected non-empty list")
    seen: set[str] = set()
    for root in roots:
        parts = validate_private_abs_path(root, label=label)
        if root in seen:
            raise CheckError(f"{label}: duplicate entry rejected")
        seen.add(root)
        if _has_site_or_dist_packages(parts):
            raise CheckError(f"{label}: site-packages/dist-packages rejected")
        dir_fd, _ = _open_dir_nofollow_parts(parts)
        try:
            os.close(dir_fd)
        except OSError:
            pass
    return list(roots)


def verify_standard_library(declared: Any) -> list[str]:
    """Verify StandardLibrary roots for canonical real directories, order, and equality."""
    obj = _require_exact_keys(declared, frozenset({"roots"}), label="standard_library")
    roots = _validate_real_stdlib_roots_list(obj["roots"], label="standard_library.roots")
    actual = _validate_real_stdlib_roots_list(
        derive_actual_stdlib_roots(), label="standard_library.observed"
    )
    if roots != actual:
        raise CheckError("standard_library.roots: mismatch with observed interpreter stdlib roots")
    return roots


def _expected_stdlib_zip_path(actual_stdlib_roots: list[str]) -> str:
    """Return the single interpreter-defined stdlib zip path per DECISIONS-23 A1.

    Must equal ``dirname(<actual stdlib path>) + "/python{major}{minor}.zip"`` where
    version comes from the running interpreter and the path satisfies private path grammar.
    """
    parent = os.path.dirname(actual_stdlib_roots[0])
    zip_path = f"{parent}/python{sys.version_info.major}{sys.version_info.minor}.zip"
    validate_private_abs_path(zip_path, label="import_paths.stdlib_zip")
    return zip_path


def verify_default_sys_path(
    default_sys_path: Any,
    *,
    expected_stdlib_roots: list[str] | None = None,
    expected_checkout: str | None = None,
) -> list[str]:
    """Validate interpreter default_sys_path against observed stdlib roots per DECISIONS-20 §4 & 23 A1.

    Every entry in ``default_sys_path`` must be canonical, unique, and free of
    ``site-packages``/``dist-packages``. At most one zip entry is permitted: if present,
    it must be the FIRST entry and equal ``dirname(<actual stdlib>) + "/python{major}{minor}.zip"``
    for the running interpreter, and must not exist on disk (regular file or symlink).
    All remaining entries must match the ordered interpreter standard-library roots
    (and ``expected_stdlib_roots`` when provided) in exact order. If ``expected_checkout``
    is given, current ``list(sys.path)`` must already equal
    ``[*default_sys_path, expected_checkout]`` without reassigning or reordering.

    Trust-boundary limitation (DECISIONS-20 §4): already-running code in the process can
    forge ``default_sys_path``, module objects, specs, or ``sys.modules``; the checker
    cannot defend against an already-compromised interpreter or launcher.
    """
    if type(default_sys_path) is not list or not default_sys_path:
        raise CheckError("import_paths.default_sys_path: expected non-empty list")

    actual_stdlib = _validate_real_stdlib_roots_list(
        derive_actual_stdlib_roots(), label="standard_library.observed"
    )
    if expected_stdlib_roots is not None:
        declared_stdlib = _validate_real_stdlib_roots_list(
            expected_stdlib_roots, label="standard_library.roots"
        )
        if declared_stdlib != actual_stdlib:
            raise CheckError("import_paths.default_sys_path: stdlib roots disagree with observed interpreter")

    expected_zip = _expected_stdlib_zip_path(actual_stdlib)

    seen_def: set[str] = set()
    non_zip_entries: list[str] = []
    for idx, item in enumerate(default_sys_path):
        parts = validate_private_abs_path(item, label="import_paths.default_sys_path")
        if item in seen_def:
            raise CheckError("import_paths.default_sys_path: duplicate entry rejected")
        seen_def.add(item)
        if _has_site_or_dist_packages(parts):
            raise CheckError("import_paths.default_sys_path: site-packages/dist-packages rejected")
        leaf = parts[-1]
        if item == expected_zip:
            if idx != 0:
                raise CheckError("import_paths: standard pythonXY.zip entry must appear first")
            parent_fd, _ = _open_dir_nofollow_parts(parts[:-1])
            try:
                try:
                    os.lstat(leaf, dir_fd=parent_fd)
                except FileNotFoundError:
                    pass
                else:
                    raise CheckError("import_paths: pythonXY.zip entry must not exist")
            finally:
                try:
                    os.close(parent_fd)
                except OSError:
                    pass
        elif PYTHON_ZIP_RE.fullmatch(leaf) is not None:
            raise CheckError("import_paths: non-standard or misplaced pythonXY.zip entry rejected")
        else:
            dir_fd, _ = _open_dir_nofollow_parts(parts)
            try:
                os.close(dir_fd)
            except OSError:
                pass
            non_zip_entries.append(item)

    if non_zip_entries != actual_stdlib:
        raise CheckError(
            "import_paths.default_sys_path: non-zip entries do not match observed interpreter stdlib roots"
        )

    if expected_checkout is not None:
        validate_private_abs_path(expected_checkout, label="import_paths.checkout")
        if expected_checkout in seen_def:
            raise CheckError("import_paths.default_sys_path: must not contain checkout")
        if list(sys.path) != [*default_sys_path, expected_checkout]:
            raise CheckError("import_paths: actual sys.path disagrees with default_sys_path + checkout")

    return list(default_sys_path)


def verify_checker_import_paths(
    declared_import_paths: Any,
    *,
    checkout: str,
    default_sys_path: list[str],
    numpy_root: str,
    formal_wheel_root: str,
    dependency_wheel_roots: list[str] | tuple[str, ...] = (),
    stdlib_roots: list[str] | None = None,
) -> list[str]:
    """Verify full import_paths order and checker sys.path per DECISIONS-16 A2, 17A, 17B-1, 20 & 29.

    1. Validates ``default_sys_path`` against actual interpreter stdlib roots (and
       ``stdlib_roots`` when supplied) per DECISIONS-20 §4.
    2. Checks the FULL ``declared_import_paths`` BEFORE removing all wheel roots:
       - ``default_sys_path`` appears contiguously first in exact original order;
       - every wheel root (``numpy_root``, ``formal_wheel_root``, and each entry of
         ``dependency_wheel_roots``, all pairwise distinct) appears once immediately
         after ``default_sys_path`` and before ``checkout`` (in any relative order);
       - ``checkout`` appears once as the final element;
       - no extra entries, no duplicates.
       Per DECISIONS-20 §1 & 29, ``site-packages``/``dist-packages`` is NOT rejected inside
       producer wheel roots; it is rejected only in stdlib, ``default_sys_path``, and the
       checker's ``sys.path`` after removing all wheel roots.
    3. Removes ONLY the approved wheel roots, verifies absent pythonXY.zip
       or real no-follow directories, and requires exact equality to current ``list(sys.path)``
       without reassigning or reordering ``sys.path``.
    """
    validate_private_abs_path(checkout, label="import_paths.checkout")
    validate_private_abs_path(numpy_root, label="import_paths.numpy_root")
    validate_private_abs_path(formal_wheel_root, label="import_paths.formal_wheel_root")
    if type(dependency_wheel_roots) not in (list, tuple):
        raise CheckError("import_paths.dependency_wheel_roots: expected list or tuple")
    dep_roots: list[str] = []
    for idx, dep_root in enumerate(dependency_wheel_roots):
        validate_private_abs_path(dep_root, label=f"import_paths.dependency_wheel_roots[{idx}]")
        dep_roots.append(dep_root)
    all_wheel_roots = [numpy_root, formal_wheel_root, *dep_roots]
    wheel_root_set = set(all_wheel_roots)
    if len(wheel_root_set) != len(all_wheel_roots):
        raise CheckError("import_paths: wheel roots must be distinct")

    validated_def = verify_default_sys_path(
        default_sys_path, expected_stdlib_roots=stdlib_roots
    )
    seen_def = set(validated_def)
    if checkout in seen_def or any(wr in seen_def for wr in all_wheel_roots):
        raise CheckError("import_paths.default_sys_path: must not contain checkout or wheel roots")

    if type(declared_import_paths) is not list or not declared_import_paths:
        raise CheckError("import_paths: expected non-empty list")

    seen: set[str] = set()
    for item in declared_import_paths:
        validate_private_abs_path(item, label="import_paths")
        if item in seen:
            raise CheckError("import_paths: duplicate entry rejected")
        seen.add(item)

    # DECISIONS-17B-1 & DECISIONS-29: validate FULL import_paths order BEFORE removing all wheel roots
    n_def = len(validated_def)
    n_wheels = len(all_wheel_roots)
    if len(declared_import_paths) != n_def + n_wheels + 1:
        raise CheckError("import_paths: unexpected length (must be default_sys_path + wheel roots + checkout)")
    if declared_import_paths[:n_def] != validated_def:
        raise CheckError("import_paths: default interpreter sys.path items must appear contiguously first")
    middle_wheels = declared_import_paths[n_def : n_def + n_wheels]
    if set(middle_wheels) != wheel_root_set:
        raise CheckError(
            "import_paths: wheel roots must appear immediately after default sys.path and before checkout"
        )
    if declared_import_paths[-1] != checkout:
        raise CheckError("import_paths: checkout must appear once as the final element")

    expected_checker_paths = [
        item for item in declared_import_paths if item not in wheel_root_set
    ]

    actual_stdlib = _validate_real_stdlib_roots_list(
        derive_actual_stdlib_roots(), label="standard_library.observed"
    )
    expected_zip = _expected_stdlib_zip_path(actual_stdlib)

    for idx, item in enumerate(expected_checker_paths):
        parts = validate_private_abs_path(item, label="import_paths.checker")
        if _has_site_or_dist_packages(parts):
            raise CheckError("import_paths: site-packages/dist-packages rejected")
        leaf = parts[-1]
        if item == expected_zip:
            if idx != 0:
                raise CheckError("import_paths: standard pythonXY.zip entry must appear first")
            parent_fd, _ = _open_dir_nofollow_parts(parts[:-1])
            try:
                try:
                    os.lstat(leaf, dir_fd=parent_fd)
                except FileNotFoundError:
                    pass
                else:
                    raise CheckError("import_paths: pythonXY.zip entry must not exist")
            finally:
                try:
                    os.close(parent_fd)
                except OSError:
                    pass
        elif PYTHON_ZIP_RE.fullmatch(leaf) is not None:
            raise CheckError("import_paths: non-standard or misplaced pythonXY.zip entry rejected")
        else:
            dir_fd, _ = _open_dir_nofollow_parts(parts)
            try:
                os.close(dir_fd)
            except OSError:
                pass

    if list(sys.path) != expected_checker_paths:
        raise CheckError("import_paths: actual sys.path disagrees with derived checker import_paths")
    return expected_checker_paths


def _path_within_any_root(path: str, roots: list[str]) -> bool:
    for root in roots:
        if path == root or path.startswith(root + "/"):
            return True
    return False


CHECKER_ENTRY_REL_PATH = "validation/v03_check_fit.py"


def _verify_module_whitelist(
    *,
    checkout: str,
    stdlib_roots: list[str],
    allowed_checkout_paths: frozenset[str] | set[str],
    comparison_code_sha256: dict[str, str] | None,
    tag_blobs_by_path: dict[str, bytes] | None,
    require_all_checker_roots: bool,
) -> dict[str, str]:
    """Full whitelist audit of sys.modules per DECISIONS-16 B-5 & DECISIONS-20 §4.

    Categories permitted:
      - Built-in: name in ``sys.builtin_module_names``, ``ModuleSpec`` with
        ``origin == 'built-in'`` and ``loader is importlib.machinery.BuiltinImporter``.
      - Frozen: ``_imp.is_frozen(name)`` is True, ``ModuleSpec`` with
        ``origin == 'frozen'`` and ``loader is importlib.machinery.FrozenImporter``.
      - Stdlib: real no-follow regular file under verified ``stdlib_roots`` (plus
        exact identity check for stdlib ``typing.io`` / ``typing.re``).
      - Repo checker code: real no-follow regular file in ``allowed_checkout_paths``
        (and matching ``comparison_code_sha256`` + tagged Git blobs post-auth).
      - Namespace package: ONLY ``validation``, with ``__path__ == [f'{checkout}/validation']``.
      - ``__main__``: must be the exact checker entry file ``<checkout>/validation/v03_check_fit.py``.

    Limitation (DECISIONS-20 §4): code already running in the process can forge module
    objects, specs, or ``sys.modules``; the checker cannot defend against an already
    compromised interpreter or launcher.
    """
    checkout_parts = validate_private_abs_path(checkout, label="checkout")
    validated_stdlib = _validate_real_stdlib_roots_list(stdlib_roots, label="stdlib_roots")
    prefix = checkout + "/"
    expected_main_file = f"{checkout}/{CHECKER_ENTRY_REL_PATH}"
    expected_validation_dir = f"{checkout}/validation"

    main_mod = sys.modules.get("__main__")
    if main_mod is None:
        raise CheckError("Loaded module audit: __main__ is absent")
    main_file = getattr(main_mod, "__file__", None)
    if type(main_file) is not str or not main_file:
        raise CheckError("Loaded module audit: __main__ must be a real file (rejecting -c)")
    if main_file != expected_main_file:
        raise CheckError("Loaded module audit: __main__ must be the exact checker entry file")

    verified_paths: dict[str, str] = {}

    for mod_name, mod in list(sys.modules.items()):
        if mod is None:
            continue
        if type(mod_name) is not str or not mod_name:
            raise CheckError("Loaded module audit: invalid module name in sys.modules")

        top = mod_name.split(".", 1)[0]
        if mod_name in FORBIDDEN_PREAUTH_MODULES or top in FORBIDDEN_PREAUTH_MODULES:
            raise CheckError(f"Forbidden module loaded: {mod_name}")

        mod_file = getattr(mod, "__file__", None)
        if mod_file is not None:
            if type(mod_file) is not str or not mod_file:
                raise CheckError(f"Loaded module has non-string __file__: {mod_name}")
            parts = validate_private_abs_path(mod_file, label="loaded_module")
            if _has_site_or_dist_packages(parts):
                raise CheckError(f"Loaded module from site-packages/dist-packages rejected: {mod_name}")

            if mod_file.startswith(prefix):
                rel = mod_file[len(prefix):]
                validate_repo_relative_path(rel, label="loaded_module")
                if rel not in allowed_checkout_paths:
                    raise CheckError(f"Loaded local module not in approved whitelist: {rel}")
                raw, actual_sha = read_regular_bytes(mod_file, role="loaded_module")
                if comparison_code_sha256 is not None:
                    if rel not in comparison_code_sha256 or actual_sha != comparison_code_sha256[rel]:
                        raise CheckError(f"Loaded module SHA-256 mismatch for {rel}")
                if tag_blobs_by_path is not None:
                    if rel not in tag_blobs_by_path or tag_blobs_by_path[rel] != raw:
                        raise CheckError(f"Loaded module bytes differ from tagged Git blob for {rel}")
                verified_paths[rel] = actual_sha
            elif _path_within_any_root(mod_file, validated_stdlib):
                if mod_name == "__main__":
                    raise CheckError("Loaded module audit: __main__ must be the exact checker entry file")
                # Confirm stdlib file is a real no-follow regular file (does not hash all stdlib)
                dir_fd, _ = _open_dir_nofollow_parts(parts[:-1])
                try:
                    fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)
                    try:
                        st = os.fstat(fd)
                        if not stat.S_ISREG(st.st_mode):
                            raise CheckError(f"Loaded stdlib module is not a regular file: {mod_name}")
                    finally:
                        os.close(fd)
                except OSError as exc:
                    raise CheckError(f"Loaded stdlib module failed no-follow check: {mod_name}") from exc
                finally:
                    try:
                        os.close(dir_fd)
                    except OSError:
                        pass
            else:
                raise CheckError(f"Loaded module outside approved checkout and stdlib: {mod_name}")
        else:
            if mod_name == "__main__":
                raise CheckError("Loaded module audit: __main__ must have a real __file__")
            spec = getattr(mod, "__spec__", None)
            if spec is None:
                if mod_name in ("typing.io", "typing.re"):
                    parent_typing = sys.modules.get("typing")
                    attr = mod_name.split(".", 1)[1]
                    if (
                        parent_typing is not None
                        and type(getattr(parent_typing, "__file__", None)) is str
                        and _path_within_any_root(parent_typing.__file__, validated_stdlib)
                        and getattr(parent_typing, attr, None) is mod
                    ):
                        continue
                raise CheckError(f"Loaded module without __file__ or __spec__ rejected: {mod_name}")
            origin = getattr(spec, "origin", None)
            loader = getattr(spec, "loader", None)
            if (
                origin == "built-in"
                and isinstance(spec, importlib.machinery.ModuleSpec)
                and mod_name in sys.builtin_module_names
                and loader is importlib.machinery.BuiltinImporter
            ):
                continue
            if (
                origin == "frozen"
                and isinstance(spec, importlib.machinery.ModuleSpec)
                and _imp.is_frozen(mod_name)
                and loader is importlib.machinery.FrozenImporter
            ):
                continue
            search_locs = getattr(spec, "submodule_search_locations", None)
            mod_path = getattr(mod, "__path__", None)
            if origin is None and search_locs is not None and mod_path is not None:
                if mod_name != "validation":
                    raise CheckError(f"Disallowed namespace package rejected: {mod_name}")
                path_list = list(mod_path)
                if path_list != [expected_validation_dir]:
                    raise CheckError(f"Namespace package __path__ outside allowed directories: {mod_name}")
                p_parts = validate_private_abs_path(expected_validation_dir, label="namespace_package.__path__")
                dir_fd, _ = _open_dir_nofollow_parts(p_parts)
                try:
                    os.close(dir_fd)
                except OSError:
                    pass
                continue
            raise CheckError(f"Loaded module without approved classification rejected: {mod_name}")

    if require_all_checker_roots:
        for req_path in CHECKER_REQUIRED_CODE_PATHS:
            if req_path not in verified_paths:
                raise CheckError(f"Required checker root module not loaded: {req_path}")

    fd, _ = _open_dir_nofollow_parts(checkout_parts)
    try:
        os.close(fd)
    except OSError:
        pass
    return verified_paths


def verify_preauth_loaded_modules(checkout: str) -> dict[str, str]:
    """Whitelist audit of sys.modules before authorization using derived interpreter stdlib."""
    actual_stdlib = derive_actual_stdlib_roots()
    return _verify_module_whitelist(
        checkout=checkout,
        stdlib_roots=actual_stdlib,
        allowed_checkout_paths=CHECKER_REQUIRED_CODE_PATHS,
        comparison_code_sha256=None,
        tag_blobs_by_path=None,
        require_all_checker_roots=True,
    )


def verify_loaded_checker_modules(
    *,
    checkout: str,
    comparison_code_sha256: dict[str, str],
    tag_blobs_by_path: dict[str, bytes],
    stdlib_roots: list[str],
) -> dict[str, str]:
    """Full post-authorization whitelist audit of sys.modules against tag blobs and stdlib."""
    for req_path in CHECKER_REQUIRED_CODE_PATHS:
        if req_path not in comparison_code_sha256:
            raise CheckError(f"comparison_code_sha256 missing required checker root: {req_path}")
    return _verify_module_whitelist(
        checkout=checkout,
        stdlib_roots=stdlib_roots,
        allowed_checkout_paths=set(comparison_code_sha256.keys()),
        comparison_code_sha256=comparison_code_sha256,
        tag_blobs_by_path=tag_blobs_by_path,
        require_all_checker_roots=True,
    )


# ---------------------------------------------------------------------------
# §10 & DECISIONS-16 A1 Repository admission & 6-command offline Git reader
# ---------------------------------------------------------------------------

def _check_no_entry(dir_fd: int, name: str, *, label: str) -> None:
    try:
        os.lstat(name, dir_fd=dir_fd)
    except FileNotFoundError:
        return
    except OSError as exc:
        raise CheckError(f"{label}: failed inspecting forbidden repository entry") from exc
    raise CheckError(f"{label}: forbidden repository feature present")


def _check_optional_real_dir(parent_fd: int, name: str, *, label: str) -> int | None:
    """If name exists under parent_fd, require it to be a real non-symlink dir and return its fd."""
    try:
        st = os.lstat(name, dir_fd=parent_fd)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise CheckError(f"{label}: cannot stat directory") from exc
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise CheckError(f"{label}: must be a real non-symlink directory")
    try:
        return os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)
    except OSError as exc:
        raise CheckError(f"{label}: failed opening directory no-follow") from exc


def _check_optional_real_ref_chain(refs_fd: int, parts: tuple[str, ...], *, label: str) -> None:
    """Validate optional loose ref chain under .git/refs: every existing component is non-symlink."""
    cur_fd = refs_fd
    opened_fds: list[int] = []
    try:
        for idx, comp in enumerate(parts):
            try:
                st = os.lstat(comp, dir_fd=cur_fd)
            except FileNotFoundError:
                return
            except OSError as exc:
                raise CheckError(f"{label}: cannot inspect ref path component") from exc
            if stat.S_ISLNK(st.st_mode):
                raise CheckError(f"{label}: symlink along fixed ref path rejected")
            if idx + 1 < len(parts):
                if not stat.S_ISDIR(st.st_mode):
                    raise CheckError(f"{label}: ref parent is not a directory")
                try:
                    nxt = os.open(comp, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=cur_fd)
                except OSError as exc:
                    raise CheckError(f"{label}: cannot open ref parent no-follow") from exc
                opened_fds.append(nxt)
                cur_fd = nxt
            else:
                if not stat.S_ISREG(st.st_mode):
                    raise CheckError(f"{label}: loose ref entry is not a regular file")
    finally:
        for fd in reversed(opened_fds):
            try:
                os.close(fd)
            except OSError:
                pass


def _check_pack_dir_for_promisor(pack_fd: int) -> None:
    """Check direct entries of .git/objects/pack for any *.promisor entry (DECISIONS-17 B).

    Rejects any direct entry ending with '.promisor' regardless of file type, and fails on
    any directory read error. This checks the exact location specified by DECISIONS-17 B
    and does not claim to find promisor files elsewhere in the object store.
    """
    try:
        names = os.listdir(pack_fd)
    except OSError as exc:
        raise CheckError("repo_admission: cannot list .git/objects/pack directory") from exc
    for name in names:
        if name.endswith(".promisor"):
            raise CheckError("repo_admission: promisor file rejected")


def _admit_repository_open(
    checkout: str,
) -> tuple[int, tuple[int, int], int, tuple[int, int]]:
    """Open and admit checkout/.git fds, exact .git/config bytes, and A1/17B checks.

    On success returns ``(checkout_fd, checkout_id, git_fd, git_id)`` with both directory
    descriptors open (caller owns closing each exactly once). On any error, closes both
    descriptors before raising.
    """
    parts = validate_private_abs_path(checkout, label="checkout")
    checkout_fd, checkout_id = _open_dir_nofollow_parts(parts)
    git_fd: int | None = None
    succeeded = False
    try:
        try:
            git_fd = os.open(".git", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=checkout_fd)
        except OSError as exc:
            raise CheckError("repo_admission: .git must be a real non-symlink directory") from exc
        try:
            git_st = os.fstat(git_fd)
        except OSError as exc:
            raise CheckError("repo_admission: cannot inspect .git directory") from exc
        git_id = (git_st.st_dev, git_st.st_ino)

        # Required regular files: HEAD and exact .git/config
        _read_regular_at(git_fd, "HEAD", role="repo_admission.HEAD")
        cfg_bytes, _ = _read_regular_at(git_fd, "config", role="repo_admission.config")
        if cfg_bytes != FORMAL_GIT_CONFIG_BYTES:
            raise CheckError("repo_admission: .git/config does not match exact required bytes")

        # Forbidden control files (including DECISIONS-16 A1 commondir & gitdir)
        _check_no_entry(git_fd, "commondir", label="repo_admission.commondir")
        _check_no_entry(git_fd, "gitdir", label="repo_admission.gitdir")
        _check_no_entry(git_fd, "config.worktree", label="repo_admission.config.worktree")
        _check_no_entry(git_fd, "shallow", label="repo_admission.shallow")

        # Optional .git/info and forbidden info/grafts
        info_fd = _check_optional_real_dir(git_fd, "info", label="repo_admission.info")
        if info_fd is not None:
            try:
                _check_no_entry(info_fd, "grafts", label="repo_admission.grafts")
            finally:
                try:
                    os.close(info_fd)
                except OSError:
                    pass

        # Required .git/objects, optional objects/info & objects/pack, alternates & *.promisor
        try:
            obj_fd = os.open("objects", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=git_fd)
        except OSError as exc:
            raise CheckError("repo_admission: .git/objects must be a real non-symlink directory") from exc
        try:
            obj_info_fd = _check_optional_real_dir(obj_fd, "info", label="repo_admission.objects.info")
            if obj_info_fd is not None:
                try:
                    _check_no_entry(obj_info_fd, "alternates", label="repo_admission.alternates")
                    _check_no_entry(obj_info_fd, "http-alternates", label="repo_admission.http-alternates")
                finally:
                    try:
                        os.close(obj_info_fd)
                    except OSError:
                        pass
            obj_pack_fd = _check_optional_real_dir(obj_fd, "pack", label="repo_admission.objects.pack")
            if obj_pack_fd is not None:
                try:
                    _check_pack_dir_for_promisor(obj_pack_fd)
                finally:
                    try:
                        os.close(obj_pack_fd)
                    except OSError:
                        pass
        finally:
            try:
                os.close(obj_fd)
            except OSError:
                pass

        # Required .git/refs, optional heads/remotes/tags, fixed ref chains, forbidden refs/replace
        try:
            refs_fd = os.open("refs", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=git_fd)
        except OSError as exc:
            raise CheckError("repo_admission: .git/refs must be a real non-symlink directory") from exc
        try:
            _check_no_entry(refs_fd, "replace", label="repo_admission.refs.replace")
            for sub in ("heads", "remotes", "tags"):
                sub_fd = _check_optional_real_dir(refs_fd, sub, label=f"repo_admission.refs.{sub}")
                if sub_fd is not None:
                    try:
                        os.close(sub_fd)
                    except OSError:
                        pass
            _check_optional_real_ref_chain(
                refs_fd, ("remotes", "origin", "main"), label="repo_admission.refs.origin.main"
            )
            _check_optional_real_ref_chain(
                refs_fd, ("tags", "v0.3-final"), label="repo_admission.refs.tags.v03"
            )
            _check_optional_real_ref_chain(
                refs_fd, ("tags", "v0.2-final"), label="repo_admission.refs.tags.v02"
            )
        finally:
            try:
                os.close(refs_fd)
            except OSError:
                pass

        # Optional .git/packed-refs (real non-symlink file, no refs/replace/)
        try:
            st_packed = os.lstat("packed-refs", dir_fd=git_fd)
        except FileNotFoundError:
            st_packed = None
        except OSError as exc:
            raise CheckError("repo_admission: cannot inspect packed-refs") from exc
        if st_packed is not None:
            if stat.S_ISLNK(st_packed.st_mode) or not stat.S_ISREG(st_packed.st_mode):
                raise CheckError("repo_admission: packed-refs must be a real non-symlink regular file")
            packed_bytes, _ = _read_regular_at(git_fd, "packed-refs", role="repo_admission.packed-refs")
            for line in packed_bytes.splitlines():
                if line.startswith(b"#") or line.startswith(b"^") or not line:
                    continue
                parts_line = line.split(b" ", 1)
                if len(parts_line) == 2 and parts_line[1].startswith(b"refs/replace/"):
                    raise CheckError("repo_admission: refs/replace found in packed-refs")
        succeeded = True
        return checkout_fd, checkout_id, git_fd, git_id
    finally:
        if not succeeded:
            if git_fd is not None:
                try:
                    os.close(git_fd)
                except OSError:
                    pass
            try:
                os.close(checkout_fd)
            except OSError:
                pass


def admit_repository(checkout: str) -> tuple[tuple[int, int], tuple[int, int]]:
    """Admit .git directory, exact .git/config bytes, and DECISIONS-16 A1 / 17B checks before Git.

    Returns ``((checkout_dev, checkout_ino), (git_dev, git_ino))``.
    Note (N-3 / DECISIONS-20 §5): holding directory FDs prevents inode reuse while open,
    but Python still cannot eliminate kernel TOCTOU during subprocess execve or bind mounts
    on a compromised host.
    """
    checkout_fd, checkout_id, git_fd, git_id = _admit_repository_open(checkout)
    try:
        return checkout_id, git_id
    finally:
        try:
            os.close(git_fd)
        except OSError:
            pass
        try:
            os.close(checkout_fd)
        except OSError:
            pass


def _strict_git_env() -> dict[str, str]:
    return {
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_SYSTEM": "/dev/null",
        "GIT_NO_LAZY_FETCH": "1",
        "GIT_NO_REPLACE_OBJECTS": "1",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_OPTIONAL_LOCKS": "0",
        "LC_ALL": "C",
        "PATH": FORMAL_GIT_PATH,
    }


def _safe_close_pipe(pipe: Any, notes: list[str] | None = None) -> None:
    if pipe is not None:
        try:
            pipe.close()
        except OSError as exc:
            if notes is not None:
                notes.append(f"pipe_close_error:{type(exc).__name__}")


def _require_default_sigchld() -> None:
    """Require SIGCHLD == SIG_DFL before spawning Git (DECISIONS-20 §2); never mutate it."""
    if signal.getsignal(signal.SIGCHLD) != signal.SIG_DFL:
        raise CheckError("Git subprocess launch requires SIGCHLD to be SIG_DFL")


def _terminate_and_reap_process_group(
    proc: subprocess.Popen[bytes],
    notes: list[str],
) -> bool:
    """Verify child ownership via waitid(WNOWAIT|WNOHANG) before signaling process group.

    Implements DECISIONS-20 §2:
      - Never relies on ``Popen.returncode is None`` alone before signaling.
      - Calls ``os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT | os.WNOHANG)`` immediately
        before sending any signal:
        * None -> child is alive and managed by this object; send SIGKILL to process group
          (falling back to direct PID), then reap only if SIGKILL was confirmed sent.
        * si_pid == pid -> child exited but unreaped; send SIGKILL to process group for
          remaining descendants, then reap the exited child.
        * ECHILD / OSError / unrecognized result -> do NOT send any signal; record
          unconfirmed cleanup and do not block.
    Limitations:
      - Uninterruptible kernel waits have no wall-clock bound.
      - Descendants that left the process group cannot be guaranteed terminated.
      - An interrupt arriving before Popen returns cannot claim child termination.
    """
    pid = getattr(proc, "pid", None)
    if type(pid) is not int or pid <= 0:
        notes.append("cleanup_unconfirmed:invalid_pid")
        return False

    try:
        wid = os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT | os.WNOHANG)
    except OSError as exc:
        notes.append(f"cleanup_unconfirmed:waitid_{type(exc).__name__}")
        return False

    if wid is None:
        sigkill_sent = False
        try:
            os.killpg(pid, signal.SIGKILL)
            sigkill_sent = True
        except OSError as exc:
            notes.append(f"killpg_error:{type(exc).__name__}")
            try:
                os.kill(pid, signal.SIGKILL)
                sigkill_sent = True
            except OSError as exc2:
                notes.append(f"kill_error:{type(exc2).__name__}")
        if sigkill_sent:
            try:
                proc.wait()
                return True
            except OSError as exc:
                notes.append(f"wait_after_kill_error:{type(exc).__name__}")
                return False
        # SIGKILL was not confirmed sent: only attempt non-blocking poll, never block
        try:
            return proc.poll() is not None
        except OSError as exc:
            notes.append(f"poll_error:{type(exc).__name__}")
            return False

    si_pid = getattr(wid, "si_pid", None)
    if si_pid == pid:
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except OSError as exc:
            notes.append(f"killpg_exited_error:{type(exc).__name__}")
        try:
            proc.wait()
            return True
        except OSError as exc:
            notes.append(f"wait_exited_error:{type(exc).__name__}")
            return False

    notes.append("cleanup_unconfirmed:unrecognized_waitid_result")
    return False


_NON_EXCEPTION_INTERRUPTS = (KeyboardInterrupt, SystemExit, GeneratorExit)


def _run_cleanup_steps_preserving_interrupts(
    first_err: BaseException | None,
    steps: list[Callable[[], None]],
    notes: list[str] | None = None,
) -> None:
    """Run independent cleanup steps; never mask first_err with ordinary cleanup errors.

    Per DECISIONS-20 §2 & DECISIONS-23 A4:
      - Any ordinary Exception raised by a cleanup step is intercepted here, recorded
        into private ``notes``, and remaining steps continue executing without masking
        ``first_err``.
      - If first_err is already a non-Exception interrupt (KeyboardInterrupt/SystemExit),
        finish remaining cleanup steps and let caller re-raise first_err unchanged.
      - If first_err is an ordinary Exception and a non-Exception interrupt arrives
        during cleanup, finish remaining cleanup steps and raise the interrupt with
        ``__cause__ = first_err``.
    """
    interrupt: BaseException | None = None
    for step in steps:
        try:
            step()
        except _NON_EXCEPTION_INTERRUPTS as exc:
            if interrupt is None:
                interrupt = exc
        except Exception as exc:
            if notes is not None:
                notes.append(f"cleanup_error:{type(exc).__name__}")
    if interrupt is not None:
        if first_err is not None and isinstance(first_err, Exception):
            raise interrupt from first_err
        if first_err is None:
            raise interrupt


def _run_capped_git(checkout: str, git_args: list[str]) -> bytes:
    """Run one allowed offline Git command with strict env and 64 MiB / 64 KiB I/O caps.

    Single-threaded non-blocking selector loop (DECISIONS-20 §2):
      - When no error occurs, drains stdout and stderr to both EOFs before ``proc.wait()``
        (descendants keeping pipes open without error or Git hanging after closing pipes
        belong to the documented no-timeout limitation).
      - On any error (cap exceeded, I/O/selector error, interrupt), stops waiting for EOF
        immediately, verifies ownership via ``waitid(WNOWAIT|WNOHANG)``, terminates the
        process group, closes all pipes, and preserves the first error.
    """
    _require_default_sigchld()
    try:
        proc = subprocess.Popen(
            [
                FORMAL_GIT_EXECUTABLE,
                "--no-pager",
                "-C",
                checkout,
                "-c",
                "core.commitGraph=false",
                *git_args,
            ],
            bufsize=0,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=_strict_git_env(),
            close_fds=True,
            start_new_session=True,
        )
    except OSError as exc:
        raise CheckError("Failed to launch offline Git subprocess") from exc

    assert proc.stdout is not None and proc.stderr is not None
    notes: list[str] = []
    sel: selectors.BaseSelector | None = None
    out_chunks: list[bytes] = []
    out_total = 0
    err_total = 0
    rc: int | None = None
    first_err: BaseException | None = None
    reaped = False

    try:
        try:
            os.set_blocking(proc.stdout.fileno(), False)
            os.set_blocking(proc.stderr.fileno(), False)
            sel = selectors.DefaultSelector()
            sel.register(proc.stdout, selectors.EVENT_READ, data="stdout")
            sel.register(proc.stderr, selectors.EVENT_READ, data="stderr")
        except (OSError, ValueError) as exc:
            first_err = CheckError("I/O error initializing Git pipes/selector")
            raise first_err from exc

        while sel.get_map():
            try:
                events = sel.select()
            except (OSError, ValueError) as exc:
                first_err = CheckError("Selector error reading from Git subprocess")
                raise first_err from exc
            for key, _ in events:
                try:
                    chunk = os.read(key.fd, 65536)
                except BlockingIOError:
                    continue
                except OSError as exc:
                    first_err = CheckError("I/O error reading from Git subprocess")
                    raise first_err from exc
                if not chunk:
                    try:
                        sel.unregister(key.fileobj)
                    except (OSError, ValueError, KeyError) as exc:
                        first_err = CheckError("Selector error unregistering Git pipe")
                        raise first_err from exc
                    continue
                if key.data == "stdout":
                    out_total += len(chunk)
                    if out_total > GIT_STDOUT_LIMIT:
                        first_err = CheckError("Git stdout exceeded 64 MiB limit")
                        raise first_err
                    out_chunks.append(chunk)
                else:
                    err_total += len(chunk)
                    if err_total > GIT_STDERR_LIMIT:
                        first_err = CheckError("Git stderr exceeded 64 KiB limit")
                        raise first_err

        try:
            rc = proc.wait()
            reaped = True
        except OSError as exc:
            first_err = CheckError("Failed waiting for Git subprocess exit")
            raise first_err from exc
    except _NON_EXCEPTION_INTERRUPTS as exc:
        if first_err is None:
            first_err = exc
        raise
    finally:
        def _close_sel() -> None:
            if sel is not None:
                try:
                    sel.close()
                except OSError as exc:
                    notes.append(f"sel_close:{type(exc).__name__}")

        def _term_reap() -> None:
            nonlocal reaped
            if not reaped:
                reaped = _terminate_and_reap_process_group(proc, notes)

        _run_cleanup_steps_preserving_interrupts(
            first_err,
            [
                _close_sel,
                _term_reap,
                lambda: _safe_close_pipe(proc.stdout, notes),
                lambda: _safe_close_pipe(proc.stderr, notes),
            ],
            notes=notes,
        )

    if rc != 0:
        raise CheckError(f"Git command failed with exit status {rc}")
    return b"".join(out_chunks)


class _CatFileBatch:
    """Single persistent ``git cat-file --batch`` process with non-blocking multiplexed I/O.

    Follows DECISIONS-20 §2:
      - Single-threaded non-blocking selector loop handling stdin writes (with partial
        write handling) simultaneously with stdout and stderr reads.
      - No pidfd, SIGCHLD wakeup, waitid polling, timeout, or sleep for normal exit.
      - On any error, stops waiting for EOF immediately, permanently marks failed,
        verifies child ownership via ``waitid(WNOWAIT|WNOHANG)``, terminates the process
        group, closes all pipes independently, and preserves the first error.
    """

    def __init__(self, checkout: str) -> None:
        _require_default_sigchld()
        try:
            self._proc = subprocess.Popen(
                [
                    FORMAL_GIT_EXECUTABLE,
                    "--no-pager",
                    "-C",
                    checkout,
                    "-c",
                    "core.commitGraph=false",
                    "cat-file",
                    "--batch",
                ],
                bufsize=0,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=_strict_git_env(),
                close_fds=True,
                start_new_session=True,
            )
        except OSError as exc:
            raise CheckError("Failed to launch git cat-file --batch subprocess") from exc

        self._stdout_total = 0
        self._stderr_total = 0
        self._stdout_eof = False
        self._stderr_eof = False
        self._buf = bytearray()
        self._cache: dict[str, tuple[str, bytes]] = {}
        self._closed = False
        self._failed = False
        self._reaped = False
        self._cleanup_notes: list[str] = []

        assert (
            self._proc.stdin is not None
            and self._proc.stdout is not None
            and self._proc.stderr is not None
        )
        try:
            os.set_blocking(self._proc.stdin.fileno(), False)
            os.set_blocking(self._proc.stdout.fileno(), False)
            os.set_blocking(self._proc.stderr.fileno(), False)
        except OSError as exc:
            err = CheckError("Failed configuring non-blocking pipes for git cat-file --batch")
            self._abort(first_err=err)
            raise err from exc

    def _fail(self, message: str, *, cause: BaseException | None = None) -> None:
        err = CheckError(message)
        self._abort(first_err=err)
        if cause is not None:
            raise err from cause
        raise err

    def _pump_io(
        self,
        predicate: Callable[[], bool],
        *,
        eof_error: str,
        pending_write: bytes = b"",
    ) -> None:
        """Multiplex optional stdin write with stdout/stderr reads until write done and predicate() True."""
        assert self._proc.stdout is not None and self._proc.stderr is not None
        sel: selectors.BaseSelector | None = None
        write_view = memoryview(pending_write)
        write_pos = 0
        write_len = len(pending_write)
        first_err: BaseException | None = None
        try:
            try:
                sel = selectors.DefaultSelector()
                if not self._stdout_eof:
                    sel.register(self._proc.stdout, selectors.EVENT_READ, data="stdout")
                if not self._stderr_eof:
                    sel.register(self._proc.stderr, selectors.EVENT_READ, data="stderr")
                if write_pos < write_len:
                    if self._proc.stdin is None or self._proc.stdin.closed:
                        self._fail("cat-file --batch stdin unavailable")
                    sel.register(self._proc.stdin, selectors.EVENT_WRITE, data="stdin")
            except (OSError, ValueError) as exc:
                self._fail("Selector setup error for git cat-file --batch", cause=exc)

            while write_pos < write_len or not predicate():
                if write_pos >= write_len and self._stdout_eof:
                    self._fail(eof_error)
                if not sel.get_map():
                    self._fail(eof_error)
                try:
                    events = sel.select()
                except (OSError, ValueError) as exc:
                    self._fail("Selector error communicating with git cat-file --batch", cause=exc)
                for key, _ in events:
                    if key.data == "stdin":
                        try:
                            written = os.write(key.fd, write_view[write_pos:])
                        except BlockingIOError:
                            continue
                        except OSError as exc:
                            self._fail("Failed writing request to git cat-file --batch", cause=exc)
                        if written <= 0:
                            self._fail("Short zero write to git cat-file --batch stdin")
                        write_pos += written
                        if write_pos >= write_len:
                            try:
                                sel.unregister(key.fileobj)
                            except (OSError, ValueError, KeyError) as exc:
                                self._fail("Selector error unregistering stdin", cause=exc)
                        continue

                    try:
                        chunk = os.read(key.fd, 65536)
                    except BlockingIOError:
                        continue
                    except OSError as exc:
                        self._fail("I/O error reading from git cat-file --batch", cause=exc)
                    if not chunk:
                        try:
                            sel.unregister(key.fileobj)
                        except (OSError, ValueError, KeyError) as exc:
                            self._fail("Selector error unregistering pipe", cause=exc)
                        if key.data == "stdout":
                            self._stdout_eof = True
                        else:
                            self._stderr_eof = True
                        continue
                    if key.data == "stdout":
                        self._stdout_total += len(chunk)
                        if self._stdout_total > GIT_STDOUT_LIMIT:
                            self._fail("Git cat-file cumulative stdout exceeded 64 MiB limit")
                        self._buf.extend(chunk)
                    else:
                        self._stderr_total += len(chunk)
                        if self._stderr_total > GIT_STDERR_LIMIT:
                            self._fail("Git cat-file stderr exceeded 64 KiB limit")
        except (CheckError, KeyboardInterrupt, SystemExit, GeneratorExit) as exc:
            first_err = exc
            if not self._failed:
                self._abort(first_err=exc)
            raise
        finally:
            if sel is not None:
                def _close_sel() -> None:
                    try:
                        sel.close()
                    except OSError as exc:
                        self._cleanup_notes.append(f"sel_close:{type(exc).__name__}")
                _run_cleanup_steps_preserving_interrupts(first_err, [_close_sel], notes=self._cleanup_notes)

    def _read_header_line(self, *, pending_write: bytes = b"") -> bytes:
        def _has_nl() -> bool:
            idx = self._buf.find(b"\n")
            if idx >= 0:
                if idx > 4096:
                    self._fail("Malformed oversized header from git cat-file --batch")
                return True
            if len(self._buf) > 4096:
                self._fail("Malformed oversized header from git cat-file --batch")
            return False

        self._pump_io(
            _has_nl,
            eof_error="Invalid or truncated header from git cat-file --batch",
            pending_write=pending_write,
        )
        nl = self._buf.find(b"\n")
        line = bytes(self._buf[:nl + 1])
        del self._buf[:nl + 1]
        return line

    def _read_exact(self, n: int) -> bytes:
        if self._stdout_total - len(self._buf) + n > GIT_STDOUT_LIMIT:
            self._fail("Git cat-file cumulative stdout exceeded 64 MiB limit")
        self._pump_io(
            lambda: len(self._buf) >= n,
            eof_error="Truncated output from git cat-file --batch",
        )
        data = bytes(self._buf[:n])
        del self._buf[:n]
        return data

    def read_object(self, oid: str, *, expected_type: str | None = None) -> tuple[str, bytes]:
        if self._closed or self._failed:
            raise CheckError("cat-file --batch process is closed or failed")
        if not is_commit_hex(oid):
            self._fail("cat-file request requires validated 40 lowercase hex OID")
        if oid in self._cache:
            obj_type, payload = self._cache[oid]
            if expected_type is not None and obj_type != expected_type:
                self._fail(f"Unexpected Git object type (expected {expected_type})")
            return obj_type, payload

        if self._proc.stdin is None or self._proc.stdout is None:
            self._fail("cat-file --batch pipes unavailable")

        header = self._read_header_line(pending_write=oid.encode("ascii") + b"\n")
        parts = header[:-1].split(b" ")
        if len(parts) != 3:
            self._fail("Missing or malformed Git object in cat-file --batch")

        try:
            resp_oid = parts[0].decode("ascii", errors="strict")
            obj_type = parts[1].decode("ascii", errors="strict")
            size_str = parts[2].decode("ascii", errors="strict")
        except UnicodeDecodeError as exc:
            self._fail("Non-ASCII header from git cat-file --batch", cause=exc)

        if resp_oid != oid or obj_type not in ("blob", "tree", "commit", "tag"):
            self._fail("Mismatched OID or unknown object type from cat-file --batch")
        if INDEX_TOKEN_RE.fullmatch(size_str) is None:
            self._fail("Invalid object size token from cat-file --batch")
        size = int(size_str)

        payload = self._read_exact(size)
        trailer = self._read_exact(1)
        if trailer != b"\n":
            self._fail("Missing trailing LF after Git object payload")

        git_header = f"{obj_type} {size}\0".encode("ascii")
        actual_oid = hashlib.sha1(git_header + payload).hexdigest()
        if actual_oid != oid:
            self._fail("Git object SHA-1 verification failed")

        self._cache[oid] = (obj_type, payload)
        if expected_type is not None and obj_type != expected_type:
            self._fail(f"Unexpected Git object type (expected {expected_type})")
        return obj_type, payload

    def _abort(self, *, first_err: BaseException | None = None) -> None:
        self._closed = True
        self._failed = True
        self._cache.clear()
        self._buf.clear()

        def _term_reap() -> None:
            if not self._reaped:
                self._reaped = _terminate_and_reap_process_group(self._proc, self._cleanup_notes)

        _run_cleanup_steps_preserving_interrupts(
            first_err,
            [
                _term_reap,
                lambda: _safe_close_pipe(self._proc.stdin, self._cleanup_notes),
                lambda: _safe_close_pipe(self._proc.stdout, self._cleanup_notes),
                lambda: _safe_close_pipe(self._proc.stderr, self._cleanup_notes),
            ],
            notes=self._cleanup_notes,
        )

    def close(self) -> None:
        if self._failed:
            raise CheckError("cat-file --batch previously failed")
        if self._closed:
            return
        self._closed = True
        self._cache.clear()
        extra_buf = bytes(self._buf)
        self._buf.clear()

        sel: selectors.BaseSelector | None = None
        first_err: BaseException | None = None
        try:
            _safe_close_pipe(self._proc.stdin, self._cleanup_notes)
            if extra_buf:
                self._fail("Unexpected trailing stdout from git cat-file --batch")

            assert self._proc.stdout is not None and self._proc.stderr is not None
            try:
                sel = selectors.DefaultSelector()
                if not self._stdout_eof:
                    sel.register(self._proc.stdout, selectors.EVENT_READ, data="stdout")
                if not self._stderr_eof:
                    sel.register(self._proc.stderr, selectors.EVENT_READ, data="stderr")
            except (OSError, ValueError) as exc:
                self._fail("Selector setup error draining git cat-file --batch", cause=exc)

            while sel.get_map():
                try:
                    events = sel.select()
                except (OSError, ValueError) as exc:
                    self._fail("Selector error draining git cat-file --batch", cause=exc)
                for key, _ in events:
                    try:
                        chunk = os.read(key.fd, 65536)
                    except BlockingIOError:
                        continue
                    except OSError as exc:
                        self._fail("I/O error draining git cat-file --batch", cause=exc)
                    if not chunk:
                        try:
                            sel.unregister(key.fileobj)
                        except (OSError, ValueError, KeyError) as exc:
                            self._fail("Selector error unregistering pipe on close", cause=exc)
                        if key.data == "stdout":
                            self._stdout_eof = True
                        else:
                            self._stderr_eof = True
                        continue
                    if key.data == "stdout":
                        self._stdout_total += len(chunk)
                        self._fail("Unexpected trailing stdout from git cat-file --batch")
                    else:
                        self._stderr_total += len(chunk)
                        if self._stderr_total > GIT_STDERR_LIMIT:
                            self._fail("Git cat-file stderr exceeded 64 KiB limit")

            try:
                rc = self._proc.wait()
                self._reaped = True
            except OSError as exc:
                self._fail("Failed waiting for git cat-file --batch exit", cause=exc)
            if rc != 0:
                self._failed = True
                raise CheckError(f"git cat-file --batch exited with status {rc}")
        except (CheckError, KeyboardInterrupt, SystemExit, GeneratorExit) as exc:
            first_err = exc
            if not self._failed:
                self._abort(first_err=exc)
            raise
        finally:
            def _close_sel() -> None:
                if sel is not None:
                    try:
                        sel.close()
                    except OSError as exc:
                        self._cleanup_notes.append(f"sel_close:{type(exc).__name__}")

            def _ensure_reaped() -> None:
                if not self._reaped:
                    self._reaped = _terminate_and_reap_process_group(self._proc, self._cleanup_notes)

            _run_cleanup_steps_preserving_interrupts(
                first_err,
                [
                    _close_sel,
                    _ensure_reaped,
                    lambda: _safe_close_pipe(self._proc.stdin, self._cleanup_notes),
                    lambda: _safe_close_pipe(self._proc.stdout, self._cleanup_notes),
                    lambda: _safe_close_pipe(self._proc.stderr, self._cleanup_notes),
                ],
                notes=self._cleanup_notes,
            )

    def __enter__(self) -> _CatFileBatch:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, _exc_tb: Any) -> None:
        if exc_type is not None:
            self._abort(first_err=exc_val)
        else:
            self.close()


def _parse_commit_object(payload: bytes) -> tuple[str, tuple[str, ...]]:
    """Parse raw Git commit object into (tree_oid, parent_oids)."""
    sep = payload.find(b"\n\n")
    header_bytes = payload if sep < 0 else payload[:sep]
    tree_oid: str | None = None
    parents: list[str] = []
    for line in header_bytes.split(b"\n"):
        if line.startswith(b"tree "):
            if tree_oid is not None:
                raise CheckError("Commit object has duplicate tree header")
            try:
                cand = line[5:].decode("ascii", errors="strict")
            except UnicodeDecodeError as exc:
                raise CheckError("Non-ASCII tree OID in commit object") from exc
            if not is_commit_hex(cand):
                raise CheckError("Invalid tree OID in commit object")
            tree_oid = cand
        elif line.startswith(b"parent "):
            try:
                cand = line[7:].decode("ascii", errors="strict")
            except UnicodeDecodeError as exc:
                raise CheckError("Non-ASCII parent OID in commit object") from exc
            if not is_commit_hex(cand):
                raise CheckError("Invalid parent OID in commit object")
            parents.append(cand)
    if tree_oid is None:
        raise CheckError("Commit object missing tree header")
    return tree_oid, tuple(parents)


def _parse_tag_object(payload: bytes) -> tuple[str, str, str]:
    """Parse raw Git annotated tag object into (target_oid, target_type, tag_name)."""
    sep = payload.find(b"\n\n")
    header_bytes = payload if sep < 0 else payload[:sep]
    target_oid: str | None = None
    target_type: str | None = None
    tag_name: str | None = None
    for line in header_bytes.split(b"\n"):
        if line.startswith(b"object "):
            if target_oid is not None:
                raise CheckError("Duplicate object header in annotated tag object")
            try:
                target_oid = line[7:].decode("ascii", errors="strict")
            except UnicodeDecodeError as exc:
                raise CheckError("Non-ASCII object header in annotated tag object") from exc
        elif line.startswith(b"type "):
            if target_type is not None:
                raise CheckError("Duplicate type header in annotated tag object")
            try:
                target_type = line[5:].decode("ascii", errors="strict")
            except UnicodeDecodeError as exc:
                raise CheckError("Non-ASCII type header in annotated tag object") from exc
        elif line.startswith(b"tag "):
            if tag_name is not None:
                raise CheckError("Duplicate tag header in annotated tag object")
            try:
                tag_name = line[4:].decode("utf-8", errors="strict")
            except UnicodeDecodeError as exc:
                raise CheckError("Invalid UTF-8 tag header in annotated tag object") from exc
    if target_oid is None or not is_commit_hex(target_oid) or not target_type or not tag_name:
        raise CheckError("Malformed annotated tag object")
    return target_oid, target_type, tag_name


ALLOWED_GIT_TREE_MODES = frozenset({"100644", "100755", "120000", "40000", "160000"})


def _parse_tree_entries(payload: bytes) -> dict[bytes, tuple[str, str]]:
    """Parse raw Git tree payload into {name_bytes: (mode_str, oid_hex)} per DECISIONS-20 §3 & 23 A3.

    Tree entry names are kept as raw bytes (non-UTF-8 names are not rejected); exact byte
    comparison is used when looking up fixed repo-relative paths.
    """
    entries: dict[bytes, tuple[str, str]] = {}
    i = 0
    n = len(payload)
    while i < n:
        sp = payload.find(b" ", i)
        if sp < 0:
            raise CheckError("Malformed Git tree entry (missing space)")
        try:
            mode = payload[i:sp].decode("ascii", errors="strict")
        except UnicodeDecodeError as exc:
            raise CheckError("Non-ASCII mode in Git tree entry") from exc
        if mode not in ALLOWED_GIT_TREE_MODES:
            raise CheckError("Invalid Git tree entry mode")
        nul = payload.find(b"\0", sp + 1)
        if nul < 0 or nul + 21 > n:
            raise CheckError("Malformed Git tree entry (truncated)")
        name = payload[sp + 1:nul]
        if not name or b"/" in name or b"\x00" in name or name in (b".", b"..", b".git"):
            raise CheckError("Invalid Git tree entry name")
        oid = payload[nul + 1:nul + 21].hex()
        if name in entries:
            raise CheckError("Duplicate entry name in Git tree")
        entries[name] = (mode, oid)
        i = nul + 21
    return entries


class StrictOfflineGitReader:
    """Offline 6-command strict Git reader per SCHEMAS-v10 §10, DECISIONS-16 & DECISIONS-20.

    Holds open directory descriptors for ``checkout`` and ``.git`` throughout its lifetime
    (preventing inode reuse while open), re-checks repository admission and ``/usr/bin/git``
    SHA-256 before subprocess launches and on clean close, permanently invalidates all
    state/caches on any failure or close, and never invokes ``ls-remote``.
    """

    def __init__(self, checkout: str, *, git_pin: dict[str, str]) -> None:
        validate_private_abs_path(checkout, label="checkout")
        verify_git_pin(git_pin)
        checkout_fd, checkout_id, git_fd, git_id = _admit_repository_open(checkout)

        self._checkout = checkout
        self._git_pin = dict(git_pin)
        self._checkout_fd: int | None = checkout_fd
        self._git_fd: int | None = git_fd
        self._checkout_id = checkout_id
        self._git_id = git_id
        self._closed = False
        self._failed = False
        self._cleanup_notes: list[str] = []
        self._tree_cache: dict[str, dict[bytes, tuple[str, str]]] = {}
        self._commits: dict[str, tuple[str, tuple[str, ...]]] = {}
        self._first_parent_chain: tuple[str, ...] = ()
        self._first_parent_index: dict[str, int] = {}
        self._v03_tag_cache: tuple[str, str] | None = None
        self._batch: _CatFileBatch | None = None

        initialized = False
        first_err: BaseException | None = None
        try:
            self._batch = _CatFileBatch(checkout)
            # Command 1: rev-parse --is-shallow-repository
            shallow = self._run_git(["rev-parse", "--is-shallow-repository"])
            if shallow != b"false\n":
                raise CheckError("Shallow repository rejected")

            # Command 2: rev-parse --verify refs/remotes/origin/main (offline local pin)
            self._main_pin = self._rev_parse_ref(LOCAL_MAIN_PIN_REF)

            # Command 3: rev-parse HEAD
            head_out = self._run_git(["rev-parse", "HEAD"])
            try:
                head_hex = head_out.decode("ascii", errors="strict").rstrip("\n")
            except UnicodeDecodeError as exc:
                raise CheckError("Non-ASCII HEAD revision") from exc
            if head_out != head_hex.encode("ascii") + b"\n" or not is_commit_hex(head_hex):
                raise CheckError("Invalid HEAD revision")
            self._head_commit = head_hex

            # Command 4: status --porcelain=v1 -z --untracked-files=all --ignored=matching
            status_out = self._run_git(
                ["status", "--porcelain=v1", "-z", "--untracked-files=all", "--ignored=matching"]
            )
            if status_out != b"":
                raise CheckError("Working tree is not clean (modified, untracked, or ignored files present)")

            # Command 5: rev-list --first-parent <pinned_main>
            rev_out = self._run_git(["rev-list", "--first-parent", self._main_pin])
            try:
                chain = [line.decode("ascii", errors="strict") for line in rev_out.splitlines()]
            except UnicodeDecodeError as exc:
                raise CheckError("Non-ASCII commit ID in first-parent history") from exc
            if not chain or chain[0] != self._main_pin:
                raise CheckError("First-parent history does not start at pinned main")
            for cid in chain:
                if not is_commit_hex(cid):
                    raise CheckError("Invalid commit ID in first-parent history")
            self._first_parent_chain = tuple(chain)
            self._first_parent_index = {cid: idx for idx, cid in enumerate(chain)}

            # Command 6 (cat-file --batch): build full reachable parent graph & verify first-parent chain
            self._load_full_reachable_graph(self._main_pin)
            self._verify_first_parent_chain()
            initialized = True
        except (CheckError, KeyboardInterrupt, SystemExit, GeneratorExit) as exc:
            first_err = exc
            raise
        finally:
            if not initialized:
                self._abort(first_err=first_err)

    def _ensure_usable(self) -> None:
        if (
            self._closed
            or self._failed
            or self._batch is None
            or self._batch._closed
            or self._batch._failed
            or self._checkout_fd is None
            or self._git_fd is None
        ):
            self._abort()
            raise CheckError("StrictOfflineGitReader is closed or failed")

    def _recheck_repo_and_git(self) -> None:
        if self._checkout_fd is None or self._git_fd is None:
            raise CheckError("Repository directory descriptors are closed")
        verify_git_pin(self._git_pin)
        try:
            held_co_st = os.fstat(self._checkout_fd)
            held_git_st = os.fstat(self._git_fd)
        except OSError as exc:
            raise CheckError("Failed inspecting held repository directory descriptors") from exc
        held_co_id = (held_co_st.st_dev, held_co_st.st_ino)
        held_git_id = (held_git_st.st_dev, held_git_st.st_ino)
        cur_checkout_id, cur_git_id = admit_repository(self._checkout)
        if (
            cur_checkout_id != held_co_id
            or cur_git_id != held_git_id
            or cur_checkout_id != self._checkout_id
            or cur_git_id != self._git_id
        ):
            raise CheckError("Repository checkout or .git directory was replaced during operation")

    def _run_git(self, git_args: list[str]) -> bytes:
        ok = False
        first_err: BaseException | None = None
        try:
            self._recheck_repo_and_git()
            out = _run_capped_git(self._checkout, git_args)
            ok = True
            return out
        except (CheckError, KeyboardInterrupt, SystemExit, GeneratorExit) as exc:
            first_err = exc
            raise
        finally:
            if not ok:
                self._abort(first_err=first_err)

    def _read_batch_object(self, oid: str, *, expected_type: str | None = None) -> tuple[str, bytes]:
        if self._batch is None:
            self._abort()
            raise CheckError("StrictOfflineGitReader is closed or failed")
        ok = False
        first_err: BaseException | None = None
        try:
            res = self._batch.read_object(oid, expected_type=expected_type)
            ok = True
            return res
        except (CheckError, KeyboardInterrupt, SystemExit, GeneratorExit) as exc:
            first_err = exc
            raise
        finally:
            if not ok:
                self._abort(first_err=first_err)

    @property
    def checkout(self) -> str:
        self._ensure_usable()
        return self._checkout

    @property
    def main_pin(self) -> str:
        self._ensure_usable()
        return self._main_pin

    @property
    def head_commit(self) -> str:
        self._ensure_usable()
        return self._head_commit

    @property
    def first_parent_chain(self) -> tuple[str, ...]:
        self._ensure_usable()
        return self._first_parent_chain

    def _rev_parse_ref(self, ref_name: str) -> str:
        if ref_name not in (LOCAL_MAIN_PIN_REF, V03_TAG_REF, K15_V02_TAG_REF):
            raise CheckError("Disallowed ref for rev-parse --verify")
        out = self._run_git(["rev-parse", "--verify", ref_name])
        try:
            hex_id = out.decode("ascii", errors="strict").rstrip("\n")
        except UnicodeDecodeError as exc:
            self._abort()
            raise CheckError("Non-ASCII object ID returned by rev-parse --verify") from exc
        if out != hex_id.encode("ascii") + b"\n" or not is_commit_hex(hex_id):
            self._abort()
            raise CheckError("Invalid object ID returned by rev-parse --verify")
        return hex_id

    def _load_full_reachable_graph(self, start_commit: str) -> None:
        queue: deque[str] = deque([start_commit])
        while queue:
            cid = queue.popleft()
            if cid in self._commits:
                continue
            _, payload = self._read_batch_object(cid, expected_type="commit")
            tree_oid, parents = _parse_commit_object(payload)
            self._commits[cid] = (tree_oid, parents)
            for parent in parents:
                if parent not in self._commits:
                    queue.append(parent)

    def _verify_first_parent_chain(self) -> None:
        chain = self._first_parent_chain
        for idx, cid in enumerate(chain):
            _, parents = self._commits[cid]
            if idx + 1 < len(chain):
                if not parents or parents[0] != chain[idx + 1]:
                    raise CheckError("First-parent chain disagrees with verified commit objects")
            else:
                if parents:
                    raise CheckError("First-parent chain terminated before root commit")

    def resolve_v03_tag(self) -> tuple[str, str]:
        """Resolve refs/tags/v0.3-final into (tag_object_oid, target_commit_oid)."""
        self._ensure_usable()
        if self._v03_tag_cache is not None:
            return self._v03_tag_cache
        ref_oid = self._rev_parse_ref(V03_TAG_REF)
        obj_type, payload = self._read_batch_object(ref_oid)
        if obj_type == "tag":
            target_oid, target_type, tag_name = _parse_tag_object(payload)
            if target_type != "commit" or tag_name != "v0.3-final":
                self._abort()
                raise CheckError("v0.3 tag object does not point to v0.3-final commit")
            commit_oid = target_oid
        elif obj_type == "commit":
            commit_oid = ref_oid
        else:
            self._abort()
            raise CheckError("v0.3 tag ref must resolve to a tag or commit")
        if commit_oid not in self._commits:
            self._abort()
            raise CheckError("v0.3 tag commit is not reachable from pinned main")
        if self._head_commit != commit_oid:
            self._abort()
            raise CheckError("HEAD must equal the v0.3 tag commit")
        self._v03_tag_cache = (ref_oid, commit_oid)
        return self._v03_tag_cache

    def verify_k15_v02_tag_ref(self) -> tuple[str, str]:
        """Verify K15 fixed refs/tags/v0.2-final annotated tag and ancestry in main graph."""
        self._ensure_usable()
        ref_oid = self._rev_parse_ref(K15_V02_TAG_REF)
        if ref_oid != K15_V02_TAG_OBJECT:
            self._abort()
            raise CheckError("K15: refs/tags/v0.2-final does not resolve to pinned annotated tag object")
        _, payload = self._read_batch_object(ref_oid, expected_type="tag")
        target_oid, target_type, tag_name = _parse_tag_object(payload)
        if target_type != "commit" or target_oid != K15_V02_TAG_COMMIT or tag_name != "v0.2-final":
            self._abort()
            raise CheckError("K15: v0.2-final tag object does not point to pinned commit")
        if target_oid not in self._commits:
            self._abort()
            raise CheckError("K15: v0.2-final commit is not reachable from pinned main")
        return ref_oid, target_oid

    def is_ancestor(self, ancestor: str, descendant: str, *, strict: bool = False) -> bool:
        """Check ancestry via reachability on the verified full-parent commit graph."""
        self._ensure_usable()
        if ancestor not in self._commits or descendant not in self._commits:
            return False
        if ancestor == descendant:
            return not strict
        visited: set[str] = {descendant}
        queue: deque[str] = deque([descendant])
        while queue:
            cur = queue.popleft()
            _, parents = self._commits[cur]
            for parent in parents:
                if parent == ancestor:
                    return True
                if parent not in visited:
                    visited.add(parent)
                    queue.append(parent)
        return False

    def first_parent_position(self, commit_oid: str) -> int:
        """Return 0-based index from main_pin (0 = newest) along first-parent chain."""
        self._ensure_usable()
        if commit_oid not in self._first_parent_index:
            raise CheckError("Commit is not on the first-parent main chain")
        return self._first_parent_index[commit_oid]

    def _get_tree(self, tree_oid: str) -> dict[bytes, tuple[str, str]]:
        cached = self._tree_cache.get(tree_oid)
        if cached is not None:
            return cached
        _, payload = self._read_batch_object(tree_oid, expected_type="tree")
        parsed = _parse_tree_entries(payload)
        self._tree_cache[tree_oid] = parsed
        return parsed

    def tree_entry_at_commit(self, commit_oid: str, rel_path: str) -> tuple[str, str] | None:
        """Return (mode, oid) for exact repo-relative path at commit, or None if absent."""
        self._ensure_usable()
        parts = validate_repo_relative_path(rel_path, label="git_path")
        if commit_oid not in self._commits:
            raise CheckError("Commit not present in verified reachable graph")
        tree_oid, _ = self._commits[commit_oid]
        cur_tree = tree_oid
        for idx, comp in enumerate(parts):
            entries = self._get_tree(cur_tree)
            item = entries.get(comp.encode("utf-8"))
            if item is None:
                return None
            mode, oid = item
            if idx + 1 < len(parts):
                if mode != "40000":
                    return None
                cur_tree = oid
            else:
                return mode, oid
        return None

    def read_blob_at_commit(self, commit_oid: str, rel_path: str) -> tuple[bytes, str]:
        """Read regular-file blob bytes and SHA-256 at commit_oid."""
        self._ensure_usable()
        entry = self.tree_entry_at_commit(commit_oid, rel_path)
        if entry is None:
            raise CheckError(f"Path absent at commit: {rel_path}")
        mode, oid = entry
        if mode not in ("100644", "100755"):
            raise CheckError(f"Path is not a regular file at commit: {rel_path}")
        _, payload = self._read_batch_object(oid, expected_type="blob")
        return payload, hashlib.sha256(payload).hexdigest()

    def verify_immutable_first_parent_addition(
        self,
        rel_path: str,
        *,
        allow_root_introduction: bool = False,
    ) -> tuple[str, bytes, str]:
        """Verify exact path was added once as a regular file on first-parent main and never changed.

        Accepts regular file modes 100644 or 100755 (rejects symlinks, gitlinks, directories).
        Rejects any later content change, mode-only change, deletion, move-out, move-back,
        re-addition, or edit-then-revert. Root commit additions are rejected unless
        ``allow_root_introduction=True`` (post-tag authorizations require strict tag ancestry
        and can never be introduced at root).

        Note (DECISIONS-11A N5, PENDING OWNER APPROVAL — new rule, not a v10 confirmation):
        only the fixed path is judged absent->present on first-parent history without
        similarity/rename detection, so renaming another file into the fixed path counts as
        one addition; moving away, moving back, or modifying afterward is rejected.
        """
        self._ensure_usable()
        validate_repo_relative_path(rel_path, label="immutable_path")
        chain_oldest_first = list(reversed(self._first_parent_chain))
        prev_entry: tuple[str, str] | None = None
        intro_commit: str | None = None
        intro_entry: tuple[str, str] | None = None

        for idx, cid in enumerate(chain_oldest_first):
            cur_entry = self.tree_entry_at_commit(cid, rel_path)
            if prev_entry is None and cur_entry is not None:
                if intro_commit is not None:
                    raise CheckError(f"{rel_path}: re-added after removal on first-parent main")
                if idx == 0 and not allow_root_introduction:
                    raise CheckError(f"{rel_path}: cannot be introduced in root commit")
                mode, _ = cur_entry
                if mode not in ("100644", "100755"):
                    raise CheckError(f"{rel_path}: introduced entry is not a regular file")
                intro_commit = cid
                intro_entry = cur_entry
            elif prev_entry is not None:
                if cur_entry != prev_entry:
                    raise CheckError(f"{rel_path}: modified, mode-changed, or deleted after introduction")
            prev_entry = cur_entry

        if intro_commit is None or intro_entry is None:
            raise CheckError(f"{rel_path}: never introduced on first-parent main")

        _, blob_oid = intro_entry
        _, payload = self._read_batch_object(blob_oid, expected_type="blob")
        return intro_commit, payload, hashlib.sha256(payload).hexdigest()

    def _clear_state(self) -> None:
        self._commits.clear()
        self._tree_cache.clear()
        self._first_parent_chain = ()
        self._first_parent_index.clear()
        self._v03_tag_cache = None

    def _release_dir_fds(self) -> None:
        git_fd = self._git_fd
        self._git_fd = None
        co_fd = self._checkout_fd
        self._checkout_fd = None
        if git_fd is not None:
            try:
                os.close(git_fd)
            except OSError as exc:
                self._cleanup_notes.append(f"close_git_fd:{type(exc).__name__}")
        if co_fd is not None:
            try:
                os.close(co_fd)
            except OSError as exc:
                self._cleanup_notes.append(f"close_checkout_fd:{type(exc).__name__}")

    def _abort(self, *, first_err: BaseException | None = None) -> None:
        self._closed = True
        self._failed = True
        self._clear_state()

        def _abort_batch() -> None:
            if self._batch is not None:
                self._batch._abort(first_err=first_err)

        _run_cleanup_steps_preserving_interrupts(
            first_err,
            [
                _abort_batch,
                self._release_dir_fds,
            ],
            notes=self._cleanup_notes,
        )

    def close(self) -> None:
        if self._failed:
            raise CheckError("StrictOfflineGitReader previously failed")
        if self._closed:
            return
        self._closed = True
        self._clear_state()
        ok = False
        first_err: BaseException | None = None
        try:
            self._recheck_repo_and_git()
            if self._batch is not None:
                self._batch.close()
            ok = True
        except (CheckError, KeyboardInterrupt, SystemExit, GeneratorExit) as exc:
            first_err = exc
            raise
        finally:
            if not ok:
                self._abort(first_err=first_err)
            else:
                self._release_dir_fds()

    def __enter__(self) -> StrictOfflineGitReader:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, _exc_tb: Any) -> None:
        if exc_type is not None:
            self._abort(first_err=exc_val)
        else:
            self.close()


# ---------------------------------------------------------------------------
# §2, §4, §5 Identity, matrix/fit authorizations, and private deployments
# ---------------------------------------------------------------------------

def validate_ref(obj: Any, *, expected_path: str | None = None, label: str = "ref") -> dict[str, str]:
    rec = _require_exact_keys(obj, frozenset({"path", "sha256"}), label=label)
    path = rec["path"]
    validate_repo_relative_path(path, label=f"{label}.path")
    if expected_path is not None and path != expected_path:
        raise CheckError(f"{label}.path: expected {expected_path}")
    if not is_sha256_hex(rec["sha256"]):
        raise CheckError(f"{label}.sha256: invalid sha256")
    return {"path": path, "sha256": rec["sha256"]}


def validate_authorization_ref(
    obj: Any,
    *,
    expected_path: str | None = None,
    label: str = "authorization",
) -> dict[str, str]:
    rec = _require_exact_keys(obj, frozenset({"path", "commit", "sha256"}), label=label)
    path = rec["path"]
    validate_repo_relative_path(path, label=f"{label}.path")
    if expected_path is not None and path != expected_path:
        raise CheckError(f"{label}.path: expected {expected_path}")
    if not is_commit_hex(rec["commit"]):
        raise CheckError(f"{label}.commit: invalid commit")
    if not is_sha256_hex(rec["sha256"]):
        raise CheckError(f"{label}.sha256: invalid sha256")
    return {"path": path, "commit": rec["commit"], "sha256": rec["sha256"]}


def validate_code_sha_map(
    obj: Any,
    *,
    label: str,
    required_paths: frozenset[str] | None = None,
) -> dict[str, str]:
    if type(obj) is not dict or not obj:
        raise CheckError(f"{label}: expected non-empty path-to-sha map")
    out: dict[str, str] = {}
    for k, v in obj.items():
        validate_repo_relative_path(k, label=f"{label}.key")
        if _is_test_path(k):
            raise CheckError(f"{label}: test path excluded from runtime code map")
        if not is_sha256_hex(v):
            raise CheckError(f"{label}: invalid sha256 value")
        out[k] = v
    if required_paths is not None:
        for req in required_paths:
            if req not in out:
                raise CheckError(f"{label}: missing required code root {req}")
    return out


def validate_identity(obj: Any, *, label: str = "identity") -> dict[str, Any]:
    """Validate common 5-field Identity object per §2."""
    rec = _require_exact_keys(
        obj,
        frozenset({"revision", "tag_object", "build", "profiles", "registrations"}),
        label=label,
    )
    revision = rec["revision"]
    tag_object = rec["tag_object"]
    if not is_commit_hex(revision):
        raise CheckError(f"{label}.revision: invalid commit")
    if not is_commit_hex(tag_object):
        raise CheckError(f"{label}.tag_object: invalid tag_object")

    build = _require_exact_keys(
        rec["build"],
        frozenset({"commit", "dirty", "result_class", "wheel_sha256"}),
        label=f"{label}.build",
    )
    if build["commit"] != revision:
        raise CheckError(f"{label}.build.commit: must equal revision")
    if build["dirty"] is not False:
        raise CheckError(f"{label}.build.dirty: must be false")
    if build["result_class"] != "formal":
        raise CheckError(f"{label}.build.result_class: must be 'formal'")
    if not is_sha256_hex(build["wheel_sha256"]):
        raise CheckError(f"{label}.build.wheel_sha256: invalid sha256")

    profiles = _require_exact_keys(rec["profiles"], frozenset({"gb10", "rtx4070"}), label=f"{label}.profiles")
    for dev, (exp_path, exp_sha) in APPROVED_PROFILES.items():
        ref = validate_ref(profiles[dev], expected_path=exp_path, label=f"{label}.profiles.{dev}")
        if ref["sha256"] != exp_sha:
            raise CheckError(f"{label}.profiles.{dev}: digest does not match approved profile")

    regs = _require_exact_keys(
        rec["registrations"],
        frozenset({"scope", "execution"}),
        label=f"{label}.registrations",
    )
    scope_reg = _require_exact_keys(
        regs["scope"], frozenset({"commit", "path", "sha256"}), label=f"{label}.registrations.scope"
    )
    if (
        scope_reg["path"] != SCOPE_REGISTRATION_PATH
        or scope_reg["commit"] != SCOPE_REGISTRATION_COMMIT
        or scope_reg["sha256"] != SCOPE_REGISTRATION_SHA256
    ):
        raise CheckError(f"{label}.registrations.scope: does not match approved scope registration")

    exec_reg = _require_exact_keys(
        regs["execution"], frozenset({"commit", "path", "sha256"}), label=f"{label}.registrations.execution"
    )
    if (
        exec_reg["path"] != EXECUTION_REGISTRATION_PATH
        or not is_commit_hex(exec_reg["commit"])
        or not is_sha256_hex(exec_reg["sha256"])
    ):
        raise CheckError(f"{label}.registrations.execution: invalid execution registration")

    return rec


def extract_identity_from_auth(auth_obj: dict[str, Any]) -> dict[str, Any]:
    return {
        "revision": auth_obj["revision"],
        "tag_object": auth_obj["tag_object"],
        "build": auth_obj["build"],
        "profiles": auth_obj["profiles"],
        "registrations": auth_obj["registrations"],
    }


def _validate_auth_schema(stage: str, obj: Any) -> dict[str, Any]:
    common = {
        "status",
        "timestamp_utc",
        "revision",
        "tag_object",
        "build",
        "profiles",
        "registrations",
    }
    if stage == "matrix":
        extra = {
            "output_names",
            "historical_inputs_sha256",
            "fit_code_sha256",
            "comparison_code_sha256",
            "environment_expectation",
            "build_receipt",
            "deployment_sha256",
        }
    elif stage == "fit":
        extra = {
            "output_names",
            "matrix_run",
            "matrix",
            "row_inventory",
            "stage1_receipt",
            "deployment_sha256",
        }
    else:
        raise CheckError("Offline checker supports only 'matrix' and 'fit' authorizations")

    rec = _require_exact_keys(obj, frozenset(common | extra), label=f"auth.{stage}")
    if rec["status"] != AUTH_STATUSES[stage]:
        raise CheckError(f"auth.{stage}.status: unexpected status")
    if not is_valid_utc(rec["timestamp_utc"]):
        raise CheckError(f"auth.{stage}.timestamp_utc: invalid UTC timestamp")
    validate_identity(extract_identity_from_auth(rec), label=f"auth.{stage}")

    if stage == "matrix":
        if rec["output_names"] != STAGE_OUTPUT_NAMES["matrix"]:
            raise CheckError("auth.matrix.output_names: must match fixed sorted matrix outputs")
        if rec["historical_inputs_sha256"] != HISTORICAL_INPUTS_SHA256:
            raise CheckError("auth.matrix.historical_inputs_sha256: mismatch")
        fit_map = validate_code_sha_map(
            rec["fit_code_sha256"],
            label="auth.matrix.fit_code_sha256",
            required_paths=FIT_REQUIRED_CODE_PATHS,
        )
        cmp_map = validate_code_sha_map(
            rec["comparison_code_sha256"],
            label="auth.matrix.comparison_code_sha256",
            required_paths=CHECKER_REQUIRED_CODE_PATHS,
        )
        for shared_path in set(fit_map) & set(cmp_map):
            if fit_map[shared_path] != cmp_map[shared_path]:
                raise CheckError("auth.matrix: shared code path has differing SHA-256 across maps")
        validate_ref(
            rec["environment_expectation"],
            expected_path="validation/v03-fit-environment.json",
            label="auth.matrix.environment_expectation",
        )
        validate_ref(
            rec["build_receipt"],
            expected_path="v03-fit-build-receipt.json",
            label="auth.matrix.build_receipt",
        )
        if not is_sha256_hex(rec["deployment_sha256"]):
            raise CheckError("auth.matrix.deployment_sha256: invalid sha256")
    elif stage == "fit":
        if rec["output_names"] != STAGE_OUTPUT_NAMES["fit"]:
            raise CheckError("auth.fit.output_names: must match fixed sorted fit outputs")
        validate_ref(rec["matrix_run"], expected_path="v03-matrix-run.json", label="auth.fit.matrix_run")
        validate_ref(rec["matrix"], expected_path="v03-fit-matrix.json", label="auth.fit.matrix")
        validate_ref(
            rec["row_inventory"],
            expected_path="v03-fit-row-inventory.json",
            label="auth.fit.row_inventory",
        )
        validate_ref(
            rec["stage1_receipt"],
            expected_path="v03-fit-stage1-receipt.json",
            label="auth.fit.stage1_receipt",
        )
        if not is_sha256_hex(rec["deployment_sha256"]):
            raise CheckError("auth.fit.deployment_sha256: invalid sha256")

    return rec


def load_verified_authorizations(
    git_reader: StrictOfflineGitReader,
    *,
    up_to_stage: str,
) -> dict[str, tuple[dict[str, Any], dict[str, str]]]:
    """Load and verify post-tag authorizations for offline checker ('matrix' or 'fit').

    Verifies:
      - ``refs/tags/v0.3-final`` matches ``HEAD``, ``revision``, and ``tag_object``
      - All three stage authorization paths are absent from the tag tree (DECISIONS-16 A1)
      - Both registrations are immutable first-parent additions and byte-identical in tag
      - Both approved profiles, matrix environment_expectation, AND every entry in both
        ``fit_code_sha256`` and ``comparison_code_sha256`` match tagged Git blobs
      - Strict ordering matrix < fit and identical Identity across stages
    """
    if up_to_stage not in ("matrix", "fit"):
        raise CheckError("Offline checker supports only 'matrix' or 'fit' authorizations")

    stages = ("matrix",) if up_to_stage == "matrix" else ("matrix", "fit")
    tag_obj_oid, tag_commit_oid = git_reader.resolve_v03_tag()

    # DECISIONS-16 A1: all three post-tag authorization paths must be absent in tag tree
    for auth_stage, auth_rel_path in AUTH_PATHS.items():
        if git_reader.tree_entry_at_commit(tag_commit_oid, auth_rel_path) is not None:
            raise CheckError(f"auth.{auth_stage}: authorization path must not exist in v0.3 tag tree")

    results: dict[str, tuple[dict[str, Any], dict[str, str]]] = {}
    ref_identity: dict[str, Any] | None = None
    prev_pos: int | None = None

    for stage in stages:
        rel_path = AUTH_PATHS[stage]
        intro_commit, raw_bytes, actual_sha = git_reader.verify_immutable_first_parent_addition(
            rel_path, allow_root_introduction=False
        )
        if not git_reader.is_ancestor(tag_commit_oid, intro_commit, strict=True):
            raise CheckError(f"auth.{stage}: introduction commit is not strictly after tag")

        pos = git_reader.first_parent_position(intro_commit)
        if prev_pos is not None and not (pos < prev_pos):
            raise CheckError(f"auth.{stage}: stage authorization order violated")
        prev_pos = pos

        auth_obj, _ = parse_strict_json_bytes(
            raw_bytes, role=f"auth.{stage}", expected_sha256=actual_sha, require_canonical=True
        )
        _validate_auth_schema(stage, auth_obj)

        ident = extract_identity_from_auth(auth_obj)
        if ident["revision"] != tag_commit_oid or ident["tag_object"] != tag_obj_oid:
            raise CheckError(f"auth.{stage}: identity revision/tag_object disagrees with v0.3 tag")

        if ref_identity is None:
            ref_identity = ident
            for reg_key in ("scope", "execution"):
                reg = ident["registrations"][reg_key]
                r_intro, r_bytes, r_sha = git_reader.verify_immutable_first_parent_addition(
                    reg["path"], allow_root_introduction=True
                )
                if r_intro != reg["commit"] or r_sha != reg["sha256"]:
                    raise CheckError(f"registrations.{reg_key}: commit or sha256 mismatch on main")
                if not git_reader.is_ancestor(r_intro, tag_commit_oid, strict=False):
                    raise CheckError(f"registrations.{reg_key}: introduction commit is not an ancestor of v0.3 tag")
                tag_bytes, tag_sha = git_reader.read_blob_at_commit(tag_commit_oid, reg["path"])
                if tag_sha != reg["sha256"] or tag_bytes != r_bytes:
                    raise CheckError(f"registrations.{reg_key}: tag blob disagrees with main addition")

            for dev, (p_path, p_sha) in APPROVED_PROFILES.items():
                _, actual_p_sha = git_reader.read_blob_at_commit(tag_commit_oid, p_path)
                if actual_p_sha != p_sha:
                    raise CheckError(f"profiles.{dev}: tagged blob SHA-256 mismatch")

            env_ref = auth_obj["environment_expectation"]
            _, actual_env_sha = git_reader.read_blob_at_commit(tag_commit_oid, env_ref["path"])
            if actual_env_sha != env_ref["sha256"]:
                raise CheckError("auth.matrix.environment_expectation: tagged blob SHA-256 mismatch")

            # Verify BOTH fit_code_sha256 and comparison_code_sha256 against tagged blobs
            for map_name in ("fit_code_sha256", "comparison_code_sha256"):
                for code_path, code_sha in auth_obj[map_name].items():
                    _, actual_c_sha = git_reader.read_blob_at_commit(tag_commit_oid, code_path)
                    if actual_c_sha != code_sha:
                        raise CheckError(f"{map_name}: tagged blob mismatch for {code_path}")
        else:
            if ident != ref_identity:
                raise CheckError(f"auth.{stage}: identity disagrees with upstream matrix authorization")

        auth_ref = {"path": rel_path, "commit": intro_commit, "sha256": actual_sha}
        results[stage] = (auth_obj, auth_ref)

    return results


def _paths_overlap(path_a: str, path_b: str) -> bool:
    return (
        path_a == path_b
        or path_a.startswith(path_b + "/")
        or path_b.startswith(path_a + "/")
    )


def _is_strictly_under(child: str, parent: str) -> bool:
    return child.startswith(parent + "/")


def _validate_directory_identity(obj: Any, *, label: str) -> dict[str, str]:
    rec = _require_exact_keys(obj, frozenset({"path", "root_id_sha256"}), label=label)
    validate_private_abs_path(rec["path"], label=f"{label}.path")
    if not is_sha256_hex(rec["root_id_sha256"]):
        raise CheckError(f"{label}.root_id_sha256: invalid sha256")
    return {"path": rec["path"], "root_id_sha256": rec["root_id_sha256"]}


def _validate_source_root(obj: Any, *, label: str) -> dict[str, str]:
    rec = _require_exact_keys(obj, frozenset({"path"}), label=label)
    validate_private_abs_path(rec["path"], label=f"{label}.path")
    return {"path": rec["path"]}


def _validate_private_core_wheel(obj: Any, *, label: str) -> dict[str, Any]:
    """Validate PrivateCoreWheel per SCHEMAS-v10 §9 (1607-1609)."""
    rec = _require_exact_keys(
        obj,
        frozenset({"distribution", "version", "archive", "root", "modules"}),
        label=label,
    )
    if type(rec["distribution"]) is not str or not rec["distribution"]:
        raise CheckError(f"{label}.distribution: expected non-empty str")
    if type(rec["version"]) is not str or not rec["version"]:
        raise CheckError(f"{label}.version: expected non-empty str")
    validate_private_abs_path(rec["archive"], label=f"{label}.archive")
    validate_private_abs_path(rec["root"], label=f"{label}.root")

    mods = rec["modules"]
    if type(mods) is not list or not mods:
        raise CheckError(f"{label}.modules: expected non-empty list of [import_name, relative_file]")
    prev_name: str | None = None
    for idx, pair in enumerate(mods):
        if type(pair) is not list or len(pair) != 2:
            raise CheckError(f"{label}.modules[{idx}]: expected 2-element list")
        imp_name, rel_file = pair
        if type(imp_name) is not str or not imp_name:
            raise CheckError(f"{label}.modules[{idx}][0]: expected non-empty import name")
        validate_wheel_member_path(rel_file, label=f"{label}.modules[{idx}][1]")
        if prev_name is not None and not (prev_name < imp_name):
            raise CheckError(f"{label}.modules: must be strictly sorted by unique import_name")
        prev_name = imp_name
    return rec


def _validate_fit_runtime_paths(obj: Any, *, label: str) -> dict[str, Any]:
    rec = _require_exact_keys(
        obj,
        frozenset(
            {
                "interpreter",
                "numpy_wheel",
                "numpy_root",
                "formal_wheel",
                "dependency_wheels",
                "libraries",
                "standard_library",
                "import_paths",
                "expectation",
                "runtime_expectation_sha256",
            }
        ),
        label=label,
    )
    for key in ("interpreter", "numpy_wheel", "numpy_root", "expectation"):
        validate_private_abs_path(rec[key], label=f"{label}.{key}")
    if os.path.basename(rec["expectation"]) != PRIVATE_RUNTIME_FILENAME:
        raise CheckError(f"{label}.expectation: basename must be {PRIVATE_RUNTIME_FILENAME}")
    if not is_sha256_hex(rec["runtime_expectation_sha256"]):
        raise CheckError(f"{label}.runtime_expectation_sha256: invalid sha256")

    fw = _validate_private_core_wheel(rec["formal_wheel"], label=f"{label}.formal_wheel")

    dep_wheels = rec["dependency_wheels"]
    if type(dep_wheels) is not list:
        raise CheckError(f"{label}.dependency_wheels: expected list")
    prev_dep_root: str | None = None
    seen_dep_norm_dists: set[str] = set()
    dep_roots: list[str] = []
    for idx, dw_raw in enumerate(dep_wheels):
        dw = _require_exact_keys(
            dw_raw,
            frozenset({"distribution", "wheel", "root"}),
            label=f"{label}.dependency_wheels[{idx}]",
        )
        if type(dw["distribution"]) is not str or _PEP508_NAME_RE.fullmatch(dw["distribution"]) is None:
            raise CheckError(
                f"{label}.dependency_wheels[{idx}].distribution: invalid PEP 508 distribution name"
            )
        norm_dist = _normalize_pep503_name(dw["distribution"])
        if norm_dist in _RESERVED_DEP_DIST_NORMS:
            raise CheckError(
                f"{label}.dependency_wheels[{idx}].distribution: reserved distribution name rejected"
            )
        validate_private_abs_path(dw["wheel"], label=f"{label}.dependency_wheels[{idx}].wheel")
        validate_private_abs_path(dw["root"], label=f"{label}.dependency_wheels[{idx}].root")
        if prev_dep_root is not None and not (prev_dep_root < dw["root"]):
            raise CheckError(f"{label}.dependency_wheels: must be strictly sorted by unique root")
        if norm_dist in seen_dep_norm_dists:
            raise CheckError(
                f"{label}.dependency_wheels: duplicate distribution after PEP 503 normalization rejected"
            )
        prev_dep_root = dw["root"]
        seen_dep_norm_dists.add(norm_dist)
        dep_roots.append(dw["root"])

    libs = rec["libraries"]
    if type(libs) is not dict or "libm" not in libs:
        raise CheckError(f"{label}.libraries: expected object containing 'libm'")
    for k, v in libs.items():
        if type(k) is not str or not k:
            raise CheckError(f"{label}.libraries: invalid key")
        validate_private_abs_path(v, label=f"{label}.libraries.{k}")

    stdlib = _require_exact_keys(
        rec["standard_library"], frozenset({"roots"}), label=f"{label}.standard_library"
    )
    if type(stdlib["roots"]) is not list or not stdlib["roots"]:
        raise CheckError(f"{label}.standard_library.roots: expected non-empty list")
    seen_std: set[str] = set()
    for root in stdlib["roots"]:
        parts = validate_private_abs_path(root, label=f"{label}.standard_library.roots")
        if root in seen_std:
            raise CheckError(f"{label}.standard_library.roots: duplicate entry rejected")
        seen_std.add(root)
        if _has_site_or_dist_packages(parts):
            raise CheckError(f"{label}.standard_library.roots: site-packages/dist-packages rejected")

    # DECISIONS-29C §1: wheel archive uniqueness, root non-overlap, and archive-outside-root (normalized path prefix)
    all_wheel_archives = [rec["numpy_wheel"], fw["archive"], *(dw["wheel"] for dw in dep_wheels)]
    if len(set(all_wheel_archives)) != len(all_wheel_archives):
        raise CheckError(f"{label}: wheel archive paths must be pairwise distinct")

    all_wheel_roots = [rec["numpy_root"], fw["root"], *dep_roots]
    wheel_roots = set(all_wheel_roots)
    for i in range(len(all_wheel_roots)):
        for j in range(i + 1, len(all_wheel_roots)):
            if _paths_overlap(all_wheel_roots[i], all_wheel_roots[j]):
                raise CheckError(f"{label}: wheel roots must be distinct and non-overlapping")

    for arch in all_wheel_archives:
        for wroot in all_wheel_roots:
            if arch == wroot or arch.startswith(wroot + "/"):
                raise CheckError(f"{label}: wheel archive path must not equal or lie inside any wheel root")

    imp = rec["import_paths"]
    if type(imp) is not list or not imp:
        raise CheckError(f"{label}.import_paths: expected non-empty list")
    seen_imp: set[str] = set()
    for item in imp:
        parts = validate_private_abs_path(item, label=f"{label}.import_paths")
        if item in seen_imp:
            raise CheckError(f"{label}.import_paths: duplicate entry rejected")
        seen_imp.add(item)
        if item not in wheel_roots and _has_site_or_dist_packages(parts):
            raise CheckError(f"{label}.import_paths: site-packages/dist-packages rejected")

    for wr in all_wheel_roots:
        if imp.count(wr) != 1:
            raise CheckError(f"{label}.import_paths: must contain every wheel root once each")

    return rec


def load_verified_checker_deployment(
    deployment_path: str,
    *,
    expected_stage: str,
    expected_deployment_sha256: str,
    expected_checkout: str,
) -> tuple[dict[str, Any], VerifiedDirectory, VerifiedDirectory]:
    """Safely read, hash-verify, and validate a matrix/fit deployment and its root-ids.

    Hash equality against ``expected_deployment_sha256`` is verified before any
    embedded path is inspected or opened. Enforces only directory isolation rules
    grounded in SCHEMAS-v10 §§5, 8, 12.
    """
    if expected_stage not in ("matrix", "fit"):
        raise CheckError("Checker deployment stage must be 'matrix' or 'fit'")
    if not is_sha256_hex(expected_deployment_sha256):
        raise CheckError("expected_deployment_sha256 must be 64 lowercase hex")
    validate_private_abs_path(expected_checkout, label="expected_checkout")

    parts = validate_private_abs_path(deployment_path, label="deployment_path")
    expected_filename = f"v03-{expected_stage}-deployment.json"
    if parts[-1] != expected_filename:
        raise CheckError(f"deployment_path: basename must be {expected_filename}")

    obj, _, _ = read_strict_json_file(
        deployment_path,
        role=f"deployment.{expected_stage}",
        expected_sha256=expected_deployment_sha256,
        require_canonical=True,
    )

    rec = _require_exact_keys(
        obj,
        frozenset(
            {
                "stage",
                "nonce",
                "output_root",
                "private_evidence_root",
                "checkout",
                "input_roots",
                "runtime",
            }
        ),
        label=f"deployment.{expected_stage}",
    )
    if rec["stage"] != expected_stage:
        raise CheckError(f"deployment.{expected_stage}.stage: mismatch")
    if not is_nonce_hex(rec["nonce"]):
        raise CheckError(f"deployment.{expected_stage}.nonce: invalid nonce")

    validate_private_abs_path(rec["checkout"], label=f"deployment.{expected_stage}.checkout")
    if rec["checkout"] != expected_checkout:
        raise CheckError(f"deployment.{expected_stage}.checkout: disagrees with running checkout")

    out_id = _validate_directory_identity(
        rec["output_root"], label=f"deployment.{expected_stage}.output_root"
    )
    priv_id = _validate_directory_identity(
        rec["private_evidence_root"], label=f"deployment.{expected_stage}.private_evidence_root"
    )

    # §5 L824-826, L830, L856, L867-868: output_root, private_evidence_root, deployment outside checkout & disjoint
    if _paths_overlap(out_id["path"], expected_checkout):
        raise CheckError("deployment: output_root must be outside checkout")
    if _paths_overlap(priv_id["path"], expected_checkout):
        raise CheckError("deployment: private_evidence_root must be outside checkout")
    if _paths_overlap(priv_id["path"], out_id["path"]):
        raise CheckError("deployment: private_evidence_root and output_root must be disjoint")
    if _paths_overlap(deployment_path, expected_checkout) or _paths_overlap(deployment_path, out_id["path"]):
        raise CheckError("deployment: deployment file must live outside checkout and output_root")

    in_roots = _require_exact_keys(
        rec["input_roots"],
        frozenset({"historical_inputs", "historical_ir", "build"}),
        label=f"deployment.{expected_stage}.input_roots",
    )
    input_root_items: list[tuple[str, str]] = []
    for role_name in ("historical_inputs", "historical_ir", "build"):
        sr = _validate_source_root(in_roots[role_name], label=f"deployment.input_roots.{role_name}")
        if _paths_overlap(sr["path"], expected_checkout):
            raise CheckError(f"deployment.input_roots.{role_name}: must be outside checkout")
        if _paths_overlap(sr["path"], out_id["path"]):
            raise CheckError(f"deployment.input_roots.{role_name}: must not overlap output_root")
        if _paths_overlap(sr["path"], priv_id["path"]):
            raise CheckError(f"deployment.input_roots.{role_name}: must not overlap private_evidence_root")
        for prev_role, prev_path in input_root_items:
            if _paths_overlap(sr["path"], prev_path):
                raise CheckError(
                    f"deployment.input_roots.{role_name}: must not overlap input_roots.{prev_role}"
                )
        input_root_items.append((role_name, sr["path"]))

    rt = _validate_fit_runtime_paths(rec["runtime"], label=f"deployment.{expected_stage}.runtime")

    # §5 L824-826 & DECISIONS-29: interpreter env & unpacked wheels outside checkout and output_root
    rt_isolated_paths: list[tuple[str, str]] = [
        ("interpreter", rt["interpreter"]),
        ("numpy_wheel", rt["numpy_wheel"]),
        ("numpy_root", rt["numpy_root"]),
        ("formal_wheel.archive", rt["formal_wheel"]["archive"]),
        ("formal_wheel.root", rt["formal_wheel"]["root"]),
    ]
    for idx, dw in enumerate(rt["dependency_wheels"]):
        rt_isolated_paths.append((f"dependency_wheels[{idx}].wheel", dw["wheel"]))
        rt_isolated_paths.append((f"dependency_wheels[{idx}].root", dw["root"]))
    for rt_path_name, rt_path_val in rt_isolated_paths:
        if _paths_overlap(rt_path_val, expected_checkout):
            raise CheckError(f"deployment.runtime.{rt_path_name}: must be outside checkout")
        if _paths_overlap(rt_path_val, out_id["path"]):
            raise CheckError(f"deployment.runtime.{rt_path_name}: must be outside output_root")

    # §5 L883-884: formal wheel archive resolves under approved build root
    build_root = in_roots["build"]["path"]
    if not _is_strictly_under(rt["formal_wheel"]["archive"], build_root):
        raise CheckError("deployment.runtime.formal_wheel.archive: must reside under input_roots.build")

    # §8 L1312-1313: runtime.expectation outside Git, public root, and private evidence root
    exp_path = rt["expectation"]
    if (
        _paths_overlap(exp_path, expected_checkout)
        or _paths_overlap(exp_path, out_id["path"])
        or _paths_overlap(exp_path, priv_id["path"])
    ):
        raise CheckError(
            "deployment.runtime.expectation: must be outside checkout, output_root, and private_evidence_root"
        )

    public_dir = VerifiedDirectory(
        out_id["path"],
        expected_purpose="public_output",
        expected_root_id_sha256=out_id["root_id_sha256"],
        label="public_output_root",
    )
    ok = False
    try:
        private_dir = VerifiedDirectory(
            priv_id["path"],
            expected_purpose="private_evidence",
            expected_root_id_sha256=priv_id["root_id_sha256"],
            label="private_evidence_root",
        )
        ok = True
    finally:
        if not ok:
            public_dir.close()

    return rec, public_dir, private_dir


def bootstrap_checker_context(
    *,
    stage: str,
    deployment_path: str,
    default_sys_path: list[str],
) -> dict[str, Any]:
    """Execute the §10 / DECISIONS-11A / DECISIONS-16 / 17A / 17B offline checker bootstrap.

    ``default_sys_path`` must be the interpreter's ``-I -S -B`` default ``sys.path`` recorded
    by the entry point BEFORE appending ``checkout`` to the end of ``sys.path`` (never
    reverse-derived from the deployment). Does NOT reassign or reorder ``sys.path``.
    Does NOT write any formal receipt. Caller must close ``public_dir`` and ``private_dir``.
    """
    if stage not in ("matrix", "fit"):
        raise CheckError("bootstrap: stage must be 'matrix' or 'fit'")
    verify_isolated_startup_flags()
    verify_no_forbidden_preauth_modules()

    module_file = __file__
    validate_private_abs_path(module_file, label="bootstrap.module_file")
    suffix = "/validation/v03_check_fit.py"
    if not module_file.endswith(suffix) or len(module_file) <= len(suffix):
        raise CheckError("bootstrap.module_file: must reside at <checkout>/validation/v03_check_fit.py")
    running_checkout = module_file[:-len(suffix)]
    validate_private_abs_path(running_checkout, label="bootstrap.running_checkout")

    verify_default_sys_path(default_sys_path, expected_checkout=running_checkout)
    _get_fit_checker()
    verify_preauth_loaded_modules(running_checkout)

    # Step 3: read initially untrusted bootstrap expectation and extract only 'git'
    env_path = f"{running_checkout}/validation/v03-fit-environment.json"
    env_obj, env_sha, env_raw = read_strict_json_file(
        env_path, role="bootstrap.environment_expectation", require_canonical=True
    )
    if type(env_obj) is not dict or "git" not in env_obj:
        raise CheckError("bootstrap.environment_expectation: missing git pin")
    git_pin = env_obj["git"]

    # Steps 4-6: verify git pin, admit repository, open offline 6-command Git reader
    git_reader = StrictOfflineGitReader(running_checkout, git_pin=git_pin)
    public_dir: VerifiedDirectory | None = None
    private_dir: VerifiedDirectory | None = None
    succeeded = False
    try:
        auths = load_verified_authorizations(git_reader, up_to_stage=stage)
        matrix_auth, _ = auths["matrix"]
        stage_auth, _ = auths[stage]

        env_ref = matrix_auth["environment_expectation"]
        if env_sha != env_ref["sha256"]:
            raise CheckError("bootstrap.environment_expectation: SHA-256 disagrees with matrix authorization")
        _, tag_commit = git_reader.resolve_v03_tag()
        tag_env_bytes, tag_env_sha = git_reader.read_blob_at_commit(tag_commit, env_ref["path"])
        if tag_env_sha != env_sha or tag_env_bytes != env_raw:
            raise CheckError("bootstrap.environment_expectation: checkout bytes differ from tagged blob")

        deployment, public_dir, private_dir = load_verified_checker_deployment(
            deployment_path,
            expected_stage=stage,
            expected_deployment_sha256=stage_auth["deployment_sha256"],
            expected_checkout=running_checkout,
        )

        checker_env = observe_and_verify_checker_environment(env_obj, deployment)
        stdlib_roots = verify_standard_library(deployment["runtime"]["standard_library"])
        checker_sys_path = verify_checker_import_paths(
            deployment["runtime"]["import_paths"],
            checkout=running_checkout,
            default_sys_path=default_sys_path,
            numpy_root=deployment["runtime"]["numpy_root"],
            formal_wheel_root=deployment["runtime"]["formal_wheel"]["root"],
            dependency_wheel_roots=[
                dw["root"] for dw in deployment["runtime"]["dependency_wheels"]
            ],
            stdlib_roots=stdlib_roots,
        )

        cmp_map = matrix_auth["comparison_code_sha256"]
        tag_blobs: dict[str, bytes] = {}
        for rel_path in cmp_map:
            blob_bytes, _ = git_reader.read_blob_at_commit(tag_commit, rel_path)
            tag_blobs[rel_path] = blob_bytes

        # Close batch cleanly and run final repo/git recheck BEFORE returning verified result
        main_pin = git_reader.main_pin
        head_commit = git_reader.head_commit
        git_reader.close()

        verified_modules = verify_loaded_checker_modules(
            checkout=running_checkout,
            comparison_code_sha256=cmp_map,
            tag_blobs_by_path=tag_blobs,
            stdlib_roots=stdlib_roots,
        )
        succeeded = True
    finally:
        if not succeeded:
            if private_dir is not None:
                private_dir.close()
            if public_dir is not None:
                public_dir.close()
            git_reader._abort()

    return {
        "checkout": running_checkout,
        "main_pin": main_pin,
        "head_commit": head_commit,
        "authorizations": auths,
        "deployment": deployment,
        "public_dir": public_dir,
        "private_dir": private_dir,
        "checker_environment": checker_env,
        "checker_sys_path": checker_sys_path,
        "verified_modules": verified_modules,
    }


# ---------------------------------------------------------------------------
# §6 & DECISIONS-16 B-9 Strict v10 Stage 1 & Stage 2 receipt schema validators
# ---------------------------------------------------------------------------

_VALUE_SCALAR_FIELDS = frozenset(
    {
        "device",
        "original_split",
        "sample_count",
        "measured_ns",
        "tile.waves",
        "tile.wave_floor_ns",
        "tile.launch_ns",
    }
)


def _is_valid_indexed_field(field: str, prefix: str, width: int) -> bool:
    if not field.startswith(prefix) or not field.endswith("]"):
        return False
    idx_str = field[len(prefix):-1]
    if INDEX_TOKEN_RE.fullmatch(idx_str) is None:
        return False
    idx = int(idx_str)
    return 0 <= idx < width


def _failure_sort_key(rec: dict[str, Any]) -> tuple[str, int, int, int, str]:
    row_index = rec["row_index"]
    field = rec["field"]
    return (
        rec["rule"],
        0 if row_index is None else 1,
        0 if row_index is None else row_index,
        0 if field is None else 1,
        "" if field is None else field,
    )


def _require_nonnegative_decimal(value: Any, *, label: str) -> Decimal:
    if not is_valid_decimal_str(value):
        raise CheckError(f"{label}: invalid decimal string")
    dec = Decimal(value)
    if dec < 0:
        raise CheckError(f"{label}: value must be nonnegative")
    return dec


def _validate_failure_list(
    failures: Any,
    *,
    family: str,
    allowed_rules: frozenset[str],
    label: str,
) -> list[dict[str, Any]]:
    if type(failures) is not list:
        raise CheckError(f"{label}: failures must be a list")
    n_rows = FAMILY_ROW_COUNTS[family]
    width = FAMILY_FEATURE_WIDTH[family]

    prev_key: tuple[str, int, int, int, str] | None = None
    for idx, item in enumerate(failures):
        rec = _require_exact_keys(
            item, frozenset({"rule", "row_index", "field"}), label=f"{label}[{idx}]"
        )
        rule = rec["rule"]
        row_index = rec["row_index"]
        field = rec["field"]
        if type(rule) is not str or rule not in allowed_rules:
            raise CheckError(f"{label}[{idx}].rule: disallowed failure rule")

        if rule == "coverage":
            if row_index is not None or field is not None:
                raise CheckError(f"{label}[{idx}]: coverage requires null row_index and field")
        elif rule == "value":
            if not is_exact_int(row_index) or not (0 <= row_index < n_rows):
                raise CheckError(f"{label}[{idx}]: value requires row_index in [0, {n_rows})")
            if type(field) is not str or not (
                field in _VALUE_SCALAR_FIELDS
                or _is_valid_indexed_field(field, "tile.values[", width)
            ):
                raise CheckError(f"{label}[{idx}]: invalid value field")
        elif rule == "target":
            if not is_exact_int(row_index) or not (0 <= row_index < n_rows) or field != "target":
                raise CheckError(f"{label}[{idx}]: target requires valid row_index and field='target'")
        elif rule == "B_a":
            if row_index is not None or type(field) is not str or not _is_valid_indexed_field(
                field, "coefficients.center[", width
            ):
                raise CheckError(f"{label}[{idx}]: invalid B_a record")
        elif rule == "B_b":
            if row_index is not None or type(field) is not str or not _is_valid_indexed_field(
                field, "coefficients.scale[", width
            ):
                raise CheckError(f"{label}[{idx}]: invalid B_b record")
        elif rule == "B_c":
            if row_index is not None or field != "coefficients.intercept":
                raise CheckError(f"{label}[{idx}]: invalid B_c record")
        elif rule == "B_d":
            if row_index is not None or type(field) is not str or not _is_valid_indexed_field(
                field, "coefficients.weights[", width
            ):
                raise CheckError(f"{label}[{idx}]: invalid B_d record")
        elif rule in ("B_e", "arithmetic"):
            if not is_exact_int(row_index) or not (0 <= row_index < n_rows) or field is not None:
                raise CheckError(f"{label}[{idx}]: {rule} requires valid row_index and null field")

        sort_key = _failure_sort_key(rec)
        if prev_key is not None and not (prev_key < sort_key):
            raise CheckError(f"{label}: failures must be deduplicated and strictly sorted")
        prev_key = sort_key

    return failures


def _validate_a_result(obj: Any, *, family: str, stage: int, label: str) -> dict[str, Any]:
    rec = _require_exact_keys(obj, frozenset({"pass", "checked_rows", "failures"}), label=label)
    if type(rec["pass"]) is not bool:
        raise CheckError(f"{label}.pass: must be bool")
    if not is_exact_int(rec["checked_rows"]) or rec["checked_rows"] != FAMILY_ROW_COUNTS[family]:
        raise CheckError(f"{label}.checked_rows: must equal {FAMILY_ROW_COUNTS[family]}")
    allowed = frozenset({"coverage", "value"}) if stage == 1 else frozenset({"value", "target"})
    failures = _validate_failure_list(rec["failures"], family=family, allowed_rules=allowed, label=f"{label}.failures")
    if stage == 1:
        cov_count = sum(1 for f in failures if f["rule"] == "coverage")
        if cov_count > 1 or (cov_count == 1 and len(failures) != 1):
            raise CheckError(f"{label}.failures: coverage failure must be the sole record for its family")
    if rec["pass"] != (len(failures) == 0):
        raise CheckError(f"{label}.pass: must equal (len(failures) == 0)")
    return rec


def _validate_difference(obj: Any, *, label: str) -> dict[str, Any]:
    rec = _require_exact_keys(
        obj,
        frozenset({"official", "reference", "absolute", "relative", "normalized"}),
        label=label,
    )
    if not is_valid_decimal_str(rec["official"]):
        raise CheckError(f"{label}.official: invalid decimal string")
    if not is_valid_decimal_str(rec["reference"]):
        raise CheckError(f"{label}.reference: invalid decimal string")
    _require_nonnegative_decimal(rec["absolute"], label=f"{label}.absolute")
    _require_nonnegative_decimal(rec["normalized"], label=f"{label}.normalized")
    ref_is_zero = Decimal(rec["reference"]) == 0
    if ref_is_zero:
        if rec["relative"] is not None:
            raise CheckError(f"{label}.relative: must be null when reference is zero")
    else:
        if rec["relative"] is None:
            raise CheckError(f"{label}.relative: must not be null when reference is non-zero")
        _require_nonnegative_decimal(rec["relative"], label=f"{label}.relative")
    return rec


def _validate_row_key(obj: Any, *, family: str, label: str) -> dict[str, str]:
    rec = _require_exact_keys(
        obj, frozenset({"source", "case_id", "config_id", "cache"}), label=label
    )
    src = rec["source"]
    if type(src) is not str or src not in SOURCE_EXPECTED_META or SOURCE_EXPECTED_META[src][0] != family:
        raise CheckError(f"{label}.source: unregistered source or family mismatch")
    for k in ("case_id", "config_id"):
        if type(rec[k]) is not str or not rec[k]:
            raise CheckError(f"{label}.{k}: expected non-empty str")
    if rec["cache"] not in ("warm", "cold"):
        raise CheckError(f"{label}.cache: must be 'warm' or 'cold'")
    return rec


def _validate_b_result(obj: Any, *, family: str, label: str) -> dict[str, Any]:
    rec = _require_exact_keys(
        obj,
        frozenset({"pass", "checked_rows", "failures", "maxima", "e_worst_row", "diagnostics"}),
        label=label,
    )
    if type(rec["pass"]) is not bool:
        raise CheckError(f"{label}.pass: must be bool")
    if not is_exact_int(rec["checked_rows"]) or rec["checked_rows"] != FAMILY_ROW_COUNTS[family]:
        raise CheckError(f"{label}.checked_rows: must equal {FAMILY_ROW_COUNTS[family]}")
    failures = _validate_failure_list(
        rec["failures"],
        family=family,
        allowed_rules=frozenset({"B_a", "B_b", "B_c", "B_d", "B_e", "arithmetic"}),
        label=f"{label}.failures",
    )
    if rec["pass"] != (len(failures) == 0):
        raise CheckError(f"{label}.pass: must equal (len(failures) == 0)")

    # Same row cannot carry both B_e and arithmetic
    be_rows = {f["row_index"] for f in failures if f["rule"] == "B_e"}
    arith_rows = {f["row_index"] for f in failures if f["rule"] == "arithmetic"}
    if be_rows & arith_rows:
        raise CheckError(f"{label}.failures: same row cannot have both B_e and arithmetic")

    maxima = _require_exact_keys(
        rec["maxima"], frozenset({"a", "b", "c", "d", "e"}), label=f"{label}.maxima"
    )
    for k, rule_name in (("a", "B_a"), ("b", "B_b"), ("c", "B_c"), ("d", "B_d")):
        val_dec = _require_nonnegative_decimal(maxima[k], label=f"{label}.maxima.{k}")
        has_rule = any(f["rule"] == rule_name for f in failures)
        if has_rule != (val_dec > FORMAL_EPSILON_DEC):
            raise CheckError(
                f"{label}.maxima.{k}: {rule_name} failures must match (maxima.{k} > epsilon)"
            )

    has_arith = bool(arith_rows)
    if has_arith:
        if maxima["e"] is not None or rec["e_worst_row"] is not None:
            raise CheckError(f"{label}: arithmetic failure requires null maxima.e and e_worst_row")
    else:
        if maxima["e"] is None:
            raise CheckError(f"{label}.maxima.e: null maxima.e requires at least one arithmetic failure")
        e_dec = _require_nonnegative_decimal(maxima["e"], label=f"{label}.maxima.e")
        has_be = bool(be_rows)
        if has_be != (e_dec > FORMAL_EPSILON_DEC):
            raise CheckError(f"{label}.maxima.e: B_e failures must match (maxima.e > epsilon)")
        if e_dec == 0:
            if rec["e_worst_row"] is not None:
                raise CheckError(f"{label}.e_worst_row: must be null when maxima.e is zero")
        else:
            _validate_row_key(rec["e_worst_row"], family=family, label=f"{label}.e_worst_row")

    width = FAMILY_FEATURE_WIDTH[family]
    diag = _require_exact_keys(
        rec["diagnostics"],
        frozenset({"center", "scale", "intercept", "weights", "kappa_inf", "residual_l2_approx"}),
        label=f"{label}.diagnostics",
    )
    for arr_key in ("center", "scale", "weights"):
        arr = diag[arr_key]
        if type(arr) is not list or len(arr) != width:
            raise CheckError(f"{label}.diagnostics.{arr_key}: expected list of length {width}")
        for i, item in enumerate(arr):
            _validate_difference(item, label=f"{label}.diagnostics.{arr_key}[{i}]")
    _validate_difference(diag["intercept"], label=f"{label}.diagnostics.intercept")
    _require_nonnegative_decimal(diag["kappa_inf"], label=f"{label}.diagnostics.kappa_inf")
    if diag["residual_l2_approx"] is not None:
        _require_nonnegative_decimal(
            diag["residual_l2_approx"], label=f"{label}.diagnostics.residual_l2_approx"
        )
    return rec


def validate_stage1_receipt(obj: Any) -> dict[str, Any]:
    """Validate v10 Stage 1 comparison receipt schema per §6 & DECISIONS-16 B-9."""
    rec = _require_exact_keys(
        obj,
        frozenset(
            {
                "identity",
                "timestamp_utc",
                "status",
                "authorization",
                "deployment_sha256",
                "comparison_code_sha256",
                "private_environment_sha256",
                "stage",
                "matrix_run",
                "matrix",
                "row_inventory",
                "environment_receipt",
                "families",
            }
        ),
        label="stage1_receipt",
    )
    validate_identity(rec["identity"], label="stage1_receipt.identity")
    if not is_valid_utc(rec["timestamp_utc"]):
        raise CheckError("stage1_receipt.timestamp_utc: invalid UTC timestamp")
    if rec["status"] not in ("PASS", "FAIL"):
        raise CheckError("stage1_receipt.status: must be PASS or FAIL")
    validate_authorization_ref(
        rec["authorization"], expected_path=AUTH_PATHS["matrix"], label="stage1_receipt.authorization"
    )
    if not is_sha256_hex(rec["deployment_sha256"]):
        raise CheckError("stage1_receipt.deployment_sha256: invalid sha256")
    validate_code_sha_map(
        rec["comparison_code_sha256"],
        label="stage1_receipt.comparison_code_sha256",
        required_paths=CHECKER_REQUIRED_CODE_PATHS,
    )
    if not is_sha256_hex(rec["private_environment_sha256"]):
        raise CheckError("stage1_receipt.private_environment_sha256: invalid sha256")
    if not is_exact_int(rec["stage"]) or rec["stage"] != 1:
        raise CheckError("stage1_receipt.stage: must be integer 1")

    validate_ref(rec["matrix_run"], expected_path="v03-matrix-run.json", label="stage1_receipt.matrix_run")
    validate_ref(rec["matrix"], expected_path="v03-fit-matrix.json", label="stage1_receipt.matrix")
    validate_ref(
        rec["row_inventory"],
        expected_path="v03-fit-row-inventory.json",
        label="stage1_receipt.row_inventory",
    )
    validate_ref(
        rec["environment_receipt"],
        expected_path="v03-matrix-environment-receipt.json",
        label="stage1_receipt.environment_receipt",
    )

    fams = _require_exact_keys(rec["families"], frozenset(EXPECTED_FAMILIES), label="stage1_receipt.families")
    all_pass = True
    for fam in EXPECTED_FAMILIES:
        ares = _validate_a_result(fams[fam], family=fam, stage=1, label=f"stage1_receipt.families.{fam}")
        if not ares["pass"]:
            all_pass = False
    if rec["status"] != ("PASS" if all_pass else "FAIL"):
        raise CheckError("stage1_receipt.status: disagrees with family pass flags")
    return rec


def validate_stage2_receipt(obj: Any) -> dict[str, Any]:
    """Validate v10 Stage 2 comparison receipt schema per §6 & DECISIONS-16 B-9."""
    rec = _require_exact_keys(
        obj,
        frozenset(
            {
                "identity",
                "timestamp_utc",
                "status",
                "authorization",
                "deployment_sha256",
                "comparison_code_sha256",
                "private_environment_sha256",
                "stage",
                "matrix_run",
                "fit_run",
                "matrix",
                "row_inventory",
                "fits",
                "stage1_receipt",
                "environment_receipt",
                "epsilon",
                "penalty",
                "families",
            }
        ),
        label="stage2_receipt",
    )
    validate_identity(rec["identity"], label="stage2_receipt.identity")
    if not is_valid_utc(rec["timestamp_utc"]):
        raise CheckError("stage2_receipt.timestamp_utc: invalid UTC timestamp")
    if rec["status"] not in ("PASS", "FAIL"):
        raise CheckError("stage2_receipt.status: must be PASS or FAIL")
    validate_authorization_ref(
        rec["authorization"], expected_path=AUTH_PATHS["fit"], label="stage2_receipt.authorization"
    )
    if not is_sha256_hex(rec["deployment_sha256"]):
        raise CheckError("stage2_receipt.deployment_sha256: invalid sha256")
    validate_code_sha_map(
        rec["comparison_code_sha256"],
        label="stage2_receipt.comparison_code_sha256",
        required_paths=CHECKER_REQUIRED_CODE_PATHS,
    )
    if not is_sha256_hex(rec["private_environment_sha256"]):
        raise CheckError("stage2_receipt.private_environment_sha256: invalid sha256")
    if not is_exact_int(rec["stage"]) or rec["stage"] != 2:
        raise CheckError("stage2_receipt.stage: must be integer 2")

    validate_ref(rec["matrix_run"], expected_path="v03-matrix-run.json", label="stage2_receipt.matrix_run")
    validate_ref(rec["fit_run"], expected_path="v03-fit-run.json", label="stage2_receipt.fit_run")
    validate_ref(rec["matrix"], expected_path="v03-fit-matrix.json", label="stage2_receipt.matrix")
    validate_ref(
        rec["row_inventory"],
        expected_path="v03-fit-row-inventory.json",
        label="stage2_receipt.row_inventory",
    )
    validate_ref(rec["fits"], expected_path="v03-fit-bundle.json", label="stage2_receipt.fits")
    validate_ref(
        rec["stage1_receipt"],
        expected_path="v03-fit-stage1-receipt.json",
        label="stage2_receipt.stage1_receipt",
    )
    validate_ref(
        rec["environment_receipt"],
        expected_path="v03-fit-environment-receipt.json",
        label="stage2_receipt.environment_receipt",
    )
    if rec["epsilon"] != FORMAL_EPSILON_STR:
        raise CheckError("stage2_receipt.epsilon: must be '0.000001'")
    if rec["penalty"] != FORMAL_PENALTY_STR:
        raise CheckError("stage2_receipt.penalty: must be '1.0'")

    fams = _require_exact_keys(rec["families"], frozenset(EXPECTED_FAMILIES), label="stage2_receipt.families")
    all_pass = True
    for fam in EXPECTED_FAMILIES:
        fit_res = _require_exact_keys(
            fams[fam], frozenset({"class_a", "class_b"}), label=f"stage2_receipt.families.{fam}"
        )
        ares = _validate_a_result(
            fit_res["class_a"], family=fam, stage=2, label=f"stage2_receipt.families.{fam}.class_a"
        )
        bres = _validate_b_result(
            fit_res["class_b"], family=fam, label=f"stage2_receipt.families.{fam}.class_b"
        )
        if not (ares["pass"] and bres["pass"]):
            all_pass = False
    if rec["status"] != ("PASS" if all_pass else "FAIL"):
        raise CheckError("stage2_receipt.status: disagrees with family pass flags")
    return rec


# ---------------------------------------------------------------------------
# Retained low-level row/target primitives (not formal comparison entries)
# ---------------------------------------------------------------------------

def validate_entry_rows(rows: Any, *, family: Any, label: str) -> list[str]:
    """Standalone entry-level checks: family/source/device/split, sample_count == 30, launch_ns >= 0.0."""
    if type(family) is not str or family not in _get_fit_checker().ALLOWED_FAMILIES:
        return [f"{label}: invalid family"]
    if type(rows) is not list or len(rows) == 0:
        return [f"{label}: expected non-empty list"]

    errors: list[str] = []
    for idx, row in enumerate(rows):
        if len(errors) >= 20:
            break
        if type(row) is not dict:
            errors.append(f"{label}[{idx}]: expected dict")
            continue

        src = row.get("source")
        dev = row.get("device")
        spl = row.get("original_split")
        if type(src) is not str or src not in SOURCE_EXPECTED_META:
            errors.append(f"{label}[{idx}].source: unregistered or invalid source")
        else:
            exp_fam, exp_dev, exp_spl = SOURCE_EXPECTED_META[src]
            if exp_fam != family:
                errors.append(f"{label}[{idx}].source: source does not belong to family")
            if type(dev) is not str or dev != exp_dev:
                errors.append(f"{label}[{idx}].device: device mismatch for source")
            if type(spl) is not str or spl != exp_spl:
                errors.append(f"{label}[{idx}].original_split: split mismatch for source")

        sc = row.get("sample_count")
        if type(sc) is not int or sc != FORMAL_SAMPLE_COUNT:
            errors.append(f"{label}[{idx}].sample_count: expected int == {FORMAL_SAMPLE_COUNT}")

        tile = row.get("tile")
        if type(tile) is not dict:
            errors.append(f"{label}[{idx}].tile: expected dict")
        elif "launch_ns" not in tile:
            errors.append(f"{label}[{idx}].tile.launch_ns: missing field")
        else:
            launch = tile["launch_ns"]
            if type(launch) is not float or not math.isfinite(launch) or launch < 0.0:
                errors.append(f"{label}[{idx}].tile.launch_ns: expected finite float >= 0.0")
    return errors


def attach_stage2_targets(stage1_rows: Any, targets: Any) -> list[dict[str, Any]]:
    """Return a deep copy of stage1_rows with candidate targets attached by position (no coercion)."""
    if type(stage1_rows) is not list:
        raise CheckError("Stage 1 rows must be a list")
    if type(targets) is not list:
        raise CheckError("Candidate target array must be a list")
    if len(targets) != len(stage1_rows):
        raise CheckError(f"Candidate target length {len(targets)} != matrix row count {len(stage1_rows)}")
    out = copy.deepcopy(stage1_rows)
    for idx, (row, tval) in enumerate(zip(out, targets)):
        if type(row) is not dict:
            raise CheckError(f"Stage 1 row {idx} must be a dict")
        if "target" in row:
            raise CheckError(f"Stage 1 row {idx} unexpectedly already contains 'target'")
        if type(tval) is not float or not math.isfinite(tval) or tval < 0.0:
            raise CheckError(f"Candidate target[{idx}] must be a finite nonnegative float")
        row["target"] = tval
    return out


# ---------------------------------------------------------------------------
# Formal -I -S -B file entry, stdlib-only bootstrap & CLI (DECISIONS-17A/28)
# ---------------------------------------------------------------------------

EXIT_PASS = 0
EXIT_FAIL = 1
EXIT_ERROR = 2
EXIT_INTERRUPTED = 130

PUBLIC_ERR_INVALID_ARGS = "v03_check_fit: invalid arguments"
PUBLIC_ERR_CHECK_FAILED = "v03_check_fit: check failed"
PUBLIC_ERR_COMPARISON_FAIL = "v03_check_fit: comparison failed"

SUBCOMMAND_SPECS: dict[str, tuple[str, str]] = {
    "stage1": ("matrix", "v03-matrix-deployment.json"),
    "stage2": ("fit", "v03-fit-deployment.json"),
}


def parse_cli_args(argv: list[str]) -> tuple[str, str, str]:
    """Parse strict CLI arguments: ``<stage1|stage2> --deployment <fixed-deployment-path>``."""
    if type(argv) is not list or len(argv) != 3:
        raise CheckError("cli: expected <stage1|stage2> --deployment <path>")
    subcommand, flag, deployment_path = argv
    if type(subcommand) is not str or subcommand not in SUBCOMMAND_SPECS:
        raise CheckError("cli: unknown subcommand")
    if type(flag) is not str or flag != "--deployment":
        raise CheckError("cli: expected --deployment flag")
    stage, expected_filename = SUBCOMMAND_SPECS[subcommand]
    parts = validate_private_abs_path(deployment_path, label="cli.deployment")
    if parts[-1] != expected_filename:
        raise CheckError(f"cli.deployment: filename must be {expected_filename}")
    return subcommand, stage, deployment_path


def _resolve_running_checkout() -> str:
    """Derive and lexically validate checkout root from ``__file__``."""
    module_file = __file__
    validate_private_abs_path(module_file, label="bootstrap.module_file")
    suffix = f"/{CHECKER_ENTRY_REL_PATH}"
    if not module_file.endswith(suffix) or len(module_file) <= len(suffix):
        raise CheckError("bootstrap.module_file: must reside at <checkout>/validation/v03_check_fit.py")
    return module_file[:-len(suffix)]


def prepare_entry_sys_path() -> tuple[str, list[str]]:
    """Record -I -S -B default sys.path, append checkout last, then load pre-authorized checker module."""
    verify_isolated_startup_flags()
    verify_no_forbidden_preauth_modules()
    running_checkout = _resolve_running_checkout()
    default_sys_path = list(sys.path)
    verify_default_sys_path(default_sys_path)
    if running_checkout in default_sys_path:
        raise CheckError("import_paths.default_sys_path: must not contain checkout")
    sys.path.append(running_checkout)
    _get_fit_checker()
    return running_checkout, default_sys_path


def _run_stage_comparison(subcommand: str, ctx: dict[str, Any]) -> int:
    """Dispatch verified stage context to comparison logic (enabled in Stage 1/2 commits)."""
    raise CheckError(f"entry: {subcommand} comparison not yet enabled")


def main(argv: list[str] | None = None) -> int:
    """Formal CLI entry point for ``python -I -S -B <checkout>/validation/v03_check_fit.py``."""
    raw_argv = list(sys.argv[1:]) if argv is None else list(argv)
    try:
        subcommand, stage, deployment_path = parse_cli_args(raw_argv)
    except CheckError:
        sys.stderr.write(f"{PUBLIC_ERR_INVALID_ARGS}\n")
        return EXIT_ERROR

    ctx: dict[str, Any] | None = None
    try:
        _, default_sys_path = prepare_entry_sys_path()
        ctx = bootstrap_checker_context(
            stage=stage,
            deployment_path=deployment_path,
            default_sys_path=default_sys_path,
        )
        return _run_stage_comparison(subcommand, ctx)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        sys.stderr.write(f"{PUBLIC_ERR_CHECK_FAILED}\n")
        return EXIT_ERROR
    finally:
        if ctx is not None:
            for key in ("private_dir", "public_dir"):
                handle = ctx.get(key)
                if handle is not None:
                    handle.close()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(EXIT_INTERRUPTED) from None

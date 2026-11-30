#!/usr/bin/env python3
"""Independent stdlib-only foundation for v0.3 fit verification (SCHEMAS-v10 Part 1).

Strictly stdlib-only plus ``validation.v03_fit_checker`` (whose numerical rules
are never modified). Does NOT import ``v03_approvals``, ``v03_artifacts``,
``v03_plan``, ``numpy``, or any producer/solver/legacy-reader module.

Implemented in Part 1 (per SCHEMAS-v10 §§1, 2, 4, 5, 6, 10, 12):
  - Strict UTF-8 / JSON decoding, canonical JSON bytes, and binary64 round-trip
  - Lexical private-path and repo-relative path validation, no-follow fd I/O
  - Verified directory handles, ``.v03-root-id.json`` verification, and
    write-once canonical publication obeying the unified §12 failure semantics
  - Bootstrap checks (``-I -S -B``, forbidden pre-auth modules, ``/usr/bin/git``
    SHA-256 and PATH resolution, ``StandardLibrary``/``import_paths``, loaded
    module binding against tagged blobs)
  - Offline repository admission (exact ``.git/config`` bytes plus format-0
    extension/worktree/alternates/shallow/grafts/promisor/replace rejections)
  - Six-command offline strict Git reader with 64 MiB stdout / 64 KiB stderr
    caps, SHA-1 object verification, full-parent reachability graph,
    first-parent single-addition immutability, and K15 ``v0.2-final`` tag check
  - Common ``Identity``, three public authorizations, private deployment checks
  - Strict v10 Stage 1 and Stage 2 receipt schema validators

Formal Stage 1/2 comparison entry points and historical source R/K & R04/R05
checks are intentionally NOT exposed in Part 1.
"""

from __future__ import annotations

from collections import deque
import copy
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import secrets
import selectors
import stat
import subprocess
import sys
import sysconfig
from typing import Any

from validation import v03_fit_checker as checker


class CheckError(ValueError):
    """Structured checker validation, Git, or I/O error (no receipt written)."""


# ---------------------------------------------------------------------------
# Fixed v10 constants (no test-override hooks in production code)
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
    "prediction": "prediction_approved",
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
    "forecast": [
        "v03-forecast-run.json",
        "v03-ldmatrix-control.json",
        "v03-prediction-toolchain-receipt.json",
        "v03-predictions.json",
        "v03-sensitivity.json",
    ],
    "geometry": [
        "v03-geometry-run.json",
        "v03-near-l2-geometry.json",
    ],
}

ROOT_ID_FILENAME = ".v03-root-id.json"
ROOT_ID_SCHEMA = "v03-root-id-v1"
ALLOWED_ROOT_PURPOSES = frozenset({"public_output", "private_evidence"})

EXPECTED_FAMILIES = ("gemm", "attention")
FAMILY_ROW_COUNTS: dict[str, int] = {"gemm": 3612, "attention": 1128}
FAMILY_FEATURE_WIDTH: dict[str, int] = {"gemm": 13, "attention": 14}
FORMAL_SAMPLE_COUNT = 30
FORMAL_EPSILON_STR = "0.000001"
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
            checker.verify_json_float_roundtrip(obj)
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
            os.close(dir_fd)


def _read_regular_at(dir_fd: int, filename: str, *, role: str) -> tuple[bytes, str]:
    """Read a regular non-symlink file directly inside an opened dir_fd."""
    _validate_path_component(filename, label=role)
    file_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    try:
        fd = os.open(filename, file_flags, dir_fd=dir_fd)
    except OSError as exc:
        raise CheckError(f"{role}: cannot open regular file without following symlinks") from exc

    try:
        st = os.fstat(fd)
    except OSError as exc:
        os.close(fd)
        raise CheckError(f"{role}: cannot inspect opened file") from exc
    if not stat.S_ISREG(st.st_mode):
        os.close(fd)
        raise CheckError(f"{role}: path is not a regular file")

    try:
        with os.fdopen(fd, "rb") as stream:
            raw = stream.read()
    except OSError as exc:
        raise CheckError(f"{role}: failed reading regular file") from exc

    return raw, hashlib.sha256(raw).hexdigest()


def read_regular_bytes(path: str | Path, *, role: str = "input") -> tuple[bytes, str]:
    """Read raw bytes and SHA-256 from a canonical absolute regular, non-symlink file."""
    raw_str = os.fspath(path) if isinstance(path, Path) else path
    parts = validate_private_abs_path(raw_str, label=role)
    dir_fd, _ = _open_dir_nofollow_parts(parts[:-1])
    try:
        return _read_regular_at(dir_fd, parts[-1], role=role)
    finally:
        os.close(dir_fd)


def read_strict_json_file(
    path: str | Path,
    *,
    role: str = "input",
    expected_sha256: str | None = None,
    require_canonical: bool = True,
) -> tuple[Any, str, bytes]:
    """Read and strictly validate a JSON file from a single no-follow fd."""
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
            os.close(recheck_fd)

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
            os.close(fd)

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
        checker.verify_json_float_roundtrip(payload)
    except (ValueError, RecursionError) as exc:
        raise CheckError(f"{role}: payload failed float round-trip check") from exc
    digest = hashlib.sha256(raw).hexdigest()

    # Recheck directory identity and root-id before publication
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
            os.link(tmp_name, filename, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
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
# §5 & §10 Bootstrap, Git pin, StandardLibrary, import_paths & loaded modules
# ---------------------------------------------------------------------------

def _has_site_or_dist_packages(parts: tuple[str, ...]) -> bool:
    return any(comp in ("site-packages", "dist-packages") for comp in parts)


def verify_isolated_startup_flags() -> None:
    """Verify interpreter was started with -I -S -B per §10."""
    if not (sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode):
        raise CheckError("Interpreter must be started with -I -S -B")


def verify_no_forbidden_preauth_modules() -> None:
    """Verify no producer/numerical/third-party modules are loaded before authorization."""
    for name in sys.modules:
        if type(name) is not str:
            continue
        top = name.split(".", 1)[0]
        if name in FORBIDDEN_PREAUTH_MODULES or top in FORBIDDEN_PREAUTH_MODULES:
            raise CheckError(f"Forbidden pre-authorization module loaded: {name}")


def _resolve_git_in_path(path_env: str) -> str | None:
    if type(path_env) is not str or not path_env:
        raise CheckError("git_pin: fixed PATH must be a non-empty string")
    for entry in path_env.split(":"):
        if not entry:
            raise CheckError("git_pin: empty entry in fixed PATH rejected")
        dir_parts = validate_private_abs_path(entry, label="git_pin.PATH")
        try:
            dir_fd, _ = _open_dir_nofollow_parts(dir_parts)
        except CheckError:
            continue
        try:
            try:
                st = os.stat("git", dir_fd=dir_fd, follow_symlinks=False)
            except OSError:
                continue
            if stat.S_ISREG(st.st_mode) and bool(st.st_mode & 0o111):
                return f"{entry}/git"
        finally:
            os.close(dir_fd)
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


def _mapped_libm_paths() -> set[str]:
    """Return unique mapped libm.so* file paths from /proc/self/maps."""
    try:
        raw = Path("/proc/self/maps").read_text(encoding="utf-8")
    except OSError as exc:
        raise CheckError("checker_env: cannot read /proc/self/maps for libm observation") from exc
    paths: set[str] = set()
    for line in raw.splitlines():
        parts = line.split()
        if len(parts) < 6:
            continue
        mapped = parts[5]
        if mapped.startswith("/") and os.path.basename(mapped).startswith("libm.so"):
            paths.add(mapped)
    return paths


def observe_and_verify_checker_environment(
    env_expectation: Any,
    deployment: dict[str, Any],
) -> dict[str, Any]:
    """Observe and verify checker-applicable CPython, libm, and x86_64 pins per §8.

    Does NOT load NumPy or OpenBLAS and does NOT require producer-only fields
    such as OPENBLAS_NUM_THREADS or OMP_NUM_THREADS.
    """
    if type(env_expectation) is not dict:
        raise CheckError("checker_env: environment expectation must be a JSON object")
    py_exp = _require_exact_keys(
        env_expectation.get("python"),
        frozenset({"implementation", "version", "executable_sha256"}),
        label="checker_env.python",
    )
    if py_exp["implementation"] != "cpython":
        raise CheckError("checker_env.python.implementation: must be 'cpython'")
    if type(py_exp["version"]) is not str or not py_exp["version"]:
        raise CheckError("checker_env.python.version: expected non-empty str")
    if not is_sha256_hex(py_exp["executable_sha256"]):
        raise CheckError("checker_env.python.executable_sha256: invalid sha256")

    libs_exp = env_expectation.get("libraries")
    if type(libs_exp) is not dict or "libm" not in libs_exp or not is_sha256_hex(libs_exp["libm"]):
        raise CheckError("checker_env.libraries.libm: invalid sha256")
    expected_libm_sha = libs_exp["libm"]

    dep_rt = deployment["runtime"]
    dep_interp = dep_rt["interpreter"]
    dep_libs = dep_rt["libraries"]
    if "libm" not in dep_libs:
        raise CheckError("checker_env: deployment runtime.libraries missing libm")
    dep_libm = dep_libs["libm"]

    # 1. Architecture
    arch = platform.machine()
    if arch != "x86_64":
        raise CheckError("checker_env: architecture must be x86_64")

    # 2. Actual running interpreter path, implementation, version, and real-file SHA-256
    actual_exe = sys.executable
    validate_private_abs_path(actual_exe, label="checker_env.python.path")
    if actual_exe != dep_interp:
        raise CheckError("checker_env.python.path: running interpreter disagrees with deployment")
    if sys.implementation.name != "cpython":
        raise CheckError("checker_env.python.implementation: running interpreter is not cpython")
    actual_ver = platform.python_version()
    if actual_ver != py_exp["version"]:
        raise CheckError("checker_env.python.version: running version disagrees with expectation")
    _, actual_py_sha = read_regular_bytes(actual_exe, role="checker_env.python")
    if actual_py_sha != py_exp["executable_sha256"]:
        raise CheckError("checker_env.python.sha256: running interpreter SHA-256 mismatch")

    # 3. Actual mapped libm path and real-file SHA-256
    validate_private_abs_path(dep_libm, label="checker_env.libm.path")
    mapped_libm = _mapped_libm_paths()
    if mapped_libm != {dep_libm}:
        raise CheckError("checker_env.libm: mapped libm path disagrees with approved deployment")
    _, actual_libm_sha = read_regular_bytes(dep_libm, role="checker_env.libm")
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


def verify_standard_library(declared: Any) -> list[str]:
    """Verify StandardLibrary roots for canonical real directories, order, and equality."""
    obj = _require_exact_keys(declared, frozenset({"roots"}), label="standard_library")
    roots = obj["roots"]
    if type(roots) is not list or not roots:
        raise CheckError("standard_library.roots: expected non-empty list")

    seen: set[str] = set()
    for root in roots:
        parts = validate_private_abs_path(root, label="standard_library.roots")
        if root in seen:
            raise CheckError("standard_library.roots: duplicate entry rejected")
        seen.add(root)
        if _has_site_or_dist_packages(parts):
            raise CheckError("standard_library.roots: site-packages/dist-packages rejected")
        dir_fd, _ = _open_dir_nofollow_parts(parts)
        os.close(dir_fd)

    actual = derive_actual_stdlib_roots()
    if type(actual) is not list or not actual:
        raise CheckError("standard_library: observed roots must be a non-empty list")
    for root in actual:
        parts = validate_private_abs_path(root, label="standard_library.observed")
        if _has_site_or_dist_packages(parts):
            raise CheckError("standard_library.observed: site-packages/dist-packages rejected")
        dir_fd, _ = _open_dir_nofollow_parts(parts)
        os.close(dir_fd)

    if roots != actual:
        raise CheckError("standard_library.roots: mismatch with observed interpreter stdlib roots")
    return list(roots)


def verify_import_paths(declared_import_paths: Any) -> list[str]:
    """Verify sys.path item-by-item against approved import_paths per §5."""
    if type(declared_import_paths) is not list or not declared_import_paths:
        raise CheckError("import_paths: expected non-empty list")
    for item in declared_import_paths:
        parts = validate_private_abs_path(item, label="import_paths")
        leaf = parts[-1]
        if PYTHON_ZIP_RE.fullmatch(leaf) is not None:
            # Conventional absent pythonXY.zip permitted ONLY when absent
            parent_fd, _ = _open_dir_nofollow_parts(parts[:-1])
            try:
                try:
                    os.lstat(leaf, dir_fd=parent_fd)
                except FileNotFoundError:
                    pass
                else:
                    raise CheckError("import_paths: pythonXY.zip entry must not exist")
            finally:
                os.close(parent_fd)
        else:
            dir_fd, _ = _open_dir_nofollow_parts(parts)
            os.close(dir_fd)

    if list(sys.path) != declared_import_paths:
        raise CheckError("import_paths: actual sys.path disagrees with approved import_paths")
    return list(declared_import_paths)


def verify_loaded_checker_modules(
    *,
    checkout: str,
    comparison_code_sha256: dict[str, str],
    tag_blobs_by_path: dict[str, bytes],
) -> dict[str, str]:
    """Verify loaded local repository modules belong to checkout and match tagged blobs."""
    checkout_parts = validate_private_abs_path(checkout, label="checkout")
    prefix = checkout + "/"

    verified_paths: dict[str, str] = {}
    for mod_name, mod in list(sys.modules.items()):
        if mod is None:
            continue
        mod_file = getattr(mod, "__file__", None)
        if type(mod_file) is not str or not mod_file:
            continue
        if mod_name == "__main__" or mod_file.startswith(prefix) or mod_name == "validation" or mod_name.startswith("validation."):
            if not mod_file.startswith(prefix):
                raise CheckError(f"Loaded local module outside approved checkout: {mod_name}")
            rel = mod_file[len(prefix):]
            validate_repo_relative_path(rel, label="loaded_module")
            if rel not in comparison_code_sha256:
                raise CheckError(f"Loaded local module not in approved comparison_code_sha256: {rel}")
            raw, actual_sha = read_regular_bytes(mod_file, role="loaded_module")
            if actual_sha != comparison_code_sha256[rel]:
                raise CheckError(f"Loaded module SHA-256 mismatch for {rel}")
            if rel not in tag_blobs_by_path or tag_blobs_by_path[rel] != raw:
                raise CheckError(f"Loaded module bytes differ from tagged Git blob for {rel}")
            verified_paths[rel] = actual_sha

    for req_path in CHECKER_REQUIRED_CODE_PATHS:
        if req_path not in comparison_code_sha256:
            raise CheckError(f"comparison_code_sha256 missing required checker root: {req_path}")
    # Also ensure checkout_parts is still a real directory
    fd, _ = _open_dir_nofollow_parts(checkout_parts)
    os.close(fd)
    return verified_paths


# ---------------------------------------------------------------------------
# §10 Repository admission & strict 6-command offline Git reader
# ---------------------------------------------------------------------------

def _check_no_entry(dir_fd: int, name: str, *, label: str) -> None:
    try:
        os.lstat(name, dir_fd=dir_fd)
    except FileNotFoundError:
        return
    except OSError as exc:
        raise CheckError(f"{label}: failed inspecting forbidden repository entry") from exc
    raise CheckError(f"{label}: forbidden repository feature present")


def _scan_dir_for_promisor(dir_fd: int, *, depth: int = 0) -> None:
    if depth > 16:
        raise CheckError("repo_admission: objects directory depth exceeded")
    try:
        names = os.listdir(dir_fd)
    except OSError as exc:
        raise CheckError("repo_admission: cannot list objects directory") from exc
    for name in names:
        try:
            st = os.lstat(name, dir_fd=dir_fd)
        except OSError as exc:
            raise CheckError("repo_admission: cannot stat objects entry") from exc
        if stat.S_ISLNK(st.st_mode):
            raise CheckError("repo_admission: symlink inside .git/objects rejected")
        if name.endswith(".promisor"):
            raise CheckError("repo_admission: promisor file rejected")
        if stat.S_ISDIR(st.st_mode):
            sub_fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=dir_fd)
            try:
                _scan_dir_for_promisor(sub_fd, depth=depth + 1)
            finally:
                os.close(sub_fd)


def admit_repository(checkout: str) -> None:
    """Admit .git directory, exact .git/config bytes, and reject disallowed features before Git."""
    parts = validate_private_abs_path(checkout, label="checkout")
    checkout_fd, _ = _open_dir_nofollow_parts(parts)
    try:
        try:
            git_fd = os.open(".git", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=checkout_fd)
        except OSError as exc:
            raise CheckError("repo_admission: .git must be a real non-symlink directory") from exc
    finally:
        os.close(checkout_fd)

    try:
        # 1. Exact byte equality for .git/config
        cfg_bytes, _ = _read_regular_at(git_fd, "config", role="repo_admission.config")
        if cfg_bytes != FORMAL_GIT_CONFIG_BYTES:
            raise CheckError("repo_admission: .git/config does not match exact required bytes")

        # 2. Separate format-0 / disallowed repository feature checks
        _check_no_entry(git_fd, "config.worktree", label="repo_admission.config.worktree")
        _check_no_entry(git_fd, "shallow", label="repo_admission.shallow")

        # info/grafts
        try:
            info_fd = os.open("info", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=git_fd)
        except FileNotFoundError:
            info_fd = -1
        except OSError as exc:
            raise CheckError("repo_admission: invalid .git/info directory") from exc
        if info_fd >= 0:
            try:
                _check_no_entry(info_fd, "grafts", label="repo_admission.grafts")
            finally:
                os.close(info_fd)

        # objects/info/alternates, objects/info/http-alternates, and *.promisor
        try:
            obj_fd = os.open("objects", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=git_fd)
        except OSError as exc:
            raise CheckError("repo_admission: invalid .git/objects directory") from exc
        try:
            try:
                obj_info_fd = os.open("info", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=obj_fd)
            except FileNotFoundError:
                obj_info_fd = -1
            except OSError as exc:
                raise CheckError("repo_admission: invalid .git/objects/info") from exc
            if obj_info_fd >= 0:
                try:
                    _check_no_entry(obj_info_fd, "alternates", label="repo_admission.alternates")
                    _check_no_entry(obj_info_fd, "http-alternates", label="repo_admission.http-alternates")
                finally:
                    os.close(obj_info_fd)
            _scan_dir_for_promisor(obj_fd)
        finally:
            os.close(obj_fd)

        # refs/replace (loose)
        try:
            refs_fd = os.open("refs", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=git_fd)
        except OSError as exc:
            raise CheckError("repo_admission: invalid .git/refs directory") from exc
        try:
            _check_no_entry(refs_fd, "replace", label="repo_admission.refs.replace")
        finally:
            os.close(refs_fd)

        # refs/replace (packed-refs)
        try:
            st_packed = os.lstat("packed-refs", dir_fd=git_fd)
        except FileNotFoundError:
            st_packed = None
        except OSError as exc:
            raise CheckError("repo_admission: cannot inspect packed-refs") from exc
        if st_packed is not None:
            if not stat.S_ISREG(st_packed.st_mode):
                raise CheckError("repo_admission: packed-refs must be a regular file")
            packed_bytes, _ = _read_regular_at(git_fd, "packed-refs", role="repo_admission.packed-refs")
            for line in packed_bytes.splitlines():
                if line.startswith(b"#") or line.startswith(b"^") or not line:
                    continue
                parts_line = line.split(b" ", 1)
                if len(parts_line) == 2 and parts_line[1].startswith(b"refs/replace/"):
                    raise CheckError("repo_admission: refs/replace found in packed-refs")
    finally:
        os.close(git_fd)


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


def _run_capped_git(checkout: str, git_args: list[str]) -> bytes:
    """Run one allowed offline Git command with strict env and 64 MiB / 64 KiB I/O caps."""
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
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=_strict_git_env(),
        close_fds=True,
    )
    assert proc.stdout is not None and proc.stderr is not None

    sel = selectors.DefaultSelector()
    sel.register(proc.stdout, selectors.EVENT_READ, data="stdout")
    sel.register(proc.stderr, selectors.EVENT_READ, data="stderr")

    out_chunks: list[bytes] = []
    out_total = 0
    err_total = 0
    rc: int | None = None
    try:
        while sel.get_map():
            for key, _ in sel.select():
                chunk = os.read(key.fd, 65536)
                if not chunk:
                    sel.unregister(key.fileobj)
                    continue
                if key.data == "stdout":
                    out_total += len(chunk)
                    if out_total > GIT_STDOUT_LIMIT:
                        raise CheckError("Git stdout exceeded 64 MiB limit")
                    out_chunks.append(chunk)
                else:
                    err_total += len(chunk)
                    if err_total > GIT_STDERR_LIMIT:
                        raise CheckError("Git stderr exceeded 64 KiB limit")
        rc = proc.wait()
    finally:
        sel.close()
        if rc is None and proc.poll() is None:
            proc.kill()
            proc.wait()
        proc.stdout.close()
        proc.stderr.close()

    if rc != 0:
        raise CheckError(f"Git command failed with exit status {rc}")
    return b"".join(out_chunks)


class _CatFileBatch:
    """Single persistent ``git cat-file --batch`` process with cumulative I/O caps and SHA-1 check."""

    def __init__(self, checkout: str) -> None:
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
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=_strict_git_env(),
            close_fds=True,
        )
        self._stdout_total = 0
        self._stderr_total = 0
        self._cache: dict[str, tuple[str, bytes]] = {}
        self._closed = False

    def _check_stderr_nonblocking(self) -> None:
        assert self._proc.stderr is not None
        sel = selectors.DefaultSelector()
        try:
            sel.register(self._proc.stderr, selectors.EVENT_READ)
            while sel.select(timeout=0):
                chunk = os.read(self._proc.stderr.fileno(), 4096)
                if not chunk:
                    break
                self._stderr_total += len(chunk)
                if self._stderr_total > GIT_STDERR_LIMIT:
                    self._abort()
                    raise CheckError("Git cat-file stderr exceeded 64 KiB limit")
        finally:
            sel.close()

    def _read_exact(self, n: int) -> bytes:
        assert self._proc.stdout is not None
        if self._stdout_total + n > GIT_STDOUT_LIMIT:
            self._abort()
            raise CheckError("Git cat-file cumulative stdout exceeded 64 MiB limit")
        buf = bytearray()
        while len(buf) < n:
            chunk = self._proc.stdout.read(n - len(buf))
            if not chunk:
                self._abort()
                raise CheckError("Truncated output from git cat-file --batch")
            self._stdout_total += len(chunk)
            if self._stdout_total > GIT_STDOUT_LIMIT:
                self._abort()
                raise CheckError("Git cat-file cumulative stdout exceeded 64 MiB limit")
            buf.extend(chunk)
        return bytes(buf)

    def _readline_capped(self) -> bytes:
        assert self._proc.stdout is not None
        remaining = GIT_STDOUT_LIMIT - self._stdout_total
        if remaining <= 0:
            self._abort()
            raise CheckError("Git cat-file cumulative stdout exceeded 64 MiB limit")
        line = self._proc.stdout.readline(min(remaining + 1, 4096))
        if not line or not line.endswith(b"\n"):
            self._abort()
            raise CheckError("Invalid or truncated header from git cat-file --batch")
        self._stdout_total += len(line)
        if self._stdout_total > GIT_STDOUT_LIMIT:
            self._abort()
            raise CheckError("Git cat-file cumulative stdout exceeded 64 MiB limit")
        return line

    def read_object(self, oid: str, *, expected_type: str | None = None) -> tuple[str, bytes]:
        if not is_commit_hex(oid):
            raise CheckError("cat-file request requires validated 40 lowercase hex OID")
        if oid in self._cache:
            obj_type, payload = self._cache[oid]
            if expected_type is not None and obj_type != expected_type:
                raise CheckError(f"Unexpected Git object type (expected {expected_type})")
            return obj_type, payload

        if self._closed or self._proc.stdin is None or self._proc.stdout is None:
            raise CheckError("cat-file --batch process is closed")

        self._check_stderr_nonblocking()
        try:
            self._proc.stdin.write(oid.encode("ascii") + b"\n")
            self._proc.stdin.flush()
        except OSError as exc:
            self._abort()
            raise CheckError("Failed writing request to git cat-file --batch") from exc

        header = self._readline_capped()
        parts = header[:-1].split(b" ")
        if len(parts) != 3:
            self._abort()
            raise CheckError("Missing or malformed Git object in cat-file --batch")
        resp_oid = parts[0].decode("ascii", errors="strict")
        obj_type = parts[1].decode("ascii", errors="strict")
        if resp_oid != oid or obj_type not in ("blob", "tree", "commit", "tag"):
            self._abort()
            raise CheckError("Mismatched OID or unknown object type from cat-file --batch")
        try:
            size = int(parts[2].decode("ascii", errors="strict"))
        except ValueError as exc:
            self._abort()
            raise CheckError("Invalid object size from cat-file --batch") from exc
        if size < 0:
            self._abort()
            raise CheckError("Negative object size from cat-file --batch")

        payload = self._read_exact(size)
        trailer = self._read_exact(1)
        if trailer != b"\n":
            self._abort()
            raise CheckError("Missing trailing LF after Git object payload")

        self._check_stderr_nonblocking()

        # Recompute Git SHA-1 over "<type> <size>\0<payload>"
        git_header = f"{obj_type} {size}\0".encode("ascii")
        actual_oid = hashlib.sha1(git_header + payload).hexdigest()
        if actual_oid != oid:
            self._abort()
            raise CheckError("Git object SHA-1 verification failed")

        self._cache[oid] = (obj_type, payload)
        if expected_type is not None and obj_type != expected_type:
            raise CheckError(f"Unexpected Git object type (expected {expected_type})")
        return obj_type, payload

    def _abort(self) -> None:
        if not self._closed:
            self._closed = True
            self._proc.kill()
            self._proc.wait()
            for pipe in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
                if pipe is not None:
                    pipe.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        assert self._proc.stdin is not None and self._proc.stdout is not None and self._proc.stderr is not None
        try:
            self._proc.stdin.close()
        except OSError:
            pass
        # Drain remaining stderr under cap
        while True:
            chunk = self._proc.stderr.read(4096)
            if not chunk:
                break
            self._stderr_total += len(chunk)
            if self._stderr_total > GIT_STDERR_LIMIT:
                self._proc.kill()
                self._proc.wait()
                self._proc.stdout.close()
                self._proc.stderr.close()
                raise CheckError("Git cat-file stderr exceeded 64 KiB limit")
        rc = self._proc.wait()
        self._proc.stdout.close()
        self._proc.stderr.close()
        if rc != 0:
            raise CheckError(f"git cat-file --batch exited with status {rc}")

    def __enter__(self) -> _CatFileBatch:
        return self

    def __exit__(self, _exc_type: Any, _exc_val: Any, _exc_tb: Any) -> None:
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
            cand = line[5:].decode("ascii", errors="strict")
            if not is_commit_hex(cand):
                raise CheckError("Invalid tree OID in commit object")
            tree_oid = cand
        elif line.startswith(b"parent "):
            cand = line[7:].decode("ascii", errors="strict")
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
            target_oid = line[7:].decode("ascii", errors="strict")
        elif line.startswith(b"type "):
            target_type = line[5:].decode("ascii", errors="strict")
        elif line.startswith(b"tag "):
            tag_name = line[4:].decode("utf-8", errors="strict")
    if target_oid is None or not is_commit_hex(target_oid) or not target_type or not tag_name:
        raise CheckError("Malformed annotated tag object")
    return target_oid, target_type, tag_name


def _parse_tree_entries(payload: bytes) -> dict[str, tuple[str, str]]:
    """Parse raw Git tree payload into {name: (mode_str, oid_hex)}."""
    entries: dict[str, tuple[str, str]] = {}
    i = 0
    n = len(payload)
    while i < n:
        sp = payload.find(b" ", i)
        if sp < 0:
            raise CheckError("Malformed Git tree entry (missing space)")
        mode = payload[i:sp].decode("ascii", errors="strict")
        nul = payload.find(b"\0", sp + 1)
        if nul < 0 or nul + 21 > n:
            raise CheckError("Malformed Git tree entry (truncated)")
        name = payload[sp + 1:nul].decode("utf-8", errors="strict")
        oid = payload[nul + 1:nul + 21].hex()
        if name in entries:
            raise CheckError("Duplicate entry name in Git tree")
        entries[name] = (mode, oid)
        i = nul + 21
    return entries


class StrictOfflineGitReader:
    """Offline 6-command strict Git reader per SCHEMAS-v10 §10 (never invokes ls-remote)."""

    def __init__(self, checkout: str, *, git_pin: dict[str, str]) -> None:
        validate_private_abs_path(checkout, label="checkout")
        verify_git_pin(git_pin)
        admit_repository(checkout)

        self._checkout = checkout
        self._batch = _CatFileBatch(checkout)
        self._tree_cache: dict[str, dict[str, tuple[str, str]]] = {}

        initialized = False
        try:
            # Command 1: rev-parse --is-shallow-repository
            shallow = _run_capped_git(checkout, ["rev-parse", "--is-shallow-repository"])
            if shallow != b"false\n":
                raise CheckError("Shallow repository rejected")

            # Command 2: rev-parse --verify refs/remotes/origin/main (offline local pin)
            self._main_pin = self._rev_parse_ref(LOCAL_MAIN_PIN_REF)

            # Command 3: rev-parse HEAD
            head_out = _run_capped_git(checkout, ["rev-parse", "HEAD"])
            head_hex = head_out.decode("ascii", errors="strict").rstrip("\n")
            if head_out != head_hex.encode("ascii") + b"\n" or not is_commit_hex(head_hex):
                raise CheckError("Invalid HEAD revision")
            self._head_commit = head_hex

            # Command 4: status --porcelain=v1 -z --untracked-files=all --ignored=matching
            status_out = _run_capped_git(
                checkout,
                ["status", "--porcelain=v1", "-z", "--untracked-files=all", "--ignored=matching"],
            )
            if status_out != b"":
                raise CheckError("Working tree is not clean (modified, untracked, or ignored files present)")

            # Command 5: rev-list --first-parent <pinned_main>
            rev_out = _run_capped_git(checkout, ["rev-list", "--first-parent", self._main_pin])
            chain = [line.decode("ascii", errors="strict") for line in rev_out.splitlines()]
            if not chain or chain[0] != self._main_pin:
                raise CheckError("First-parent history does not start at pinned main")
            for cid in chain:
                if not is_commit_hex(cid):
                    raise CheckError("Invalid commit ID in first-parent history")
            self._first_parent_chain = tuple(chain)
            self._first_parent_index = {cid: idx for idx, cid in enumerate(chain)}

            # Command 6 (cat-file --batch): build full reachable parent graph & verify first-parent chain
            self._commits: dict[str, tuple[str, tuple[str, ...]]] = {}
            self._load_full_reachable_graph(self._main_pin)
            self._verify_first_parent_chain()
            initialized = True
        finally:
            if not initialized:
                self.close()

    @property
    def checkout(self) -> str:
        return self._checkout

    @property
    def main_pin(self) -> str:
        return self._main_pin

    @property
    def head_commit(self) -> str:
        return self._head_commit

    @property
    def first_parent_chain(self) -> tuple[str, ...]:
        return self._first_parent_chain

    def _rev_parse_ref(self, ref_name: str) -> str:
        if ref_name not in (LOCAL_MAIN_PIN_REF, V03_TAG_REF, K15_V02_TAG_REF):
            raise CheckError("Disallowed ref for rev-parse --verify")
        out = _run_capped_git(self._checkout, ["rev-parse", "--verify", ref_name])
        hex_id = out.decode("ascii", errors="strict").rstrip("\n")
        if out != hex_id.encode("ascii") + b"\n" or not is_commit_hex(hex_id):
            raise CheckError("Invalid object ID returned by rev-parse --verify")
        return hex_id

    def _load_full_reachable_graph(self, start_commit: str) -> None:
        queue: deque[str] = deque([start_commit])
        while queue:
            cid = queue.popleft()
            if cid in self._commits:
                continue
            _, payload = self._batch.read_object(cid, expected_type="commit")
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
        ref_oid = self._rev_parse_ref(V03_TAG_REF)
        obj_type, payload = self._batch.read_object(ref_oid)
        if obj_type == "tag":
            target_oid, target_type, _ = _parse_tag_object(payload)
            if target_type != "commit":
                raise CheckError("v0.3 tag object does not point to a commit")
            commit_oid = target_oid
        elif obj_type == "commit":
            commit_oid = ref_oid
        else:
            raise CheckError("v0.3 tag ref must resolve to a tag or commit")
        if commit_oid not in self._commits:
            raise CheckError("v0.3 tag commit is not reachable from pinned main")
        if self._head_commit != commit_oid:
            raise CheckError("HEAD must equal the v0.3 tag commit")
        return ref_oid, commit_oid

    def verify_k15_v02_tag_ref(self) -> tuple[str, str]:
        """Verify K15 fixed refs/tags/v0.2-final annotated tag and ancestry in main graph."""
        ref_oid = self._rev_parse_ref(K15_V02_TAG_REF)
        if ref_oid != K15_V02_TAG_OBJECT:
            raise CheckError("K15: refs/tags/v0.2-final does not resolve to pinned annotated tag object")
        _, payload = self._batch.read_object(ref_oid, expected_type="tag")
        target_oid, target_type, _ = _parse_tag_object(payload)
        if target_type != "commit" or target_oid != K15_V02_TAG_COMMIT:
            raise CheckError("K15: v0.2-final tag object does not point to pinned commit")
        if target_oid not in self._commits:
            raise CheckError("K15: v0.2-final commit is not reachable from pinned main")
        return ref_oid, target_oid

    def is_ancestor(self, ancestor: str, descendant: str, *, strict: bool = False) -> bool:
        """Check ancestry via reachability on the verified full-parent commit graph."""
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
        if commit_oid not in self._first_parent_index:
            raise CheckError("Commit is not on the first-parent main chain")
        return self._first_parent_index[commit_oid]

    def _get_tree(self, tree_oid: str) -> dict[str, tuple[str, str]]:
        cached = self._tree_cache.get(tree_oid)
        if cached is not None:
            return cached
        _, payload = self._batch.read_object(tree_oid, expected_type="tree")
        parsed = _parse_tree_entries(payload)
        self._tree_cache[tree_oid] = parsed
        return parsed

    def tree_entry_at_commit(self, commit_oid: str, rel_path: str) -> tuple[str, str] | None:
        """Return (mode, oid) for exact repo-relative path at commit, or None if absent."""
        parts = validate_repo_relative_path(rel_path, label="git_path")
        if commit_oid not in self._commits:
            raise CheckError("Commit not present in verified reachable graph")
        tree_oid, _ = self._commits[commit_oid]
        cur_tree = tree_oid
        for idx, comp in enumerate(parts):
            entries = self._get_tree(cur_tree)
            item = entries.get(comp)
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
        entry = self.tree_entry_at_commit(commit_oid, rel_path)
        if entry is None:
            raise CheckError(f"Path absent at commit: {rel_path}")
        mode, oid = entry
        if mode not in ("100644", "100755"):
            raise CheckError(f"Path is not a regular file at commit: {rel_path}")
        _, payload = self._batch.read_object(oid, expected_type="blob")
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
        validate_repo_relative_path(rel_path, label="immutable_path")
        # Walk from oldest (root) to newest (main_pin) along first-parent chain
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
        _, payload = self._batch.read_object(blob_oid, expected_type="blob")
        return intro_commit, payload, hashlib.sha256(payload).hexdigest()

    def close(self) -> None:
        self._batch.close()

    def __enter__(self) -> StrictOfflineGitReader:
        return self

    def __exit__(self, _exc_type: Any, _exc_val: Any, _exc_tb: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# §2, §4, §5 Identity, three public authorizations, and private deployments
# ---------------------------------------------------------------------------

def validate_ref(obj: Any, *, expected_path: str | None = None, label: str = "ref") -> dict[str, str]:
    rec = _require_exact_keys(obj, frozenset({"path", "sha256"}), label=label)
    path = rec["path"]
    if type(path) is not str or not path:
        raise CheckError(f"{label}.path: expected non-empty str")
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
    if type(path) is not str or not path:
        raise CheckError(f"{label}.path: expected non-empty str")
    if expected_path is not None and path != expected_path:
        raise CheckError(f"{label}.path: expected {expected_path}")
    if not is_commit_hex(rec["commit"]):
        raise CheckError(f"{label}.commit: invalid commit")
    if not is_sha256_hex(rec["sha256"]):
        raise CheckError(f"{label}.sha256: invalid sha256")
    return {"path": path, "commit": rec["commit"], "sha256": rec["sha256"]}


def validate_code_sha_map(obj: Any, *, label: str) -> dict[str, str]:
    if type(obj) is not dict or not obj:
        raise CheckError(f"{label}: expected non-empty path-to-sha map")
    out: dict[str, str] = {}
    for k, v in obj.items():
        validate_repo_relative_path(k, label=f"{label}.key")
        if not is_sha256_hex(v):
            raise CheckError(f"{label}: invalid sha256 value")
        out[k] = v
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
    elif stage == "prediction":
        extra = {
            "outputs",
            "release_sha256",
            "score_approval_sha256",
            "fit_run",
            "fits",
            "stage2_receipt",
            "toolchain_expectation_sha256",
            "deployments",
        }
    else:
        raise CheckError("Unknown authorization stage")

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
        fit_map = validate_code_sha_map(rec["fit_code_sha256"], label="auth.matrix.fit_code_sha256")
        cmp_map = validate_code_sha_map(
            rec["comparison_code_sha256"], label="auth.matrix.comparison_code_sha256"
        )
        for req_path in CHECKER_REQUIRED_CODE_PATHS:
            if req_path not in cmp_map:
                raise CheckError(f"auth.matrix.comparison_code_sha256: missing {req_path}")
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
    elif stage == "prediction":
        outputs = _require_exact_keys(
            rec["outputs"], frozenset({"forecast", "geometry"}), label="auth.prediction.outputs"
        )
        if outputs["forecast"] != STAGE_OUTPUT_NAMES["forecast"]:
            raise CheckError("auth.prediction.outputs.forecast: mismatch")
        if outputs["geometry"] != STAGE_OUTPUT_NAMES["geometry"]:
            raise CheckError("auth.prediction.outputs.geometry: mismatch")
        for key in ("release_sha256", "score_approval_sha256", "toolchain_expectation_sha256"):
            if not is_sha256_hex(rec[key]):
                raise CheckError(f"auth.prediction.{key}: invalid sha256")
        validate_ref(rec["fit_run"], expected_path="v03-fit-run.json", label="auth.prediction.fit_run")
        validate_ref(rec["fits"], expected_path="v03-fit-bundle.json", label="auth.prediction.fits")
        validate_ref(
            rec["stage2_receipt"],
            expected_path="v03-fit-stage2-receipt.json",
            label="auth.prediction.stage2_receipt",
        )
        deps = _require_exact_keys(
            rec["deployments"],
            frozenset({"forecast", "geometry"}),
            label="auth.prediction.deployments",
        )
        if not is_sha256_hex(deps["forecast"]) or not is_sha256_hex(deps["geometry"]):
            raise CheckError("auth.prediction.deployments: invalid sha256")

    return rec


def load_verified_authorizations(
    git_reader: StrictOfflineGitReader,
    *,
    up_to_stage: str,
) -> dict[str, tuple[dict[str, Any], dict[str, str]]]:
    """Load and verify post-tag authorizations in strict order (matrix -> fit -> prediction).

    Returns ``{stage: (auth_payload, authorization_ref)}`` after verifying:
      - ``refs/tags/v0.3-final`` matches ``HEAD``, ``revision``, and ``tag_object``
      - Both registrations are immutable first-parent additions and byte-identical in tag
      - Both approved profiles and matrix environment_expectation match tagged blobs
      - Each authorization is an immutable post-tag first-parent addition strictly after tag
      - Strict ordering matrix < fit < prediction and identical Identity across all stages
    """
    if up_to_stage not in ("matrix", "fit", "prediction"):
        raise CheckError("up_to_stage must be 'matrix', 'fit', or 'prediction'")

    stages = ("matrix",) if up_to_stage == "matrix" else (
        ("matrix", "fit") if up_to_stage == "fit" else ("matrix", "fit", "prediction")
    )
    tag_obj_oid, tag_commit_oid = git_reader.resolve_v03_tag()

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
        # On first-parent list from main_pin (0 = newest), later stage must have smaller index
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
            # Verify registrations on first-parent main AND byte-identical in tag
            for reg_key in ("scope", "execution"):
                reg = ident["registrations"][reg_key]
                r_intro, r_bytes, r_sha = git_reader.verify_immutable_first_parent_addition(
                    reg["path"], allow_root_introduction=True
                )
                if r_intro != reg["commit"] or r_sha != reg["sha256"]:
                    raise CheckError(f"registrations.{reg_key}: commit or sha256 mismatch on main")
                tag_bytes, tag_sha = git_reader.read_blob_at_commit(tag_commit_oid, reg["path"])
                if tag_sha != reg["sha256"] or tag_bytes != r_bytes:
                    raise CheckError(f"registrations.{reg_key}: tag blob disagrees with main addition")

            # Verify approved profiles in tag
            for dev, (p_path, p_sha) in APPROVED_PROFILES.items():
                _, actual_p_sha = git_reader.read_blob_at_commit(tag_commit_oid, p_path)
                if actual_p_sha != p_sha:
                    raise CheckError(f"profiles.{dev}: tagged blob SHA-256 mismatch")

            # Verify matrix environment_expectation in tag
            env_ref = auth_obj["environment_expectation"]
            _, actual_env_sha = git_reader.read_blob_at_commit(tag_commit_oid, env_ref["path"])
            if actual_env_sha != env_ref["sha256"]:
                raise CheckError("auth.matrix.environment_expectation: tagged blob SHA-256 mismatch")

            # Verify comparison_code_sha256 paths against tagged blobs
            for code_path, code_sha in auth_obj["comparison_code_sha256"].items():
                _, actual_c_sha = git_reader.read_blob_at_commit(tag_commit_oid, code_path)
                if actual_c_sha != code_sha:
                    raise CheckError(f"comparison_code_sha256: tagged blob mismatch for {code_path}")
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


def _validate_fit_runtime_paths(obj: Any, *, label: str) -> dict[str, Any]:
    rec = _require_exact_keys(
        obj,
        frozenset(
            {
                "interpreter",
                "numpy_wheel",
                "numpy_root",
                "formal_wheel",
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
    if not is_sha256_hex(rec["runtime_expectation_sha256"]):
        raise CheckError(f"{label}.runtime_expectation_sha256: invalid sha256")

    # formal_wheel: validate string paths inside PrivateCoreWheel object
    fw = rec["formal_wheel"]
    if type(fw) is not dict or not fw:
        raise CheckError(f"{label}.formal_wheel: expected non-empty object")
    for k, v in fw.items():
        if type(k) is not str or not k:
            raise CheckError(f"{label}.formal_wheel: invalid key")
        if type(v) is str and v.startswith("/"):
            validate_private_abs_path(v, label=f"{label}.formal_wheel.{k}")

    libs = rec["libraries"]
    if type(libs) is not dict or not libs:
        raise CheckError(f"{label}.libraries: expected non-empty object")
    for k, v in libs.items():
        if type(k) is not str or not k:
            raise CheckError(f"{label}.libraries: invalid key")
        validate_private_abs_path(v, label=f"{label}.libraries.{k}")

    stdlib = _require_exact_keys(
        rec["standard_library"], frozenset({"roots"}), label=f"{label}.standard_library"
    )
    if type(stdlib["roots"]) is not list or not stdlib["roots"]:
        raise CheckError(f"{label}.standard_library.roots: expected non-empty list")
    for root in stdlib["roots"]:
        parts = validate_private_abs_path(root, label=f"{label}.standard_library.roots")
        if _has_site_or_dist_packages(parts):
            raise CheckError(f"{label}.standard_library.roots: site-packages/dist-packages rejected")

    imp = rec["import_paths"]
    if type(imp) is not list or not imp:
        raise CheckError(f"{label}.import_paths: expected non-empty list")
    for item in imp:
        validate_private_abs_path(item, label=f"{label}.import_paths")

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
    embedded path is inspected or opened. Returns ``(deployment, public_dir, private_dir)``.
    Caller is responsible for closing both ``VerifiedDirectory`` handles.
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

    # Hash and strict-canonical parse BEFORE trusting any embedded path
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
    for role_name in ("historical_inputs", "historical_ir", "build"):
        sr = _validate_source_root(in_roots[role_name], label=f"deployment.input_roots.{role_name}")
        if _paths_overlap(sr["path"], out_id["path"]):
            raise CheckError(f"deployment.input_roots.{role_name}: must not overlap output_root")

    _validate_fit_runtime_paths(rec["runtime"], label=f"deployment.{expected_stage}.runtime")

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
) -> dict[str, Any]:
    """Execute the §10 offline checker bootstrap sequence in strict order.

    1. Verify ``-I -S -B`` flags and absence of forbidden pre-auth modules.
    2. Derive running checkout root strictly from this module's own ``__file__``
       (no caller-supplied checkout/entry override).
    3. Read untrusted ``validation/v03-fit-environment.json`` strictly and extract ``git`` pin.
    4. Verify ``/usr/bin/git`` SHA-256 and ``FORMAL_GIT_PATH`` resolution.
    5. Admit repository metadata (exact ``.git/config`` and format-0 feature rejections).
    6. Open 6-command offline ``StrictOfflineGitReader`` (local ``refs/remotes/origin/main``).
    7. Load and verify post-tag authorizations in strict order and authenticate the
       bootstrap expectation against the matrix authorization and tagged Git blob.
    8. Hash-verify and load the private deployment and its public/private ``RootId`` dirs.
    9. Verify checker environment (running CPython path/version/SHA-256, mapped libm
       path/SHA-256, x86_64 architecture), ``StandardLibrary``, ``import_paths``, and
       all loaded local modules against tagged blobs.

    Does NOT write any formal receipt. Caller must close ``git_reader``, ``public_dir``,
    and ``private_dir``.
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
        # Step 7: verify post-tag authorizations and authenticate bootstrap expectation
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

        # Step 8: hash-verify and open deployment & root-id directories
        deployment, public_dir, private_dir = load_verified_checker_deployment(
            deployment_path,
            expected_stage=stage,
            expected_deployment_sha256=stage_auth["deployment_sha256"],
            expected_checkout=running_checkout,
        )

        # Step 9: verify checker interpreter/libm/arch, StandardLibrary, import_paths & loaded modules
        checker_env = observe_and_verify_checker_environment(env_obj, deployment)
        verify_standard_library(deployment["runtime"]["standard_library"])
        verify_import_paths(deployment["runtime"]["import_paths"])
        cmp_map = matrix_auth["comparison_code_sha256"]
        tag_blobs: dict[str, bytes] = {}
        for rel_path in cmp_map:
            blob_bytes, _ = git_reader.read_blob_at_commit(tag_commit, rel_path)
            tag_blobs[rel_path] = blob_bytes
        verified_modules = verify_loaded_checker_modules(
            checkout=running_checkout,
            comparison_code_sha256=cmp_map,
            tag_blobs_by_path=tag_blobs,
        )
        verify_no_forbidden_preauth_modules()
        succeeded = True
    finally:
        if not succeeded:
            if private_dir is not None:
                private_dir.close()
            if public_dir is not None:
                public_dir.close()
            git_reader.close()

    return {
        "checkout": running_checkout,
        "git_reader": git_reader,
        "authorizations": auths,
        "deployment": deployment,
        "public_dir": public_dir,
        "private_dir": private_dir,
        "checker_environment": checker_env,
        "verified_modules": verified_modules,
    }


# ---------------------------------------------------------------------------
# §6 Strict v10 Stage 1 & Stage 2 receipt schema validators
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
    for k in ("official", "reference", "absolute", "normalized"):
        if not is_valid_decimal_str(rec[k]):
            raise CheckError(f"{label}.{k}: invalid decimal string")
    if rec["relative"] is not None and not is_valid_decimal_str(rec["relative"]):
        raise CheckError(f"{label}.relative: must be decimal string or null")
    return rec


def _validate_row_key(obj: Any, *, label: str) -> dict[str, str]:
    rec = _require_exact_keys(
        obj, frozenset({"source", "case_id", "config_id", "cache"}), label=label
    )
    for k in ("source", "case_id", "config_id"):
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

    maxima = _require_exact_keys(
        rec["maxima"], frozenset({"a", "b", "c", "d", "e"}), label=f"{label}.maxima"
    )
    for k in ("a", "b", "c", "d"):
        if not is_valid_decimal_str(maxima[k]):
            raise CheckError(f"{label}.maxima.{k}: invalid decimal string")

    has_arith = any(f["rule"] == "arithmetic" for f in failures)
    if has_arith:
        if maxima["e"] is not None or rec["e_worst_row"] is not None:
            raise CheckError(f"{label}: arithmetic failure requires null maxima.e and e_worst_row")
    else:
        if not is_valid_decimal_str(maxima["e"]):
            raise CheckError(f"{label}.maxima.e: expected decimal string when all rows valid")
        e_dec = Decimal(maxima["e"])
        if e_dec < 0:
            raise CheckError(f"{label}.maxima.e: cannot be negative")
        if e_dec == 0:
            if rec["e_worst_row"] is not None:
                raise CheckError(f"{label}.e_worst_row: must be null when maxima.e is zero")
        else:
            _validate_row_key(rec["e_worst_row"], label=f"{label}.e_worst_row")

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
    if not is_valid_decimal_str(diag["kappa_inf"]):
        raise CheckError(f"{label}.diagnostics.kappa_inf: invalid decimal string")
    if diag["residual_l2_approx"] is not None and not is_valid_decimal_str(diag["residual_l2_approx"]):
        raise CheckError(f"{label}.diagnostics.residual_l2_approx: must be decimal string or null")
    return rec


def validate_stage1_receipt(obj: Any) -> dict[str, Any]:
    """Validate v10 Stage 1 comparison receipt schema per §6."""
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
    validate_code_sha_map(rec["comparison_code_sha256"], label="stage1_receipt.comparison_code_sha256")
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
    """Validate v10 Stage 2 comparison receipt schema per §6."""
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
    validate_code_sha_map(rec["comparison_code_sha256"], label="stage2_receipt.comparison_code_sha256")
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
    if type(family) is not str or family not in checker.ALLOWED_FAMILIES:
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
        if type(tval) is not float or not math.isfinite(tval):
            raise CheckError(f"Candidate target[{idx}] must be a finite float")
        row["target"] = tval
    return out

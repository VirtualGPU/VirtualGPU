#!/usr/bin/env python3
"""Independent stdlib-only file I/O and receipt primitives for v0.3 fit checking.

Strictly stdlib-only: NO numpy, NO imports from solver, neusight, baseline,
or historical feature adapter modules. Wraps validation.v03_fit_checker without
modifying its numerical rules or validation semantics.

Current scope (pre-integration primitives; final CLI, authorization, deployment,
comparison_code closure, timestamps, and fixed output-root bindings await the
finalized integration schema specification):
  - Canonical path validation (rejecting NUL, empty segments, '.', '..', and all
    ancestor or leaf symlinks) and regular-file reading via pinned dir_fd + O_NOFOLLOW
  - SHA-256 verification from the same opened file descriptor
  - Strict JSON parsing rejecting duplicate keys, non-standard constants (NaN/Infinity),
    non-finite overflow floats (e.g. 1e999), oversized integers, and RecursionError
  - Canonical JSON byte and binary64 round-trip verification
  - Entry-level checks outside v03_fit_checker: launch_ns >= 0.0 (allowing +0.0 and -0.0;
    Class A still distinguishes them bitwise), sample_count == 30, and registered
    (family, source, device, original_split) consistency
  - Stage 2 target attachment onto deep copies without mutating inputs or coercing types
  - Directory-descriptor-pinned write-once receipt publication (temp file + fsync +
    os.link + unlink + dir fsync + post-publish directory identity recheck) for valid
    PASS/FAIL comparisons; no receipt written on invalid input/SHA/JSON/structure;
    receipts never include an owner_approved field and never leak private paths.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import stat
import sys
from typing import Any

from validation import v03_fit_checker as checker

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
EXPECTED_FAMILIES = ("gemm", "attention")
FORMAL_SAMPLE_COUNT = 30
STAGE1_BOUND_INPUT_KEYS = frozenset({"matrix_sha256", "inventory_sha256"})
STAGE2_BOUND_INPUT_KEYS = frozenset({"matrix_sha256", "inventory_sha256", "fit_bundle_sha256"})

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

RECEIPT_NOTICE = (
    "Technical verification receipt only; does not constitute project owner approval "
    "and does not authorize feature generation, fitting, tagging, forecasting, or opening."
)


class CheckError(ValueError):
    """Structured entry-point validation or I/O error (no receipt written)."""


def is_sha256_hex(value: Any) -> bool:
    return type(value) is str and SHA256_RE.fullmatch(value) is not None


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


def _split_canonical_path(path: Any) -> tuple[bool, tuple[str, ...]]:
    """Validate canonical POSIX path spelling: no NUL, no empty segments, no '.' or '..'."""
    if not isinstance(path, Path):
        raise CheckError("File path must be a Path")
    raw = os.fspath(path)
    if type(raw) is not str or not raw or "\0" in raw or "\\" in raw:
        raise CheckError("Invalid file path")
    if raw.endswith("/"):
        raise CheckError("Non-canonical path with trailing slash rejected")
    is_abs = raw.startswith("/")
    body = raw[1:] if is_abs else raw
    if not body:
        raise CheckError("Path must identify a file, not root directory")
    segments = body.split("/")
    for seg in segments:
        if seg in ("", ".", ".."):
            raise CheckError("Non-canonical path segment rejected")
    return is_abs, tuple(segments)


def _open_dir_nofollow(is_abs: bool, dir_parts: tuple[str, ...]) -> tuple[int, tuple[int, int]]:
    """Open a directory component-by-component with O_NOFOLLOW and return (dir_fd, (dev, ino))."""
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    try:
        dir_fd = os.open("/" if is_abs else ".", dir_flags)
    except OSError as exc:
        raise CheckError("Cannot open base directory safely") from exc

    try:
        for comp in dir_parts:
            try:
                next_fd = os.open(comp, dir_flags, dir_fd=dir_fd)
            except OSError as exc:
                raise CheckError("Rejected non-directory or symlink path component") from exc
            os.close(dir_fd)
            dir_fd = next_fd
        st = os.fstat(dir_fd)
        if not stat.S_ISDIR(st.st_mode):
            raise CheckError("Parent path is not a directory")
        return dir_fd, (st.st_dev, st.st_ino)
    except CheckError:
        os.close(dir_fd)
        raise
    except OSError as exc:
        os.close(dir_fd)
        raise CheckError("Cannot inspect parent directory") from exc


def _open_regular_nofollow(path: Any) -> int:
    """Open a regular file without following any symlink component along the path."""
    is_abs, segments = _split_canonical_path(path)
    dir_fd, _ = _open_dir_nofollow(is_abs, segments[:-1])
    leaf = segments[-1]
    file_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    try:
        try:
            fd = os.open(leaf, file_flags, dir_fd=dir_fd)
        except OSError as exc:
            raise CheckError("Cannot open regular file without following symlinks") from exc
    finally:
        os.close(dir_fd)

    try:
        st = os.fstat(fd)
    except OSError as exc:
        os.close(fd)
        raise CheckError("Cannot inspect opened file") from exc
    if not stat.S_ISREG(st.st_mode):
        os.close(fd)
        raise CheckError("Input path is not a regular file")
    return fd


def read_regular_bytes(path: Path) -> tuple[bytes, str]:
    """Read raw bytes and SHA-256 from a regular, non-symlink file."""
    fd = _open_regular_nofollow(path)
    with os.fdopen(fd, "rb") as stream:
        raw = stream.read()
    digest = hashlib.sha256(raw).hexdigest()
    return raw, digest


def read_strict_json_file(
    path: Path,
    *,
    role: str = "input",
    expected_sha256: str | None = None,
    require_canonical: bool = True,
) -> tuple[Any, str, bytes]:
    """Read and strictly validate a JSON file from a single opened fd without leaking private paths."""
    if type(role) is not str or not role:
        raise CheckError("role must be a non-empty str")
    if type(require_canonical) is not bool:
        raise CheckError(f"{role}: require_canonical must be bool")
    if expected_sha256 is not None and not is_sha256_hex(expected_sha256):
        raise CheckError(f"{role}: expected SHA-256 must be 64 lowercase hex characters")

    raw, actual_sha = read_regular_bytes(path)
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise CheckError(f"{role}: SHA-256 mismatch (expected {expected_sha256}, got {actual_sha})")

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
            canon = checker.canonical_json_bytes(obj)
        except (TypeError, ValueError, RecursionError) as exc:
            raise CheckError(f"{role}: object is not canonically JSON-serializable") from exc
        if raw != canon:
            raise CheckError(f"{role}: non-canonical JSON bytes")
        try:
            checker.verify_json_float_roundtrip(obj)
        except RecursionError as exc:
            raise CheckError(f"{role}: JSON nesting depth exceeded during canonical verification") from exc
        except ValueError as exc:
            raise CheckError(f"{role}: float round-trip verification failed") from exc

    return obj, actual_sha, raw


def publish_receipt_once(destination: Path, receipt: dict[str, Any]) -> tuple[str, bytes]:
    """Write a canonical JSON receipt once via pinned dir_fd + O_EXCL temp + fsync + os.link + dir recheck."""
    if type(receipt) is not dict:
        raise CheckError("Receipt must be a JSON object")
    if "owner_approved" in receipt:
        raise CheckError("Receipt must not contain an owner_approved field")

    is_abs, segments = _split_canonical_path(destination)
    dir_parts = segments[:-1]
    leaf = segments[-1]

    try:
        raw = checker.canonical_json_bytes(receipt)
    except (TypeError, ValueError, RecursionError) as exc:
        raise CheckError("Receipt is not canonically JSON-serializable") from exc
    digest = hashlib.sha256(raw).hexdigest()

    dir_fd, orig_dir_id = _open_dir_nofollow(is_abs, dir_parts)
    tmp_name: str | None = None
    try:
        try:
            os.stat(leaf, dir_fd=dir_fd, follow_symlinks=False)
        except FileNotFoundError:
            pass
        except OSError as exc:
            raise CheckError("Receipt destination inspection failed") from exc
        else:
            raise CheckError("Receipt destination already exists")

        tmp_name = f".{leaf}.{secrets.token_hex(8)}.partial"
        try:
            tmp_fd = os.open(
                tmp_name,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                0o444,
                dir_fd=dir_fd,
            )
        except OSError as exc:
            tmp_name = None
            raise CheckError("Receipt publication failed during temporary file creation") from exc

        try:
            with os.fdopen(tmp_fd, "wb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
        except OSError as exc:
            raise CheckError("Receipt publication failed during temporary file sync") from exc

        try:
            os.link(tmp_name, leaf, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        except FileExistsError as exc:
            raise CheckError("Receipt destination already exists") from exc
        except OSError as exc:
            raise CheckError("Receipt publication failed during link") from exc

        try:
            os.unlink(tmp_name, dir_fd=dir_fd)
            tmp_name = None
        except OSError as exc:
            raise CheckError("Receipt publication failed during temporary file cleanup") from exc

        try:
            os.fsync(dir_fd)
        except OSError as exc:
            raise CheckError("Receipt publication failed during directory fsync") from exc

        recheck_fd, new_dir_id = _open_dir_nofollow(is_abs, dir_parts)
        os.close(recheck_fd)
        if new_dir_id != orig_dir_id:
            raise CheckError("Receipt parent directory was replaced during publication")
    except CheckError:
        if tmp_name is not None:
            try:
                os.unlink(tmp_name, dir_fd=dir_fd)
            except OSError:
                pass
        raise
    finally:
        os.close(dir_fd)

    return digest, raw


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
            # -0.0 satisfies launch >= 0.0; Class A still compares +0.0 vs -0.0 bitwise.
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


def _attach_reference_targets(ref_stage1_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = copy.deepcopy(ref_stage1_rows)
    for row in out:
        try:
            row["target"] = checker.compute_target(row["measured_ns"], row["tile"])
        except ValueError as exc:
            raise CheckError("Reference target computation failed") from exc
    return out


def _validate_family_mapping(mapping: Any, *, name: str) -> dict[str, Any]:
    if type(mapping) is not dict or set(mapping.keys()) != set(EXPECTED_FAMILIES):
        raise CheckError(f"{name}: expected dict with exact family keys {{'gemm', 'attention'}}")
    return mapping


def _validate_bound_inputs(bound_inputs: Any, *, expected_keys: frozenset[str]) -> dict[str, str]:
    if type(bound_inputs) is not dict or set(bound_inputs.keys()) != expected_keys:
        raise CheckError(f"bound_inputs: expected dict with exact keys {sorted(expected_keys)}")
    validated: dict[str, str] = {}
    for k in sorted(expected_keys):
        v = bound_inputs[k]
        if not is_sha256_hex(v):
            raise CheckError(f"bound_inputs.{k}: expected 64 lowercase hex SHA-256")
        validated[k] = v
    return validated


def module_sha256(mod: Any) -> str:
    _, digest = read_regular_bytes(Path(mod.__file__))
    return digest


def evaluate_and_publish_stage1(
    *,
    cand_matrices: Any,
    ref_matrices: Any,
    bound_inputs: Any,
    output_path: Path,
) -> tuple[bool, str, dict[str, Any]]:
    """Validate all Stage 1 inputs upfront; run comparison and publish PASS or FAIL receipt once."""
    cand_map = _validate_family_mapping(cand_matrices, name="cand_matrices")
    ref_map = _validate_family_mapping(ref_matrices, name="ref_matrices")
    safe_inputs = _validate_bound_inputs(bound_inputs, expected_keys=STAGE1_BOUND_INPUT_KEYS)

    for fam in EXPECTED_FAMILIES:
        c_struct, _ = checker.validate_rows_structure(
            cand_map[fam], label=f"cand.{fam}", family=fam, require_target=False, check_target_computable=True
        )
        r_struct, _ = checker.validate_rows_structure(
            ref_map[fam], label=f"ref.{fam}", family=fam, require_target=False, check_target_computable=True
        )
        c_entry = validate_entry_rows(cand_map[fam], family=fam, label=f"cand.{fam}")
        r_entry = validate_entry_rows(ref_map[fam], family=fam, label=f"ref.{fam}")
        invalid = c_struct + r_struct + c_entry + r_entry
        if invalid:
            raise CheckError("; ".join(invalid[:20]))

    families_report: dict[str, Any] = {}
    all_pass = True
    for fam in EXPECTED_FAMILIES:
        cmp_res = checker.compare_feature_matrices(
            cand_map[fam], ref_map[fam], family=fam, require_target=False
        )
        if not cmp_res["pass"]:
            all_pass = False
        families_report[fam] = {
            "pass": cmp_res["pass"],
            "class_a": cmp_res,
            "launch_ns_nonnegative_ok": True,
            "sample_count_30_ok": True,
        }

    receipt = {
        "status": "PASS" if all_pass else "FAIL",
        "notice": RECEIPT_NOTICE,
        "stage": "stage1",
        "checker_sha256": module_sha256(checker),
        "entry_sha256": module_sha256(sys.modules[__name__]),
        "epsilon": checker.CANDIDATE_EPS_STR,
        "penalty": checker.RIDGE_PENALTY_STR,
        "inputs": safe_inputs,
        "families": families_report,
    }
    receipt_sha, _ = publish_receipt_once(output_path, receipt)
    return all_pass, receipt_sha, receipt


def evaluate_and_publish_stage2(
    *,
    cand_stage1_matrices: Any,
    ref_stage1_matrices: Any,
    cand_targets: Any,
    cand_parameters: Any,
    bound_inputs: Any,
    output_path: Path,
) -> tuple[bool, str, dict[str, Any]]:
    """Validate all Stage 2 inputs upfront; run comparison and publish PASS or FAIL receipt once."""
    cand_s1_map = _validate_family_mapping(cand_stage1_matrices, name="cand_stage1_matrices")
    ref_s1_map = _validate_family_mapping(ref_stage1_matrices, name="ref_stage1_matrices")
    targets_map = _validate_family_mapping(cand_targets, name="cand_targets")
    params_map = _validate_family_mapping(cand_parameters, name="cand_parameters")
    safe_inputs = _validate_bound_inputs(bound_inputs, expected_keys=STAGE2_BOUND_INPUT_KEYS)

    cand_s2_map: dict[str, list[dict[str, Any]]] = {}
    ref_s2_map: dict[str, list[dict[str, Any]]] = {}
    ref_fits: dict[str, dict[str, Any]] = {}
    for fam in EXPECTED_FAMILIES:
        c_struct, _ = checker.validate_rows_structure(
            cand_s1_map[fam], label=f"cand.{fam}", family=fam, require_target=False, check_target_computable=True
        )
        r_struct, _ = checker.validate_rows_structure(
            ref_s1_map[fam], label=f"ref.{fam}", family=fam, require_target=False, check_target_computable=True
        )
        c_entry = validate_entry_rows(cand_s1_map[fam], family=fam, label=f"cand.{fam}")
        r_entry = validate_entry_rows(ref_s1_map[fam], family=fam, label=f"ref.{fam}")
        p_errs = checker.validate_candidate_fit(params_map[fam], checker.FAMILY_DIM[fam])
        invalid = c_struct + r_struct + c_entry + r_entry + p_errs
        if invalid:
            raise CheckError("; ".join(invalid[:20]))

        cand_s2_map[fam] = attach_stage2_targets(cand_s1_map[fam], targets_map[fam])
        ref_s2_map[fam] = _attach_reference_targets(ref_s1_map[fam])
        try:
            ref_fits[fam] = checker.solve_reference_decimal(ref_s2_map[fam])
        except ValueError as exc:
            raise CheckError(f"{fam}: reference solver rejected training rows") from exc

    families_report: dict[str, Any] = {}
    all_pass = True
    for fam in EXPECTED_FAMILIES:
        cmp_res = checker.compare_feature_matrices(
            cand_s2_map[fam], ref_s2_map[fam], family=fam, require_target=True
        )
        ev_res = checker.evaluate_candidate_fit(params_map[fam], ref_fits[fam])
        fam_ok = cmp_res["pass"] and ev_res["pass"]
        if not fam_ok:
            all_pass = False
        families_report[fam] = {
            "pass": fam_ok,
            "class_a": cmp_res,
            "class_b": ev_res,
            "launch_ns_nonnegative_ok": True,
            "sample_count_30_ok": True,
        }

    receipt = {
        "status": "PASS" if all_pass else "FAIL",
        "notice": RECEIPT_NOTICE,
        "stage": "stage2",
        "checker_sha256": module_sha256(checker),
        "entry_sha256": module_sha256(sys.modules[__name__]),
        "epsilon": checker.CANDIDATE_EPS_STR,
        "penalty": checker.RIDGE_PENALTY_STR,
        "inputs": safe_inputs,
        "families": families_report,
    }
    receipt_sha, _ = publish_receipt_once(output_path, receipt)
    return all_pass, receipt_sha, receipt

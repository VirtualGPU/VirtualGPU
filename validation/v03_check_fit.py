#!/usr/bin/env python3
"""Independent stdlib-only file I/O and receipt layer for v0.3 fit checking.

Strictly stdlib-only: NO numpy, NO imports from solver, neusight, baseline,
or historical feature adapter modules. Wraps validation.v03_fit_checker without
modifying its numerical rules or validation semantics.

Scope implemented ahead of SCHEMAS-v1 alignment:
  - Symlink-free regular-file reading via O_NOFOLLOW + fstat(S_ISREG)
  - SHA-256 verification from the same opened file descriptor
  - Strict JSON parsing rejecting duplicate keys and non-finite constants (NaN/Infinity)
  - Canonical JSON byte and binary64 round-trip verification
  - Entry-level checks outside v03_fit_checker: launch_ns >= 0.0, sample_count == 30,
    and registered (family, source, device, original_split) consistency
  - Stage 2 target attachment onto deep copies without mutating inputs or coercing types
  - Write-once receipt publication (temp file + fsync + os.link + dir fsync) for both
    PASS and FAIL after valid comparisons; no receipt written on invalid input/SHA/JSON;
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
import stat
import sys
import tempfile
from typing import Any

from validation import v03_fit_checker as checker

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
EXPECTED_FAMILIES = ("gemm", "attention")
FORMAL_SAMPLE_COUNT = 30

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


def _open_regular_nofollow(path: Path) -> int:
    """Open a regular file without following any symlink component along the path."""
    if not isinstance(path, Path):
        raise CheckError("File path must be a Path")
    if "\0" in str(path):
        raise CheckError("File path contains NUL byte")
    parts = path.parts
    if not parts:
        raise CheckError("Empty file path")

    dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    if path.is_absolute():
        dir_fd = os.open("/", dir_flags)
        rel_parts = parts[1:]
    else:
        dir_fd = os.open(".", dir_flags)
        rel_parts = parts

    if not rel_parts:
        os.close(dir_fd)
        raise CheckError("Input path points to a directory, not a regular file")

    try:
        for comp in rel_parts[:-1]:
            if comp in ("", "."):
                continue
            try:
                next_fd = os.open(comp, dir_flags, dir_fd=dir_fd)
            except OSError as exc:
                raise CheckError(f"Rejected non-directory or symlink path component: {exc.strerror}") from exc
            os.close(dir_fd)
            dir_fd = next_fd

        leaf = rel_parts[-1]
        if leaf in ("", ".", ".."):
            raise CheckError("Invalid file name component")
        file_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        try:
            fd = os.open(leaf, file_flags, dir_fd=dir_fd)
        except OSError as exc:
            raise CheckError(f"Cannot open regular file without following symlinks: {exc.strerror}") from exc
    finally:
        os.close(dir_fd)

    st = os.fstat(fd)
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


def _sync_directory(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish_receipt_once(destination: Path, receipt: dict[str, Any]) -> tuple[str, bytes]:
    """Write a canonical JSON receipt once via temp file + fsync + os.link + dir fsync."""
    if not isinstance(destination, Path) or not destination.name:
        raise CheckError("Receipt destination must be a valid file path")
    if "owner_approved" in receipt:
        raise CheckError("Receipt must not contain an owner_approved field")
    parent = destination.parent
    if not parent.exists() or parent.is_symlink() or not parent.is_dir():
        raise CheckError("Receipt destination parent must be an existing non-symlink directory")
    if destination.exists() or destination.is_symlink():
        raise CheckError("Receipt destination already exists")

    raw = checker.canonical_json_bytes(receipt)
    digest = hashlib.sha256(raw).hexdigest()

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=parent,
            prefix=f".{destination.name}.",
            suffix=".partial",
            delete=False,
        ) as stream:
            tmp_path = Path(stream.name)
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(tmp_path, destination)
        os.unlink(tmp_path)
        tmp_path = None
        _sync_directory(parent)
    except OSError as exc:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise CheckError(f"Failed to publish receipt atomically: {exc.strerror or exc}") from exc

    return digest, raw


def validate_entry_rows(rows: Any, *, family: str, label: str) -> list[str]:
    """Entry-level checks beyond v03_fit_checker: launch_ns >= 0, sample_count == 30, metadata."""
    errors: list[str] = []
    if type(rows) is not list or len(rows) == 0:
        return [f"{label}: expected non-empty list"]
    for idx, row in enumerate(rows):
        if len(errors) >= 20:
            break
        if type(row) is not dict:
            errors.append(f"{label}[{idx}]: expected dict")
            continue
        src = row.get("source")
        dev = row.get("device")
        spl = row.get("original_split")
        if type(src) is str and src in SOURCE_EXPECTED_META:
            exp_fam, exp_dev, exp_spl = SOURCE_EXPECTED_META[src]
            if exp_fam != family:
                errors.append(f"{label}[{idx}]: source {src!r} does not belong to family {family!r}")
            if dev != exp_dev:
                errors.append(f"{label}[{idx}]: device {dev!r} != expected {exp_dev!r} for {src!r}")
            if spl != exp_spl:
                errors.append(f"{label}[{idx}]: original_split {spl!r} != expected {exp_spl!r} for {src!r}")
        sc = row.get("sample_count")
        if type(sc) is not int or sc != FORMAL_SAMPLE_COUNT:
            errors.append(f"{label}[{idx}].sample_count: expected int == {FORMAL_SAMPLE_COUNT}")
        tile = row.get("tile")
        if type(tile) is dict and "launch_ns" in tile:
            launch = tile["launch_ns"]
            if type(launch) is not float or not math.isfinite(launch) or launch < 0.0:
                errors.append(f"{label}[{idx}].tile.launch_ns: expected finite float >= 0.0")
    return errors


def attach_stage2_targets(stage1_rows: list[dict[str, Any]], targets: Any) -> list[dict[str, Any]]:
    """Return a deep copy of stage1_rows with candidate targets attached by position (no coercion)."""
    if type(targets) is not list:
        raise CheckError("Candidate target array must be a list")
    if len(targets) != len(stage1_rows):
        raise CheckError(f"Candidate target length {len(targets)} != matrix row count {len(stage1_rows)}")
    out = copy.deepcopy(stage1_rows)
    for idx, (row, tval) in enumerate(zip(out, targets)):
        if "target" in row:
            raise CheckError(f"Stage 1 row {idx} unexpectedly already contains 'target'")
        if type(tval) is not float or not math.isfinite(tval):
            raise CheckError(f"Candidate target[{idx}] must be a finite float")
        row["target"] = tval
    return out


def _attach_reference_targets(ref_stage1_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = copy.deepcopy(ref_stage1_rows)
    for row in out:
        row["target"] = checker.compute_target(row["measured_ns"], row["tile"])
    return out


def module_sha256(mod: Any) -> str:
    _, digest = read_regular_bytes(Path(mod.__file__))
    return digest


def evaluate_and_publish_stage1(
    *,
    cand_matrices: dict[str, list[dict[str, Any]]],
    ref_matrices: dict[str, list[dict[str, Any]]],
    bound_inputs: dict[str, str],
    output_path: Path,
) -> tuple[bool, str, dict[str, Any]]:
    """Run Stage 1 comparison after upfront structure/entry validation and write PASS or FAIL receipt once."""
    if set(cand_matrices.keys()) != set(EXPECTED_FAMILIES) or set(ref_matrices.keys()) != set(EXPECTED_FAMILIES):
        raise CheckError("Stage 1 matrices must contain exact family keys {'gemm', 'attention'}")
    for fam in EXPECTED_FAMILIES:
        c_struct, _ = checker.validate_rows_structure(
            cand_matrices[fam], label=f"cand.{fam}", family=fam, require_target=False, check_target_computable=True
        )
        r_struct, _ = checker.validate_rows_structure(
            ref_matrices[fam], label=f"ref.{fam}", family=fam, require_target=False, check_target_computable=True
        )
        c_entry = validate_entry_rows(cand_matrices[fam], family=fam, label=f"cand.{fam}")
        r_entry = validate_entry_rows(ref_matrices[fam], family=fam, label=f"ref.{fam}")
        invalid = c_struct + r_struct + c_entry + r_entry
        if invalid:
            raise CheckError("; ".join(invalid[:20]))

    families_report: dict[str, Any] = {}
    all_pass = True
    for fam in EXPECTED_FAMILIES:
        cmp_res = checker.compare_feature_matrices(
            cand_matrices[fam], ref_matrices[fam], family=fam, require_target=False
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
        "inputs": dict(bound_inputs),
        "families": families_report,
    }
    receipt_sha, _ = publish_receipt_once(output_path, receipt)
    return all_pass, receipt_sha, receipt


def evaluate_and_publish_stage2(
    *,
    cand_stage1_matrices: dict[str, list[dict[str, Any]]],
    ref_stage1_matrices: dict[str, list[dict[str, Any]]],
    cand_targets: dict[str, list[float]],
    cand_parameters: dict[str, dict[str, Any]],
    bound_inputs: dict[str, str],
    output_path: Path,
) -> tuple[bool, str, dict[str, Any]]:
    """Run Stage 2 comparison after upfront validation and write PASS or FAIL receipt once."""
    for name, mapping in (
        ("cand_stage1_matrices", cand_stage1_matrices),
        ("ref_stage1_matrices", ref_stage1_matrices),
        ("cand_targets", cand_targets),
        ("cand_parameters", cand_parameters),
    ):
        if set(mapping.keys()) != set(EXPECTED_FAMILIES):
            raise CheckError(f"{name} must contain exact family keys {{'gemm', 'attention'}}")

    cand_s2_map: dict[str, list[dict[str, Any]]] = {}
    ref_s2_map: dict[str, list[dict[str, Any]]] = {}
    for fam in EXPECTED_FAMILIES:
        c_struct, _ = checker.validate_rows_structure(
            cand_stage1_matrices[fam], label=f"cand.{fam}", family=fam, require_target=False, check_target_computable=True
        )
        r_struct, _ = checker.validate_rows_structure(
            ref_stage1_matrices[fam], label=f"ref.{fam}", family=fam, require_target=False, check_target_computable=True
        )
        c_entry = validate_entry_rows(cand_stage1_matrices[fam], family=fam, label=f"cand.{fam}")
        r_entry = validate_entry_rows(ref_stage1_matrices[fam], family=fam, label=f"ref.{fam}")
        invalid = c_struct + r_struct + c_entry + r_entry
        if invalid:
            raise CheckError("; ".join(invalid[:20]))
        cand_s2_map[fam] = attach_stage2_targets(cand_stage1_matrices[fam], cand_targets[fam])
        ref_s2_map[fam] = _attach_reference_targets(ref_stage1_matrices[fam])

    families_report: dict[str, Any] = {}
    all_pass = True
    for fam in EXPECTED_FAMILIES:
        cmp_res = checker.compare_feature_matrices(
            cand_s2_map[fam], ref_s2_map[fam], family=fam, require_target=True
        )
        ref_fit = checker.solve_reference_decimal(ref_s2_map[fam])
        ev_res = checker.evaluate_candidate_fit(cand_parameters[fam], ref_fit)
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
        "inputs": dict(bound_inputs),
        "families": families_report,
    }
    receipt_sha, _ = publish_receipt_once(output_path, receipt)
    return all_pass, receipt_sha, receipt

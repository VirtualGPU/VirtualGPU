#!/usr/bin/env python3
"""Independent stdlib-only file entry point for v0.3 historical fit checking.

Strictly stdlib-only: NO numpy, NO imports from solver, neusight, baseline,
or historical feature adapter modules. Uses validation.v03_fit_checker directly
without modifying its numerical rules or validation semantics.

Entry-level responsibilities enforced here (outside v03_fit_checker):
  - Symlink-free regular-file reading via O_NOFOLLOW + fstat(S_ISREG)
  - SHA-256 verification from the same opened file descriptor
  - Strict JSON parsing rejecting duplicate keys and non-finite constants (NaN/Infinity)
  - Canonical JSON byte verification
  - Entry-level launch_ns >= 0 check (without altering v03_fit_checker)
  - Stage 1 / Stage 2 matrix, row inventory, authorization, registration, and
    fit bundle verification with independent reference matrices
  - Write-once receipt publication via temporary file + fsync + os.link + dir fsync
    (never writes PASS on any failure; never represents owner approval)
"""

from __future__ import annotations

import argparse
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
from typing import Any, Callable

from validation import v03_fit_checker as checker

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
EXPECTED_FAMILIES = ("gemm", "attention")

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
    """Structured entry-point validation or verification error."""


def is_sha256_hex(value: Any) -> bool:
    return type(value) is str and SHA256_RE.fullmatch(value) is not None


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise CheckError(f"Duplicate JSON key: {k!r}")
        out[k] = v
    return out


def _reject_nonfinite_constant(token: str) -> Any:
    raise CheckError(f"Non-standard JSON constant rejected: {token!r}")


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
        raise CheckError("File path points to a directory, not a regular file")

    try:
        for comp in rel_parts[:-1]:
            if comp in ("", "."):
                continue
            try:
                next_fd = os.open(comp, dir_flags, dir_fd=dir_fd)
            except OSError as exc:
                raise CheckError(f"Rejected directory component {comp!r}: {exc.strerror}") from exc
            os.close(dir_fd)
            dir_fd = next_fd

        leaf = rel_parts[-1]
        if leaf in ("", ".", ".."):
            raise CheckError("Invalid file name component")
        file_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        try:
            fd = os.open(leaf, file_flags, dir_fd=dir_fd)
        except OSError as exc:
            raise CheckError(f"Cannot open regular file {leaf!r} without following symlinks: {exc.strerror}") from exc
    finally:
        os.close(dir_fd)

    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode):
        os.close(fd)
        raise CheckError(f"Path is not a regular file: {path.name!r}")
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
    expected_sha256: str | None = None,
    require_canonical: bool = True,
) -> tuple[Any, str, bytes]:
    """Read and strictly validate a JSON file from a single opened fd."""
    if expected_sha256 is not None and not is_sha256_hex(expected_sha256):
        raise CheckError("Expected SHA-256 must be 64 lowercase hex characters")

    raw, actual_sha = read_regular_bytes(path)
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise CheckError(f"SHA-256 mismatch for {path.name!r}: expected {expected_sha256}, got {actual_sha}")

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CheckError(f"Invalid UTF-8 in {path.name!r}") from exc

    try:
        obj = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_nonfinite_constant,
        )
    except CheckError:
        raise
    except (json.JSONDecodeError, ValueError) as exc:
        raise CheckError(f"Invalid JSON in {path.name!r}: {exc}") from exc

    if require_canonical:
        try:
            canon = checker.canonical_json_bytes(obj)
        except (TypeError, ValueError) as exc:
            raise CheckError(f"Object in {path.name!r} is not canonically JSON-serializable: {exc}") from exc
        if raw != canon:
            raise CheckError(f"Non-canonical JSON bytes in {path.name!r}")
        try:
            checker.verify_json_float_roundtrip(obj)
        except ValueError as exc:
            raise CheckError(f"Float round-trip check failed in {path.name!r}: {exc}") from exc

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
        raise CheckError("Destination must be a valid file path")
    parent = destination.parent
    if not parent.exists() or parent.is_symlink() or not parent.is_dir():
        raise CheckError("Destination parent must be an existing non-symlink directory")
    if destination.exists() or destination.is_symlink():
        raise CheckError(f"Destination already exists: {destination.name!r}")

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
    """Entry-level checks beyond v03_fit_checker: launch_ns >= 0 and source/device/split metadata."""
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
        tile = row.get("tile")
        if type(tile) is dict and "launch_ns" in tile:
            launch = tile["launch_ns"]
            if type(launch) is not float or not math.isfinite(launch) or launch < 0.0:
                errors.append(f"{label}[{idx}].tile.launch_ns: expected finite float >= 0.0")
    return errors


def validate_row_inventory_alignment(
    matrix_rows: list[dict[str, Any]],
    inventory_rows: Any,
    *,
    family: str,
) -> list[str]:
    """Verify ordered row inventory matches matrix row count, keys, order, and SHA-256 format."""
    if type(inventory_rows) is not list:
        return [f"{family}: inventory must be a list"]
    if len(inventory_rows) != len(matrix_rows):
        return [f"{family}: inventory row count {len(inventory_rows)} != matrix row count {len(matrix_rows)}"]
    errors: list[str] = []
    for idx, (mr, ir) in enumerate(zip(matrix_rows, inventory_rows)):
        if len(errors) >= 20:
            break
        if type(ir) is not dict:
            errors.append(f"{family}.inventory[{idx}]: expected dict")
            continue
        for kf in checker.SORT_KEY_FIELDS:
            if type(ir.get(kf)) is not str:
                errors.append(f"{family}.inventory[{idx}].{kf}: expected str")
        m_key = tuple(mr[kf] for kf in checker.SORT_KEY_FIELDS)
        i_key = tuple(ir.get(kf) for kf in checker.SORT_KEY_FIELDS)
        if i_key != m_key:
            errors.append(f"{family}.inventory[{idx}]: key mismatch {i_key!r} != {m_key!r}")
        rep_sha = ir.get("report_sha256")
        if not is_sha256_hex(rep_sha):
            errors.append(f"{family}.inventory[{idx}].report_sha256: expected 64-hex SHA-256")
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


def _validate_authorization(
    auth: Any,
    *,
    stage: str,
    matrix_sha256: str,
    inventory_sha256: str,
) -> list[str]:
    if type(auth) is not dict:
        return ["authorization must be a JSON object"]
    errors: list[str] = []
    if auth.get("stage") != stage:
        errors.append(f"authorization.stage mismatch: expected {stage!r}, got {auth.get('stage')!r}")
    if auth.get("matrix_sha256") != matrix_sha256:
        errors.append("authorization.matrix_sha256 does not match verified matrix SHA-256")
    if auth.get("inventory_sha256") != inventory_sha256:
        errors.append("authorization.inventory_sha256 does not match verified inventory SHA-256")
    regs = auth.get("registrations")
    if type(regs) is not dict or set(regs.keys()) != {"scope", "execution"}:
        errors.append("authorization.registrations must contain exact keys {'scope', 'execution'}")
    else:
        for role in ("scope", "execution"):
            item = regs[role]
            if type(item) is not dict or not is_sha256_hex(item.get("sha256")) or type(item.get("path")) is not str:
                errors.append(f"authorization.registrations.{role} must have valid path and sha256")
    return errors


def _module_sha256(mod: Any) -> str:
    _, digest = read_regular_bytes(Path(mod.__file__))
    return digest


def _extract_family_map(container: Any, *, field: str, label: str) -> dict[str, list[dict[str, Any]]]:
    if type(container) is not dict or type(container.get(field)) is not dict:
        raise CheckError(f"{label}: missing object field {field!r}")
    fmap = container[field]
    if set(fmap.keys()) != set(EXPECTED_FAMILIES):
        raise CheckError(f"{label}.{field}: must have exact family keys {list(EXPECTED_FAMILIES)}")
    return fmap


def verify_stage1(
    *,
    matrix_path: Path,
    matrix_sha256: str,
    inventory_path: Path,
    inventory_sha256: str,
    authorization_path: Path,
    authorization_sha256: str,
    reference_matrices: dict[str, list[dict[str, Any]]],
    output_path: Path,
) -> dict[str, Any]:
    """Verify Stage 1 candidate matrices against independent reference matrices and publish receipt."""
    matrix_obj, verified_matrix_sha, _ = read_strict_json_file(
        matrix_path, expected_sha256=matrix_sha256, require_canonical=True
    )
    inv_obj, verified_inv_sha, _ = read_strict_json_file(
        inventory_path, expected_sha256=inventory_sha256, require_canonical=True
    )
    auth_obj, verified_auth_sha, _ = read_strict_json_file(
        authorization_path, expected_sha256=authorization_sha256, require_canonical=True
    )

    auth_errs = _validate_authorization(
        auth_obj,
        stage="stage1",
        matrix_sha256=verified_matrix_sha,
        inventory_sha256=verified_inv_sha,
    )
    if auth_errs:
        raise CheckError("; ".join(auth_errs))

    cand_fmap = _extract_family_map(matrix_obj, field="families", label="matrix")
    inv_fmap = _extract_family_map(inv_obj, field="families", label="inventory")
    if set(reference_matrices.keys()) != set(EXPECTED_FAMILIES):
        raise CheckError("reference_matrices must contain exact keys {'gemm', 'attention'}")

    families_report: dict[str, Any] = {}
    all_ok = True
    for fam in EXPECTED_FAMILIES:
        cand_rows = cand_fmap[fam]
        ref_rows = reference_matrices[fam]
        entry_errs = validate_entry_rows(cand_rows, family=fam, label=f"cand.{fam}")
        ref_entry_errs = validate_entry_rows(ref_rows, family=fam, label=f"ref.{fam}")
        cmp_res = checker.compare_feature_matrices(cand_rows, ref_rows, family=fam, require_target=False)
        inv_errs = (
            validate_row_inventory_alignment(cand_rows, inv_fmap[fam], family=fam)
            if cmp_res["pass"]
            else ["skipped inventory alignment after Class A failure"]
        )
        fam_ok = cmp_res["pass"] and not entry_errs and not ref_entry_errs and not inv_errs
        if not fam_ok:
            all_ok = False
        families_report[fam] = {
            "pass": fam_ok,
            "class_a": cmp_res,
            "entry_errors": entry_errs + ref_entry_errs,
            "inventory_errors": inv_errs,
            "launch_ns_nonnegative_ok": not entry_errs and not ref_entry_errs,
        }

    if not all_ok:
        raise CheckError(f"Stage 1 verification failed: {json.dumps(families_report, sort_keys=True)}")

    receipt = {
        "status": "PASS",
        "owner_approved": False,
        "notice": RECEIPT_NOTICE,
        "stage": "stage1",
        "checker_sha256": _module_sha256(checker),
        "entry_sha256": _module_sha256(sys.modules[__name__]),
        "epsilon": checker.CANDIDATE_EPS_STR,
        "penalty": checker.RIDGE_PENALTY_STR,
        "inputs": {
            "matrix_sha256": verified_matrix_sha,
            "inventory_sha256": verified_inv_sha,
            "authorization_sha256": verified_auth_sha,
        },
        "registrations": auth_obj["registrations"],
        "families": families_report,
    }
    receipt_sha, _ = publish_receipt_once(output_path, receipt)
    return {"receipt_sha256": receipt_sha, "receipt": receipt}


def verify_stage2(
    *,
    matrix_path: Path,
    matrix_sha256: str,
    inventory_path: Path,
    inventory_sha256: str,
    fit_bundle_path: Path,
    fit_bundle_sha256: str,
    authorization_path: Path,
    authorization_sha256: str,
    reference_matrices: dict[str, list[dict[str, Any]]],
    output_path: Path,
) -> dict[str, Any]:
    """Verify Stage 2 fit bundle against independent reference solves and publish receipt."""
    matrix_obj, verified_matrix_sha, _ = read_strict_json_file(
        matrix_path, expected_sha256=matrix_sha256, require_canonical=True
    )
    inv_obj, verified_inv_sha, _ = read_strict_json_file(
        inventory_path, expected_sha256=inventory_sha256, require_canonical=True
    )
    bundle_obj, verified_bundle_sha, _ = read_strict_json_file(
        fit_bundle_path, expected_sha256=fit_bundle_sha256, require_canonical=True
    )
    auth_obj, verified_auth_sha, _ = read_strict_json_file(
        authorization_path, expected_sha256=authorization_sha256, require_canonical=True
    )

    auth_errs = _validate_authorization(
        auth_obj,
        stage="stage2",
        matrix_sha256=verified_matrix_sha,
        inventory_sha256=verified_inv_sha,
    )
    if auth_errs:
        raise CheckError("; ".join(auth_errs))

    if type(bundle_obj) is not dict:
        raise CheckError("fit_bundle must be a JSON object")
    if bundle_obj.get("matrix_sha256") != verified_matrix_sha:
        raise CheckError("fit_bundle.matrix_sha256 does not match Stage 1 matrix SHA-256")
    if bundle_obj.get("inventory_sha256") != verified_inv_sha:
        raise CheckError("fit_bundle.inventory_sha256 does not match Stage 1 inventory SHA-256")

    cand_fmap = _extract_family_map(matrix_obj, field="families", label="matrix")
    inv_fmap = _extract_family_map(inv_obj, field="families", label="inventory")
    fits_fmap = _extract_family_map(bundle_obj, field="fits", label="fit_bundle")
    if set(reference_matrices.keys()) != set(EXPECTED_FAMILIES):
        raise CheckError("reference_matrices must contain exact keys {'gemm', 'attention'}")

    families_report: dict[str, Any] = {}
    all_ok = True
    for fam in EXPECTED_FAMILIES:
        cand_s1 = cand_fmap[fam]
        ref_s1 = reference_matrices[fam]
        fam_bundle = fits_fmap[fam]
        if type(fam_bundle) is not dict:
            raise CheckError(f"fit_bundle.fits.{fam} must be a JSON object")

        entry_errs = validate_entry_rows(cand_s1, family=fam, label=f"cand.{fam}")
        ref_entry_errs = validate_entry_rows(ref_s1, family=fam, label=f"ref.{fam}")
        inv_errs = validate_row_inventory_alignment(cand_s1, inv_fmap[fam], family=fam)

        cand_s2 = attach_stage2_targets(cand_s1, fam_bundle.get("target"))
        ref_s2 = _attach_reference_targets(ref_s1)

        cmp_res = checker.compare_feature_matrices(cand_s2, ref_s2, family=fam, require_target=True)
        if not cmp_res["pass"] or entry_errs or ref_entry_errs or inv_errs:
            all_ok = False
            families_report[fam] = {
                "pass": False,
                "class_a": cmp_res,
                "class_b": None,
                "entry_errors": entry_errs + ref_entry_errs,
                "inventory_errors": inv_errs,
            }
            continue

        ref_fit = checker.solve_reference_decimal(ref_s2)
        cand_params = fam_bundle.get("parameters")
        ev_res = checker.evaluate_candidate_fit(cand_params, ref_fit)
        fam_ok = cmp_res["pass"] and ev_res["pass"]
        if not fam_ok:
            all_ok = False
        families_report[fam] = {
            "pass": fam_ok,
            "class_a": cmp_res,
            "class_b": ev_res,
            "entry_errors": [],
            "inventory_errors": [],
            "launch_ns_nonnegative_ok": True,
        }

    if not all_ok:
        raise CheckError(f"Stage 2 verification failed: {json.dumps(families_report, sort_keys=True)}")

    receipt = {
        "status": "PASS",
        "owner_approved": False,
        "notice": RECEIPT_NOTICE,
        "stage": "stage2",
        "checker_sha256": _module_sha256(checker),
        "entry_sha256": _module_sha256(sys.modules[__name__]),
        "epsilon": checker.CANDIDATE_EPS_STR,
        "penalty": checker.RIDGE_PENALTY_STR,
        "inputs": {
            "matrix_sha256": verified_matrix_sha,
            "inventory_sha256": verified_inv_sha,
            "fit_bundle_sha256": verified_bundle_sha,
            "authorization_sha256": verified_auth_sha,
        },
        "registrations": auth_obj["registrations"],
        "families": families_report,
    }
    receipt_sha, _ = publish_receipt_once(output_path, receipt)
    return {"receipt_sha256": receipt_sha, "receipt": receipt}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m validation.v03_check_fit",
        description="Independent file entry point for v0.3 historical baseline fit checking.",
    )
    sub = parser.add_subparsers(dest="stage", required=True)
    for stage_name in ("stage1", "stage2"):
        p = sub.add_parser(stage_name)
        p.add_argument("--matrix", required=True, type=Path)
        p.add_argument("--matrix-sha256", required=True)
        p.add_argument("--inventory", required=True, type=Path)
        p.add_argument("--inventory-sha256", required=True)
        p.add_argument("--authorization", required=True, type=Path)
        p.add_argument("--authorization-sha256", required=True)
        if stage_name == "stage2":
            p.add_argument("--fit-bundle", required=True, type=Path)
            p.add_argument("--fit-bundle-sha256", required=True)
        p.add_argument("--output", required=True, type=Path)
    return parser


def main(
    argv: list[str] | None = None,
    *,
    reference_builder: Callable[[], dict[str, list[dict[str, Any]]]] | None = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if reference_builder is None:
        print(
            "ERROR: Independent historical reference builder is pending registration alignment.",
            file=sys.stderr,
        )
        return 2
    try:
        ref_matrices = reference_builder()
        if args.stage == "stage1":
            verify_stage1(
                matrix_path=args.matrix,
                matrix_sha256=args.matrix_sha256,
                inventory_path=args.inventory,
                inventory_sha256=args.inventory_sha256,
                authorization_path=args.authorization,
                authorization_sha256=args.authorization_sha256,
                reference_matrices=ref_matrices,
                output_path=args.output,
            )
        else:
            verify_stage2(
                matrix_path=args.matrix,
                matrix_sha256=args.matrix_sha256,
                inventory_path=args.inventory,
                inventory_sha256=args.inventory_sha256,
                fit_bundle_path=args.fit_bundle,
                fit_bundle_sha256=args.fit_bundle_sha256,
                authorization_path=args.authorization,
                authorization_sha256=args.authorization_sha256,
                reference_matrices=ref_matrices,
                output_path=args.output,
            )
    except (CheckError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

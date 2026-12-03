"""Core reader and artifact builder for pre-opening GB10 near-L2 geometry diagnostics."""

import base64
import hashlib
import os
from pathlib import Path, PurePosixPath

from validation.holdout import sha256
from validation.provenance import REPO_ROOT
from validation.v02_inputs import TARGETS
from validation.v02_score import CACHES, require_digest
from validation.v03_archives import checked_ir_bindings
from validation.v03_artifacts import (
    canonical_json,
    open_archive,
    open_directory,
    private_path,
    publish_exclusive,
    read_canonical,
    read_private_file,
    strict_json,
)
from validation.v03_geometry import (
    DIAGNOSTIC_SOURCES,
    GEOMETRY_ARTIFACT_NAME,
    HIGH_BYTES,
    LOW_BYTES,
    NEAR_L2_29,
    UNCOMPUTABLE_REASON,
    diagnostic_source_digests,
    official_ir_unavailable,
    resident_wave_triplet,
    verify_geometry,
)
from validation.v03_ldmatrix import canonical_ir
from validation.v03_plan import (
    DEVICES,
    FAMILIES,
    git,
    read_published,
    require_reviewed_code,
)
from validation.v03_score import (
    PREDICTION_PROFILES,
    SCORE_APPROVAL,
    TAG,
    published_tag_revision,
    verify_prediction_profiles,
    verify_score_approval,
)
from validation.v03_toolchain import WheelPin, formal_build, verify_imports

U64_MAX = (1 << 64) - 1
CORE_WHEEL_KEYS = frozenset({"distribution", "version", "archive", "root", "modules"})


def _strict_json_object(raw, label):
    record = strict_json(raw)
    if type(record) is not dict:
        raise ValueError(f"{label}: expected a JSON object")
    return record


def _urlsafe_sha256(raw):
    return base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).rstrip(b"=").decode("ascii")


def _checked_core_wheel_modules(rows):
    if (
        type(rows) is not list
        or not rows
        or any(
            type(row) is not list
            or len(row) != 2
            or not isinstance(row[0], str)
            or not row[0]
            or not isinstance(row[1], str)
            or not row[1]
            for row in rows
        )
    ):
        raise ValueError("Core wheel modules must be non-empty [import_name, member] pairs")
    names = [row[0] for row in rows]
    if len(set(names)) != len(names):
        raise ValueError("Core wheel module names must be unique")
    if "virtualgpu._core" not in names:
        raise ValueError("Core wheel modules must bind virtualgpu._core")
    return tuple((row[0], row[1]) for row in rows)


def verify_geometry_core_wheel(
    core_wheel,
    expected_wheel_sha256,
    core,
    revision,
    read_tagged_file,
    *,
    modules=None,
    import_paths=None,
    expected_import_paths=None,
):
    """Verify the approved core wheel archive, members, RECORD, unpacked tree, and loaded _core."""
    require_digest(expected_wheel_sha256, "Core wheel")
    if type(core_wheel) is not dict or set(core_wheel) != CORE_WHEEL_KEYS:
        raise ValueError("Core wheel binding must contain the exact five registered keys")
    distribution = core_wheel["distribution"]
    version = core_wheel["version"]
    archive = core_wheel["archive"]
    root = core_wheel["root"]
    if (
        not isinstance(distribution, str)
        or not distribution.strip()
        or not isinstance(version, str)
        or not version.strip()
    ):
        raise ValueError("Core wheel distribution and version must be non-empty strings")
    if not private_path(archive) or not private_path(root):
        raise ValueError("Core wheel archive and root must be canonical private paths")
    module_files = _checked_core_wheel_modules(core_wheel["modules"])

    archive_raw = read_private_file(archive)
    if sha256(archive_raw) != expected_wheel_sha256:
        raise ValueError("Wheel archive SHA-256 mismatch")
    root_fd = open_directory(root)
    os.close(root_fd)

    pin = WheelPin(
        archive=Path(archive),
        sha256=expected_wheel_sha256,
        root=Path(root),
        distribution=distribution,
        version=version,
        module_files=module_files,
    )
    members = pin.verify()

    for member in members:
        top = PurePosixPath(member).parts[0]
        if top == "validation" or top.startswith("validation."):
            raise ValueError("Approved core wheel must not contain a validation package or module")

    if "virtualgpu/__init__.py" not in members:
        raise ValueError("Approved core wheel must include virtualgpu/__init__.py")
    virtualgpu_py = sorted(
        member
        for member in members
        if PurePosixPath(member).parts[0] == "virtualgpu" and member.endswith(".py")
    )
    for member in virtualgpu_py:
        tagged_bytes = read_tagged_file(revision, f"python/{member}")
        if members[member][0] != _urlsafe_sha256(tagged_bytes):
            raise ValueError(f"Wheel Python source differs from tagged python/{member}")

    core_member = dict(module_files)["virtualgpu._core"]
    if PurePosixPath(core_member).parts[0] != "virtualgpu":
        raise ValueError("Core wheel virtualgpu._core must reside under virtualgpu/")
    expected_core_file = str(Path(root) / core_member)
    if getattr(core, "__file__", None) != expected_core_file:
        raise ValueError("Loaded virtualgpu._core file differs from the verified core wheel")
    with open_archive(root, core_member) as (stream, _):
        core_bytes = stream.read()
    if _urlsafe_sha256(core_bytes) != members[core_member][0]:
        raise ValueError("Loaded virtualgpu._core bytes differ from the verified core wheel")

    build_info = getattr(core, "build_info", None)
    if not callable(build_info):
        raise ValueError("Loaded virtualgpu._core lacks callable build_info()")
    build = formal_build(build_info(), revision)

    if modules is not None or import_paths is not None or expected_import_paths is not None:
        if modules is None or import_paths is None or expected_import_paths is None:
            raise ValueError(
                "Import verification requires modules, import_paths, and expected_import_paths"
            )
        if modules.get("virtualgpu._core") is not core:
            raise ValueError("Loaded virtualgpu._core module differs from sys.modules binding")
        verify_imports((pin,), modules, import_paths, expected_import_paths)

    return {
        "distribution": distribution,
        "version": version,
        "wheel_sha256": expected_wheel_sha256,
        "core_member": core_member,
        "core_file": expected_core_file,
        "core_sha256": sha256(core_bytes),
        "build": build,
        "members": members,
    }


def read_canonical_ir_file(root, digest):
    """Read root/ir/<sha256>.json without symlinks, verifying digest and canonical bytes."""
    require_digest(digest, "Official IR")
    relative = f"ir/{digest}.json"
    with open_archive(root, relative) as (stream, _):
        raw = stream.read()
    if sha256(raw) != digest:
        raise ValueError(f"{relative}: official IR SHA-256 mismatch")
    parsed = _strict_json_object(raw, relative)
    if canonical_ir(parsed) != raw:
        raise ValueError(f"{relative}: official IR bytes are not canonical")
    return raw.decode()


def read_official_archive(root, relative, expected_sha256, *, canonical=False):
    """Open the official forecast archive once, verify its digest, and parse strictly."""
    require_digest(expected_sha256, "Official predictions")
    with open_archive(root, relative) as (stream, _):
        raw = stream.read()
    if sha256(raw) != expected_sha256:
        raise ValueError("Official predictions archive SHA-256 mismatch")
    if canonical:
        record = read_canonical(raw)
        if type(record) is not dict:
            raise ValueError(f"{relative}: expected a JSON object")
        return record
    return _strict_json_object(raw, relative)


def verify_diagnostic_sources(revision, read_tagged_file, repo_root=REPO_ROOT):
    """Hash DIAGNOSTIC_SOURCES at the tag and verify identical bytes in the checkout."""
    tagged = diagnostic_source_digests(revision, read_tagged_file)
    if set(tagged) != set(DIAGNOSTIC_SOURCES):
        raise ValueError("Incomplete tagged near-L2 diagnostic sources")
    for path, digest in tagged.items():
        require_digest(digest, "Near-L2 source")
        with open_archive(repo_root, path) as (stream, _):
            working = stream.read()
        if sha256(working) != digest:
            raise ValueError(f"{path}: working tree source differs from tagged {revision}")
    return tagged


def verify_diagnostic_checkout(
    main,
    release,
    release_sha,
    core,
    core_wheel,
    wheel_sha256,
    repo_root=REPO_ROOT,
):
    """Verify tag, approval, core wheel and build identity, GB10 profile, and diagnostic sources."""
    revision = published_tag_revision()
    approval, approval_sha = read_published(main, SCORE_APPROVAL, "score_approved")
    identity = {
        "score_approval_sha256": approval_sha,
        "score_code_commit": approval["score_code_commit"],
        "profiles": approval["profiles"],
    }
    score_commit = verify_score_approval(main, identity, release, release_sha, revision)
    if require_reviewed_code(score_commit, capture=False) != revision:
        raise ValueError("Generate geometry only from the clean published v0.3-final checkout")
    verify_prediction_profiles(revision, identity["profiles"])

    def read_tagged(commit, path):
        return git("show", f"{commit}:{path}")

    wheel_check = verify_geometry_core_wheel(
        core_wheel,
        wheel_sha256,
        core,
        revision,
        read_tagged,
    )
    build = wheel_check["build"]
    tag_object = git("rev-parse", f"refs/tags/{TAG}").decode().strip()

    profile_path, profile_sha = PREDICTION_PROFILES["gb10"]
    profile_raw = read_tagged(revision, profile_path)
    if sha256(profile_raw) != profile_sha:
        raise ValueError("gb10: tagged prediction profile digest mismatch")
    _strict_json_object(profile_raw, profile_path)

    sources = verify_diagnostic_sources(revision, read_tagged, repo_root=repo_root)
    return {
        "revision": revision,
        "tag_object": tag_object,
        "build": build,
        "wheel_sha256": wheel_sha256,
        "score_approval_sha256": approval_sha,
        "score_code_commit": score_commit,
        "profiles": identity["profiles"],
        "gb10_profile_text": profile_raw.decode(),
        "gb10_profile_sha256": profile_sha,
        "diagnostic_sources_sha256": sources,
    }


def _inventory(inputs):
    return {
        f"{device}-{family}": {
            case["case_id"]: case for case in inputs[family]["devices"][device]["cases"]
        }
        for device in DEVICES
        for family in FAMILIES
    }


def verify_official_archive_bindings(official, checkout, inputs, release_inputs):
    """Check official archive identity and full IR index coverage against the plan."""
    expected = {
        "role": "official",
        "id": "official",
        "revision": checkout["revision"],
        "tag_object": checkout["tag_object"],
        "build": checkout["build"],
        "prediction_code_commit": checkout["score_code_commit"],
        "profiles": checkout["profiles"],
        "inputs": release_inputs,
    }
    for key, value in expected.items():
        if official.get(key) != value:
            raise ValueError(f"Official archive {key} differs from the checked freeze inputs")
    formal_build(official.get("build"), checkout["revision"])
    ir_index = official.get("ir")
    if not isinstance(ir_index, dict):
        raise ValueError("Official archive lacks an IR index")
    checked_ir_bindings(ir_index, _inventory(inputs))


def _validate_diagnostic_output(result, expected_cache):
    if not isinstance(result, dict):
        raise ValueError("Diagnostic entry point must return a dict")
    if result.get("l2_state") != expected_cache:
        raise ValueError(
            f"Diagnostic cache state mismatch: expected {expected_cache!r}, "
            f"got {result.get('l2_state')!r}"
        )
    status = result.get("status")
    if status == "ok":
        if set(result) != {"l2_state", "status", "w1_peak_bytes", "w2_total_read_bytes"}:
            raise ValueError("Unexpected keys in ok L2 geometry diagnostic output")
        metrics = {}
        for key, field in (("w1", "w1_peak_bytes"), ("w2", "w2_total_read_bytes")):
            value = result[field]
            if type(value) is not int or not 0 <= value <= U64_MAX:
                raise ValueError(f"Invalid {field} byte count in L2 geometry diagnostic output")
            metrics[key] = {"status": "ok", "bytes": value}
        return metrics
    if status == "unsupported":
        if set(result) != {"l2_state", "status", "reason"}:
            raise ValueError("Unexpected keys in unsupported L2 geometry diagnostic output")
        reason = result["reason"]
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Diagnostic unsupported output requires a non-empty reason")
        mapped = "uncomputable" if reason == UNCOMPUTABLE_REASON else "unsupported"
        return {
            "w1": {"status": mapped, "reason": reason},
            "w2": {"status": mapped, "reason": reason},
        }
    raise ValueError(f"Unknown L2 geometry diagnostic status: {status!r}")


def _resident_wave_summary(inputs):
    return resident_wave_triplet(inputs)


def build_geometry_artifact(
    root,
    official,
    official_predictions_sha256,
    inputs,
    release_inputs,
    checkout,
    diagnose_fn,
):
    """Compute the full GB10 near-L2 geometry artifact from official archived IR files."""
    require_digest(official_predictions_sha256, "Official predictions")
    sources = checkout["diagnostic_sources_sha256"]
    if set(sources) != set(DIAGNOSTIC_SOURCES):
        raise ValueError("Incomplete tagged near-L2 diagnostic sources")
    for digest in sources.values():
        require_digest(digest, "Near-L2 source")
    verify_official_archive_bindings(official, checkout, inputs, release_inputs)

    profile_text = checkout["gb10_profile_text"]
    profile_sha = checkout["gb10_profile_sha256"]
    if sha256(profile_text.encode()) != profile_sha:
        raise ValueError("gb10: profile text does not match its bound SHA-256")
    if checkout["profiles"]["gb10"]["sha256"] != profile_sha:
        raise ValueError("gb10: profile SHA-256 differs from approved profile bindings")

    triplet = _resident_wave_summary(inputs)
    rows = {}
    hits = []

    for family in FAMILIES:
        cohort = f"gb10-{family}"
        family_rows = {}
        for case in inputs[family]["devices"]["gb10"]["cases"]:
            case_id = case["case_id"]
            case_rows = {}
            official_case_ir = official["ir"][cohort][case_id]
            for config_id in sorted(case["config_ids"]):
                ir_record = official_case_ir[config_id]
                if ir_record["status"] != "ok":
                    unavailable = official_ir_unavailable(ir_record)
                    config_rows = {
                        cache: {"w1": dict(unavailable), "w2": dict(unavailable)}
                        for cache in CACHES
                    }
                else:
                    ir_text = read_canonical_ir_file(root, ir_record["sha256"])
                    config_rows = {}
                    for cache in CACHES:
                        raw_result = diagnose_fn(ir_text, profile_text, cache)
                        config_rows[cache] = _validate_diagnostic_output(raw_result, cache)
                for cache in CACHES:
                    for metric in ("w1", "w2"):
                        entry = config_rows[cache][metric]
                        if entry["status"] == "ok" and LOW_BYTES <= entry["bytes"] <= HIGH_BYTES:
                            hits.append(
                                {
                                    "family": family,
                                    "case_id": case_id,
                                    "config_id": config_id,
                                    "cache": cache,
                                    "metric": metric,
                                }
                            )
                case_rows[config_id] = config_rows
            family_rows[case_id] = case_rows
        rows[family] = family_rows

    artifact = {
        "inputs": {
            "revision": checkout["revision"],
            "target": TARGETS["gb10"],
            "diagnostic_sources_sha256": dict(sources),
            "manifests": {family: release_inputs[family] for family in FAMILIES},
            "aot_sha256": release_inputs["aot"],
            "ir_index_sha256": sha256(canonical_ir(official["ir"])),
            "profile_sha256": profile_sha,
            "official_predictions_sha256": official_predictions_sha256,
        },
        "rows": rows,
        "result_sha256": sha256(canonical_ir(rows)),
        "configuration_counts": {
            family: sum(map(len, cases.values())) for family, cases in rows.items()
        },
        "w1_w2_hits": hits,
        "resident_wave": triplet,
        "near_l2_issue_29": NEAR_L2_29,
    }
    freeze_view = {
        "revision": checkout["revision"],
        "profiles": checkout["profiles"],
        "predictions": {"sha256": official_predictions_sha256},
    }
    return verify_geometry(artifact, freeze_view, inputs, release_inputs, official, sources)


def publish_geometry_artifact(root, artifact, filename=GEOMETRY_ARTIFACT_NAME):
    """Publish a canonical geometry artifact exclusively inside a verified output root."""
    raw = canonical_json(artifact)
    root.recheck()
    publish_exclusive(root.descriptor, filename, raw)
    return {"path": filename, "sha256": sha256(raw)}


def write_geometry_artifact(destination, artifact):
    """Write a canonical JSON geometry payload once via no-follow descriptors and publish_exclusive.

    Uses v03_artifacts canonical_json, open_directory, and publish_exclusive without overwriting
    existing destinations or following parent symlinks. Callers must verify the artifact before
    writing; full formal entry orchestration is completed in phase 2.
    """
    dest = os.fspath(destination)
    if not private_path(dest):
        raise ValueError("Geometry destination must be a canonical private path")
    parent, _, name = dest.rpartition("/")
    if not parent:
        raise ValueError("Geometry destination must be inside a directory")
    raw = canonical_json(artifact)
    directory = open_directory(parent)
    try:
        publish_exclusive(directory, name, raw)
    finally:
        os.close(directory)

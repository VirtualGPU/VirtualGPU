"""Generate and verify the pre-opening GB10 near-L2 geometry artifact."""

import argparse
import json
from pathlib import Path

from validation.holdout import sha256
from validation.provenance import REPO_ROOT, require_formal_build
from validation.v02_inputs import TARGETS
from validation.v02_score import CACHES, require_digest, require_timestamp
from validation.v03_archives import checked_ir_bindings
from validation.v03_artifacts import (
    open_archive,
    publish_result,
    require_hard_links,
    reserve_attempt,
    unique_object,
)
from validation.v03_geometry import (
    DIAGNOSTIC_SOURCES,
    HIGH_BYTES,
    LOW_BYTES,
    NEAR_L2_29,
    RESIDENT_WAVE,
    diagnostic_source_digests,
    verify_geometry,
)
from validation.v03_ldmatrix import canonical_ir
from validation.v03_plan import (
    DEVICES,
    FAMILIES,
    git,
    load_plan,
    published_main,
    read_published,
    require_reviewed_code,
)
from validation.v03_score import (
    PREDICTION_PROFILES,
    SCORE_APPROVAL,
    TAG,
    published_tag_revision,
    require_tagged_core,
    verify_prediction_profiles,
    verify_score_approval,
)

AUTHORIZATION_STATUS = "near_l2_authorized"
UNCOMPUTABLE_REASON = "L2 geometry requires inline strided access maps"
U64_MAX = (1 << 64) - 1


def _reject_non_finite(token):
    raise ValueError(f"Non-finite JSON constant: {token}")


def _parse_strict_json(raw, label):
    try:
        text = raw.decode()
    except UnicodeDecodeError as error:
        raise ValueError(f"{label}: invalid UTF-8 JSON") from error
    record = json.loads(
        text,
        object_pairs_hook=unique_object,
        parse_constant=_reject_non_finite,
    )
    if not isinstance(record, dict):
        raise ValueError(f"{label}: expected a JSON object")
    return record


def read_canonical_ir_file(root, digest):
    """Read root/ir/<sha256>.json without symlinks, verifying digest and canonical bytes."""
    require_digest(digest, "Official IR")
    relative = f"ir/{digest}.json"
    with open_archive(root, relative) as (stream, _):
        raw = stream.read()
    if sha256(raw) != digest:
        raise ValueError(f"{relative}: official IR SHA-256 mismatch")
    parsed = _parse_strict_json(raw, relative)
    if canonical_ir(parsed) != raw:
        raise ValueError(f"{relative}: official IR bytes are not canonical")
    return raw.decode()


def read_official_archive(root, relative, expected_sha256):
    """Open the official forecast archive once, verify its digest, and parse strictly."""
    require_digest(expected_sha256, "Official predictions")
    with open_archive(root, relative) as (stream, _):
        raw = stream.read()
    if sha256(raw) != expected_sha256:
        raise ValueError("Official predictions archive SHA-256 mismatch")
    return _parse_strict_json(raw, relative)


def verify_authorization(root, relative, expected):
    """Verify the separate post-tag authorization record for geometry generation."""
    with open_archive(root, relative) as (stream, _):
        raw = stream.read()
    record = _parse_strict_json(raw, relative)
    if record.get("status") != AUTHORIZATION_STATUS:
        raise ValueError(f"{relative}: expected {AUTHORIZATION_STATUS}")
    require_timestamp(record.get("timestamp_utc"), "Near-L2 authorization")
    for field, value in expected.items():
        if record.get(field) != value:
            raise ValueError(f"{relative}: authorization {field} differs from the checked inputs")
    return record, sha256(raw)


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


def verify_diagnostic_checkout(main, release, release_sha, core, repo_root=REPO_ROOT):
    """Verify tag, approval, formal build, GB10 profile, and diagnostic source digests."""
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
    require_tagged_core(core, revision)
    build = core.build_info()
    require_formal_build(build, revision, "Near-L2 diagnostic core")
    tag_object = git("rev-parse", f"refs/tags/{TAG}").decode().strip()

    profile_path, profile_sha = PREDICTION_PROFILES["gb10"]
    profile_raw = git("show", f"{revision}:{profile_path}")
    if sha256(profile_raw) != profile_sha:
        raise ValueError("gb10: tagged prediction profile digest mismatch")
    _parse_strict_json(profile_raw, profile_path)

    sources = verify_diagnostic_sources(
        revision,
        lambda commit, path: git("show", f"{commit}:{path}"),
        repo_root=repo_root,
    )
    return {
        "revision": revision,
        "tag_object": tag_object,
        "build": build,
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
    require_formal_build(official.get("build"), checkout["revision"], "Official archive")
    ir_index = official.get("ir")
    if not isinstance(ir_index, dict):
        raise ValueError("Official archive lacks an IR index")
    checked_ir_bindings(ir_index, _inventory(inputs))


def _format_reason(reason):
    if isinstance(reason, str):
        text = reason.strip()
        if text:
            return text
        raise ValueError("Unavailable geometry reason must be non-empty")
    if isinstance(reason, (list, dict)) and reason:
        return json.dumps(reason, sort_keys=True, separators=(",", ":"), allow_nan=False)
    raise ValueError("Unavailable geometry reason must be a non-empty string or structure")


def _unavailable_from_ir_record(ir_record):
    status = ir_record.get("status")
    if status == "unsupported":
        return {"status": "unsupported", "reason": _format_reason(ir_record.get("reason"))}
    if status == "failed":
        stage = ir_record.get("stage")
        reason = _format_reason(ir_record.get("reason"))
        if isinstance(stage, str) and stage.strip():
            return {"status": "missing", "reason": f"official IR missing ({stage}): {reason}"}
        return {"status": "missing", "reason": f"official IR missing: {reason}"}
    raise ValueError(f"Unsupported official IR status for geometry: {status!r}")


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
        if not isinstance(reason, str) or not reason:
            raise ValueError("Diagnostic unsupported output requires a non-empty reason")
        mapped = "uncomputable" if reason == UNCOMPUTABLE_REASON else "unsupported"
        return {
            "w1": {"status": mapped, "reason": reason},
            "w2": {"status": mapped, "reason": reason},
        }
    raise ValueError(f"Unknown L2 geometry diagnostic status: {status!r}")


def _resident_wave_summary(inputs):
    cases = inputs["aot"]["cohorts"]["gb10-gemm"]["cases"]
    triplet = {key: cases[key]["wave_reference"] for key in RESIDENT_WAVE}
    if any(
        triplet[key]["ctas"] != count or triplet[key]["full_wave_capacity"] != 96
        for key, count in RESIDENT_WAVE.items()
    ):
        raise ValueError("Public AOT audit differs from the registered resident-wave triplet")
    return triplet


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
    seen_ir = {}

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
                    unavailable = _unavailable_from_ir_record(ir_record)
                    config_rows = {
                        cache: {"w1": dict(unavailable), "w2": dict(unavailable)}
                        for cache in CACHES
                    }
                else:
                    digest = ir_record["sha256"]
                    ir_text = read_canonical_ir_file(root, digest)
                    previous = seen_ir.get(digest)
                    if previous is not None and previous != ir_text:
                        raise ValueError(f"ir/{digest}.json changed during diagnostic run")
                    seen_ir[digest] = ir_text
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
        "configuration_counts": {family: sum(map(len, cases.values())) for family, cases in rows.items()},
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


def generate_geometry_artifact(
    root,
    official_path,
    official_predictions_sha256,
    output,
    authorization_path,
    main,
    release,
    release_sha,
    inputs,
    core,
    repo_root=REPO_ROOT,
):
    """Run the full checked geometry generation and publish once without overwrite."""
    require_digest(official_predictions_sha256, "Official predictions")
    output = Path(output).absolute()
    marker = output.parent / f".v03-near-l2-{official_predictions_sha256}.started.json"
    if output.exists():
        raise FileExistsError(output)
    if marker.exists():
        raise FileExistsError(marker)
    if output.resolve() == marker.resolve():
        raise ValueError("Output path must differ from the attempt marker")

    checkout = verify_diagnostic_checkout(main, release, release_sha, core, repo_root=repo_root)
    _, auth_sha = verify_authorization(
        root,
        authorization_path,
        {
            "revision": checkout["revision"],
            "tag_object": checkout["tag_object"],
            "official_predictions_sha256": official_predictions_sha256,
            "profile_sha256": checkout["gb10_profile_sha256"],
        },
    )
    official = read_official_archive(root, official_path, official_predictions_sha256)
    verify_official_archive_bindings(official, checkout, inputs, release["inputs"])

    require_hard_links(output.parent)
    reserve_attempt(
        marker,
        {
            "revision": checkout["revision"],
            "tag_object": checkout["tag_object"],
            "release_sha256": release_sha,
            "score_approval_sha256": checkout["score_approval_sha256"],
            "authorization_sha256": auth_sha,
            "official_predictions_sha256": official_predictions_sha256,
            "profile_sha256": checkout["gb10_profile_sha256"],
            "output": str(output),
        },
    )
    artifact = build_geometry_artifact(
        root,
        official,
        official_predictions_sha256,
        inputs,
        release["inputs"],
        checkout,
        core.diagnose_l2_geometry,
    )
    publish_result(output, artifact)
    return artifact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Archive root holding official archive and ir/")
    parser.add_argument("official_path", help="Canonical relative path to the official archive")
    parser.add_argument("official_sha256", help="Expected SHA-256 of the official archive")
    parser.add_argument("authorization", help="Canonical relative path to the authorization JSON")
    parser.add_argument("output", type=Path, help="Unused destination path for geometry artifact")
    args = parser.parse_args()

    main_revision = published_main()
    release, release_sha, inputs = load_plan(main_revision)
    from virtualgpu import _core

    generate_geometry_artifact(
        args.root.resolve(),
        args.official_path,
        args.official_sha256,
        args.output,
        args.authorization,
        main_revision,
        release,
        release_sha,
        inputs,
        _core,
    )


if __name__ == "__main__":
    main()

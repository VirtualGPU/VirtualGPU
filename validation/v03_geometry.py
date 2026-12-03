"""Validate the independent pre-opening GB10 geometry artifact."""

import json
import re

from validation.holdout import sha256
from validation.v02_inputs import TARGETS
from validation.v03_approvals import (
    AuthorityError,
    Run,
    checked_identity,
    publish_index,
    read_run,
    require_bound_run,
    require_stage_timestamp,
    reserve_marker,
)
from validation.v03_artifacts import open_archive, read_canonical, read_regular, strict_json
from validation.v03_ldmatrix import canonical_ir

CACHES = ("warm", "cold")
FAMILIES = ("gemm", "attention")
SHARED_FAILURE_STAGES = frozenset({"capture_aot", "frozen_frontend", "artifact_match"})
_DIGEST_RE = re.compile(r"[0-9a-f]{64}")


def require_digest(value, label):
    if type(value) is not str or _DIGEST_RE.fullmatch(value) is None:
        raise ValueError(f"{label}: expected a 64-character lowercase SHA-256 digest")
    return value


GEOMETRY_ARTIFACT_NAME = "v03-near-l2-geometry.json"
OFFICIAL_PREDICTIONS_NAME = "v03-predictions.json"
FIT_BUNDLE_NAME = "v03-fit-bundle.json"
FIT_ENVIRONMENT_RECEIPT_NAME = "v03-fit-environment-receipt.json"
STAGE2_RECEIPT_NAME = "v03-fit-stage2-receipt.json"
FIT_BUNDLE_KEYS = frozenset(
    {
        "identity",
        "historical_inputs_sha256",
        "fit_code_sha256",
        "matrix",
        "row_inventory",
        "environment_receipt",
        "build_receipt",
        "sources",
        "settings",
        "fits",
    }
)
STAGE2_RECEIPT_KEYS = frozenset(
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
)
GEOMETRY_TOP_LEVEL_KEYS = frozenset(
    {
        "inputs",
        "result_sha256",
        "rows",
        "configuration_counts",
        "w1_w2_hits",
        "resident_wave",
        "near_l2_issue_29",
    }
)
WAVE_REFERENCE_KEYS = frozenset(
    {"config_id", "ctas", "full_wave_capacity", "resident_ctas_per_sm", "resources"}
)
WAVE_RESOURCE_KEYS = frozenset({"registers_per_thread", "static_smem_bytes"})
DIAGNOSTIC_SOURCES = (
    "crates/vgpu-core/src/from_ir.rs",
    "crates/vgpu-core/src/l2/mod.rs",
    "crates/vgpu-core/src/python.rs",
    "validation/v03_near_l2_diagnostic.py",
)
UNCOMPUTABLE_REASON = "L2 geometry requires inline strided access maps"
LOW_BYTES = 18 * 1024**2
HIGH_BYTES = 30 * 1024**2
NOT_AVAILABLE = {"missing", "unsupported", "uncomputable"}
RESIDENT_WAVE = {
    "v03-gb10-wave-below": 95,
    "v03-gb10-wave-exact": 96,
    "v03-gb10-wave-above": 97,
}
NEAR_L2_29 = {
    "rtx4070-gemm": {"v03-rtx4070-mask-mnk-small": 32.3, "v03-rtx4070-decode-small": 38.1},
    "rtx4070-attention": {
        "b2-q16-kv16-s2688-d128-full": 42.0,
        "b1-q24-kv24-s3840-d128-causal": 45.0,
    },
    "gb10-attention": {"b2-q12-kv12-s2176-d128-full": 25.5, "b2-q32-kv8-s2563-d128-causal": 20.0},
}


def diagnostic_source_digests(revision, read_tagged_file):
    return {path: sha256(read_tagged_file(revision, path)) for path in DIAGNOSTIC_SOURCES}


def checked_wave_reference(record):
    """Validate one complete WaveReference object without hard-coding resource values."""
    if type(record) is not dict or set(record) != WAVE_REFERENCE_KEYS:
        raise ValueError("WaveReference must contain the exact five registered keys")
    if not isinstance(record["config_id"], str) or not record["config_id"].strip():
        raise ValueError("WaveReference config_id must be a non-empty string")
    for field in ("ctas", "full_wave_capacity", "resident_ctas_per_sm"):
        if type(record[field]) is not int:
            raise ValueError(f"WaveReference {field} must be an integer")
    resources = record["resources"]
    if type(resources) is not dict or set(resources) != WAVE_RESOURCE_KEYS:
        raise ValueError("WaveReference resources must contain the exact two registered keys")
    for field in ("registers_per_thread", "static_smem_bytes"):
        if type(resources[field]) is not int:
            raise ValueError(f"WaveReference resources.{field} must be an integer")
    return record


def resident_wave_triplet(inputs):
    """Extract and validate the complete public AOT wave_reference triplet."""
    cases = inputs["aot"]["cohorts"]["gb10-gemm"]["cases"]
    triplet = {}
    for key, count in RESIDENT_WAVE.items():
        case = cases.get(key)
        if type(case) is not dict or "wave_reference" not in case:
            raise ValueError("Public AOT audit lacks a registered resident-wave case")
        record = checked_wave_reference(case["wave_reference"])
        if record["ctas"] != count or record["full_wave_capacity"] != 96:
            raise ValueError("Public AOT audit differs from the registered resident-wave triplet")
        triplet[key] = record
    return triplet


def _format_official_reason(reason):
    if isinstance(reason, str):
        if reason.strip():
            return reason
        raise ValueError("Official IR unavailable reason must be non-empty")
    if isinstance(reason, (list, dict)) and reason:
        return json.dumps(reason, sort_keys=True, separators=(",", ":"), allow_nan=False)
    raise ValueError("Official IR unavailable reason must be a non-empty string or structure")


def official_ir_unavailable(ir_record):
    """Map a non-ok official IR binding to its unique expected geometry metric record."""
    if type(ir_record) is not dict:
        raise ValueError("Official IR binding must be a JSON object")
    status = ir_record.get("status")
    if status == "unsupported":
        return {"status": "unsupported", "reason": _format_official_reason(ir_record.get("reason"))}
    if status == "failed":
        stage = ir_record.get("stage")
        if not isinstance(stage, str) or stage not in SHARED_FAILURE_STAGES:
            raise ValueError("Official IR failure must name a registered failure stage")
        reason = ir_record.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Official IR failure must carry a non-empty string reason")
        return {"status": "missing", "reason": f"official IR missing ({stage}): {reason}"}
    raise ValueError(f"Unsupported official IR status for geometry: {status!r}")


def _metric(entry):
    if type(entry) is not dict or "status" not in entry:
        raise ValueError("Expected an explicit geometry metric object")
    status = entry["status"]
    if status == "ok":
        if (
            set(entry) != {"status", "bytes"}
            or type(entry["bytes"]) is not int
            or not 0 <= entry["bytes"] < 2**64
        ):
            raise ValueError("Invalid GB10 model-footprint byte count")
        return LOW_BYTES <= entry["bytes"] <= HIGH_BYTES
    if (
        status not in NOT_AVAILABLE
        or set(entry) != {"status", "reason"}
        or not isinstance(entry["reason"], str)
        or not entry["reason"].strip()
    ):
        raise ValueError("Expected an explicit unavailable geometry reason")
    return False


def _validate_cache_pair(metrics, ir):
    if type(metrics) is not dict or set(metrics) != {"w1", "w2"}:
        raise ValueError("Both model footprints must be reported explicitly")
    in_band = {metric: _metric(metrics[metric]) for metric in ("w1", "w2")}
    w1, w2 = metrics["w1"], metrics["w2"]
    if ir["status"] != "ok":
        if w1["status"] == "ok" or w2["status"] == "ok":
            raise ValueError("Geometry reports bytes without a matched official IR")
        expected = official_ir_unavailable(ir)
        if w1 != expected or w2 != expected:
            raise ValueError("Geometry unavailable status differs from the official IR record")
        return in_band
    if w1["status"] == "missing" or w2["status"] == "missing":
        raise ValueError("Geometry cannot mark a matched official IR as missing")
    if w1["status"] == "ok" and w2["status"] == "ok":
        return in_band
    if w1["status"] == "ok" or w2["status"] == "ok":
        raise ValueError("Geometry W1 and W2 cannot disagree on availability for one cache regime")
    if w1 != w2:
        raise ValueError("Geometry W1 and W2 must share the same unavailable status and reason")
    if w1["status"] == "uncomputable" and w1["reason"] != UNCOMPUTABLE_REASON:
        raise ValueError("Geometry uncomputable status requires the inline strided access reason")
    if w1["status"] == "unsupported" and w1["reason"] == UNCOMPUTABLE_REASON:
        raise ValueError("Inline strided access limitation must be classified as uncomputable")
    return in_band


def _coverage(rows, inputs, official_ir):
    if type(rows) is not dict:
        raise ValueError("Geometry rows must be a JSON object")
    expected = {
        family: {
            case["case_id"]: set(case["config_ids"])
            for case in inputs[family]["devices"]["gb10"]["cases"]
        }
        for family in FAMILIES
    }
    if rows.keys() != expected.keys():
        raise ValueError("Geometry must cover both GB10 families")
    result = []
    for family, cases in expected.items():
        if type(rows[family]) is not dict or rows[family].keys() != cases.keys():
            raise ValueError("Geometry case coverage differs from the manifest")
        for case, keys in cases.items():
            records = rows[family][case]
            if type(records) is not dict or set(records) != keys:
                raise ValueError("Geometry configuration coverage differs from the manifest")
            for config in sorted(keys):
                record = records[config]
                ir = official_ir[f"gb10-{family}"][case][config]
                if type(record) is not dict or set(record) != set(CACHES):
                    raise ValueError("Geometry must cover both cache regimes")
                for cache in CACHES:
                    in_band = _validate_cache_pair(record[cache], ir)
                    for metric in ("w1", "w2"):
                        if in_band[metric]:
                            result.append(
                                {
                                    "family": family,
                                    "case_id": case,
                                    "config_id": config,
                                    "cache": cache,
                                    "metric": metric,
                                }
                            )
    return result


def verify_geometry(artifact, freeze, inputs, release_inputs, official, sources):
    if type(artifact) is not dict or set(artifact) != GEOMETRY_TOP_LEVEL_KEYS:
        raise ValueError("Near-L2 geometry artifact must contain the exact seven registered keys")
    if set(sources) != set(DIAGNOSTIC_SOURCES):
        raise ValueError("Incomplete tagged near-L2 diagnostic sources")
    for digest in sources.values():
        require_digest(digest, "Near-L2 source")
    expected = {
        "revision": freeze["revision"],
        "target": TARGETS["gb10"],
        "diagnostic_sources_sha256": sources,
        "manifests": {family: release_inputs[family] for family in FAMILIES},
        "aot_sha256": release_inputs["aot"],
        "ir_index_sha256": sha256(canonical_ir(official["ir"])),
        "profile_sha256": freeze["profiles"]["gb10"]["sha256"],
        "official_predictions_sha256": freeze["predictions"]["sha256"],
    }
    if artifact["inputs"] != expected:
        raise ValueError("Near-L2 geometry inputs differ from the frozen official inputs")
    require_digest(artifact["result_sha256"], "Near-L2 results")
    rows = artifact["rows"]
    if artifact["result_sha256"] != sha256(canonical_ir(rows)):
        raise ValueError("Near-L2 result digest mismatch")
    hits = _coverage(rows, inputs, official["ir"])
    counts = {family: sum(map(len, cases.values())) for family, cases in rows.items()}
    if artifact["configuration_counts"] != counts:
        raise ValueError("Near-L2 configuration counts differ from the manifest")
    if artifact["w1_w2_hits"] != hits:
        raise ValueError("Near-L2 flags differ from the registered closed band")
    triplet = resident_wave_triplet(inputs)
    resident_wave = artifact["resident_wave"]
    if type(resident_wave) is not dict or set(resident_wave) != set(RESIDENT_WAVE):
        raise ValueError("Near-L2 resident-wave summary differs from the public AOT audit")
    for key in RESIDENT_WAVE:
        checked_wave_reference(resident_wave[key])
    if resident_wave != triplet:
        raise ValueError("Near-L2 resident-wave summary differs from the public AOT audit")
    if artifact["near_l2_issue_29"] != NEAR_L2_29:
        raise ValueError("Near-L2 issue 29 list differs from the registration")
    return artifact


def read_geometry_artifact(root, relative, expected_sha256):
    """Read a geometry artifact once without symlinks, verifying SHA-256 and canonical bytes."""
    require_digest(expected_sha256, "Near-L2 geometry")
    with open_archive(root, relative) as (stream, _):
        raw = stream.read()
    if sha256(raw) != expected_sha256:
        raise ValueError("near_l2: archive SHA-256 mismatch")
    record = read_canonical(raw)
    if type(record) is not dict:
        raise ValueError("near_l2: expected a JSON object")
    return record


def verify_geometry_before_release(root, freeze, inputs, release_inputs, official, sources):
    if "near_l2" not in freeze:
        raise ValueError("The freeze has no independent near-L2 artifact")
    official_ref = freeze.get("predictions")
    near_l2_ref = freeze["near_l2"]
    for role, reference in (("official", official_ref), ("near_l2", near_l2_ref)):
        if type(reference) is not dict or reference.keys() != {"path", "sha256"}:
            raise ValueError(f"{role}: expected an archive path and SHA-256")
    with (
        open_archive(root, official_ref["path"]) as (official_stream, official_id),
        open_archive(root, near_l2_ref["path"]) as (geometry_stream, geometry_id),
    ):
        if official_ref["path"] == near_l2_ref["path"] or official_id == geometry_id:
            raise ValueError("Multiple archive roles refer to the same path or file")
        official_raw = official_stream.read()
        geometry_raw = geometry_stream.read()
    if sha256(official_raw) != official_ref["sha256"]:
        raise ValueError("official: archive SHA-256 mismatch")
    if sha256(geometry_raw) != near_l2_ref["sha256"]:
        raise ValueError("near_l2: archive SHA-256 mismatch")
    if strict_json(official_raw) != official:
        raise ValueError("Official archive differs from the geometry binding")
    artifact = read_canonical(geometry_raw)
    return verify_geometry(artifact, freeze, inputs, release_inputs, official, sources)


def verify_geometry_forecast_binding(
    forecast_run,
    *,
    authorization,
    identity,
    geometry_deployment_sha256,
    forecast_run_ref=None,
    prediction_authorization=None,
    geometry_artifact=None,
):
    """Verify that geometry and forecast share the exact prediction authorization and identity.

    Used across marker reservation, completion index publication, and completed run reading.
    Forecast and geometry deployments remain distinct and are checked against the prediction
    authorization when supplied; this helper never requires their deployment digests to match.
    """
    if not isinstance(forecast_run, Run) or forecast_run.stage != "forecast":
        raise AuthorityError("Geometry requires a verified forecast run")
    checked_identity(identity)
    require_digest(geometry_deployment_sha256, "Geometry deployment")
    if (
        forecast_run.index["authorization"] != authorization
        or forecast_run.index["identity"] != identity
    ):
        raise AuthorityError("Geometry and forecast differ in authorization or identity")
    if forecast_run_ref is not None and forecast_run.reference != forecast_run_ref:
        raise AuthorityError(
            "Geometry marker forecast_run differs from the verified forecast index"
        )
    forecast_deployment = forecast_run.index["deployment_sha256"]
    if forecast_deployment == geometry_deployment_sha256:
        raise AuthorityError("Geometry and forecast must use distinct deployments")
    if prediction_authorization is not None:
        if (
            type(prediction_authorization) is not dict
            or type(prediction_authorization.get("deployments")) is not dict
            or set(prediction_authorization["deployments"]) != {"forecast", "geometry"}
        ):
            raise AuthorityError(
                "Prediction authorization must bind forecast and geometry deployments"
            )
        deployments = prediction_authorization["deployments"]
        if (
            forecast_deployment != deployments["forecast"]
            or geometry_deployment_sha256 != deployments["geometry"]
        ):
            raise AuthorityError(
                "Forecast or geometry deployment differs from the prediction authorization"
            )
        require_bound_run(forecast_run, authorization, deployments["forecast"], identity)
    if geometry_artifact is not None:
        if type(geometry_artifact) is not dict or type(geometry_artifact.get("inputs")) is not dict:
            raise ValueError("Geometry artifact inputs must be a JSON object")
        if OFFICIAL_PREDICTIONS_NAME not in forecast_run.outputs:
            raise AuthorityError("Forecast run is missing the official predictions archive")
        official_sha = sha256(forecast_run.outputs[OFFICIAL_PREDICTIONS_NAME])
        listed = [
            entry["sha256"]
            for entry in forecast_run.index["artifacts"]
            if entry["path"] == OFFICIAL_PREDICTIONS_NAME
        ]
        if listed != [official_sha]:
            raise AuthorityError("Forecast index official predictions digest mismatch")
        if geometry_artifact["inputs"].get("official_predictions_sha256") != official_sha:
            raise ValueError("Geometry artifact official_predictions_sha256 differs from forecast")
        if geometry_artifact["inputs"].get("revision") != identity["revision"]:
            raise ValueError("Geometry artifact revision differs from the bound identity")
        if (
            geometry_artifact["inputs"].get("profile_sha256")
            != identity["profiles"]["gb10"]["sha256"]
        ):
            raise ValueError("Geometry artifact profile_sha256 differs from the bound identity")


def reserve_geometry_marker(
    root,
    identity,
    geometry_deployment_sha256,
    authorization,
    forecast_run,
    *,
    prediction_authorization=None,
):
    """Reserve the geometry attempt marker only when forecast shares authorization and identity."""
    verify_geometry_forecast_binding(
        forecast_run,
        authorization=authorization,
        identity=identity,
        geometry_deployment_sha256=geometry_deployment_sha256,
        prediction_authorization=prediction_authorization,
    )
    return reserve_marker(
        root,
        "geometry",
        identity,
        geometry_deployment_sha256,
        authorization,
        forecast=forecast_run,
    )


def publish_geometry_index(root, marker, *, prediction_authorization=None):
    """Publish the geometry completion index after verifying marker, artifact, and forecast binding."""
    if (
        type(marker) is not dict
        or set(marker) != {"path", "sha256"}
        or type(marker["path"]) is not str
        or not marker["path"].startswith(".v03-geometry-")
    ):
        raise AuthorityError("Index: expected a geometry attempt marker reference")
    try:
        marker_raw, _ = read_regular(root.descriptor, marker["path"])
        started = read_canonical(marker_raw)
    except ValueError:
        raise AuthorityError("Index: geometry attempt marker is missing or not canonical") from None
    if sha256(marker_raw) != marker["sha256"]:
        raise AuthorityError("Index: the attempt marker belongs to another attempt")
    if (
        type(started) is not dict
        or not {"authorization", "identity", "deployment_sha256", "forecast_run"} <= set(started)
        or type(started["forecast_run"]) is not dict
        or set(started["forecast_run"]) != {"path", "sha256"}
    ):
        raise AuthorityError("Index: malformed geometry attempt marker")
    try:
        artifact_raw, _ = read_regular(root.descriptor, GEOMETRY_ARTIFACT_NAME)
        artifact = read_canonical(artifact_raw)
    except ValueError:
        raise AuthorityError("Index: geometry artifact is missing or not canonical") from None
    forecast_run = read_run(root, "forecast", started["forecast_run"]["sha256"])
    verify_geometry_forecast_binding(
        forecast_run,
        authorization=started["authorization"],
        identity=started["identity"],
        geometry_deployment_sha256=started["deployment_sha256"],
        forecast_run_ref=started["forecast_run"],
        prediction_authorization=prediction_authorization,
        geometry_artifact=artifact,
    )
    return publish_index(root, "geometry", marker)


def read_geometry_run(
    root,
    *,
    expected_sha256=None,
    authorization=None,
    identity=None,
    geometry_deployment_sha256=None,
    prediction_authorization=None,
):
    """Read a completed geometry run once and verify canonical artifact and forecast binding."""
    geometry_run = read_run(root, "geometry", expected_sha256=expected_sha256)
    forecast_run = read_run(root, "forecast", geometry_run.marker["forecast_run"]["sha256"])
    try:
        artifact = read_canonical(geometry_run.outputs[GEOMETRY_ARTIFACT_NAME])
    except ValueError:
        raise AuthorityError("Index: geometry artifact is not canonical JSON") from None
    verify_geometry_forecast_binding(
        forecast_run,
        authorization=geometry_run.index["authorization"],
        identity=geometry_run.index["identity"],
        geometry_deployment_sha256=geometry_run.index["deployment_sha256"],
        forecast_run_ref=geometry_run.marker["forecast_run"],
        prediction_authorization=prediction_authorization,
        geometry_artifact=artifact,
    )
    if authorization is not None or identity is not None or geometry_deployment_sha256 is not None:
        require_bound_run(
            geometry_run,
            geometry_run.index["authorization"] if authorization is None else authorization,
            (
                geometry_run.index["deployment_sha256"]
                if geometry_deployment_sha256 is None
                else geometry_deployment_sha256
            ),
            geometry_run.index["identity"] if identity is None else identity,
        )
    return geometry_run, forecast_run, artifact


def verify_fit_prerequisites(root, authority):
    """Verify fit_run, fits bundle, and stage 2 PASS receipt metadata before geometry marking.

    Checks canonical bytes, exact SHAs, identical Identity, PASS status, and the full binding
    graph between matrix, fit, and prediction authorizations without recalculating coefficients.
    """
    pred_record = authority.record
    matrix_record, _ = authority.authorizations["matrix"]
    fit_record, fit_auth_ref = authority.authorizations["fit"]
    identity = authority.identity

    fit_run = read_run(root, "fit", pred_record["fit_run"]["sha256"])
    require_bound_run(fit_run, fit_auth_ref, fit_record["deployment_sha256"], identity)
    if fit_run.reference != pred_record["fit_run"]:
        raise AuthorityError("Fit run reference differs from the prediction authorization")

    if FIT_BUNDLE_NAME not in fit_run.outputs:
        raise AuthorityError("Fit run is missing the fit bundle")
    bundle_raw = fit_run.outputs[FIT_BUNDLE_NAME]
    if sha256(bundle_raw) != pred_record["fits"]["sha256"]:
        raise AuthorityError("Fit bundle digest differs from the prediction authorization")
    try:
        bundle = read_canonical(bundle_raw)
    except ValueError:
        raise AuthorityError("Fit bundle is not canonical JSON") from None
    if type(bundle) is not dict or set(bundle) != FIT_BUNDLE_KEYS:
        raise AuthorityError("Fit bundle has unexpected fields")

    fit_env_refs = [
        entry
        for entry in fit_run.index["artifacts"]
        if entry["path"] == FIT_ENVIRONMENT_RECEIPT_NAME
    ]
    if len(fit_env_refs) != 1:
        raise AuthorityError("Fit run is missing the fit environment receipt reference")
    fit_env_ref = fit_env_refs[0]

    if (
        bundle["identity"] != identity
        or bundle["historical_inputs_sha256"] != matrix_record["historical_inputs_sha256"]
        or bundle["fit_code_sha256"] != matrix_record["fit_code_sha256"]
        or bundle["matrix"] != fit_record["matrix"]
        or bundle["row_inventory"] != fit_record["row_inventory"]
        or bundle["environment_receipt"] != fit_env_ref
        or bundle["build_receipt"] != matrix_record["build_receipt"]
        or type(bundle["sources"]) is not dict
        or type(bundle["settings"]) is not dict
        or type(bundle["fits"]) is not dict
        or set(bundle["fits"]) != set(FAMILIES)
    ):
        raise AuthorityError("Fit bundle metadata differs from the bound authorizations")

    stage2_ref = pred_record["stage2_receipt"]
    if stage2_ref["path"] != STAGE2_RECEIPT_NAME:
        raise AuthorityError("Stage 2 receipt path differs from the registered name")
    try:
        stage2_raw, _ = read_regular(root.descriptor, STAGE2_RECEIPT_NAME)
        receipt = read_canonical(stage2_raw)
    except ValueError:
        raise AuthorityError("Stage 2 receipt is missing or not canonical JSON") from None
    if sha256(stage2_raw) != stage2_ref["sha256"]:
        raise AuthorityError("Stage 2 receipt digest differs from the prediction authorization")
    if type(receipt) is not dict or set(receipt) != STAGE2_RECEIPT_KEYS:
        raise AuthorityError("Stage 2 receipt has unexpected fields")

    require_stage_timestamp(receipt["timestamp_utc"], "Stage 2 receipt")
    require_digest(receipt["private_environment_sha256"], "Stage 2 private environment")
    if (
        type(receipt["stage"]) is not int
        or receipt["stage"] != 2
        or receipt["status"] != "PASS"
        or receipt["identity"] != identity
        or receipt["authorization"] != fit_auth_ref
        or receipt["deployment_sha256"] != fit_record["deployment_sha256"]
        or receipt["comparison_code_sha256"] != matrix_record["comparison_code_sha256"]
        or receipt["matrix_run"] != fit_record["matrix_run"]
        or receipt["fit_run"] != pred_record["fit_run"]
        or receipt["matrix"] != fit_record["matrix"]
        or receipt["row_inventory"] != fit_record["row_inventory"]
        or receipt["fits"] != pred_record["fits"]
        or receipt["stage1_receipt"] != fit_record["stage1_receipt"]
        or receipt["environment_receipt"] != fit_env_ref
        or receipt["epsilon"] != "0.000001"
        or receipt["penalty"] != "1.0"
    ):
        raise AuthorityError("Stage 2 receipt is not PASS or differs from the binding graph")

    families = receipt["families"]
    if type(families) is not dict or set(families) != set(FAMILIES):
        raise AuthorityError("Stage 2 receipt families differ from the registered set")
    for family in FAMILIES:
        entry = families[family]
        if type(entry) is not dict or set(entry) != {"class_a", "class_b"}:
            raise AuthorityError("Stage 2 receipt family result has unexpected fields")
        for cls in ("class_a", "class_b"):
            section = entry[cls]
            if (
                type(section) is not dict
                or section.get("pass") is not True
                or section.get("failures") != []
            ):
                raise AuthorityError("Stage 2 receipt family check did not PASS")
    return fit_run, bundle, receipt

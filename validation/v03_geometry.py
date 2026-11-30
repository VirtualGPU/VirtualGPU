"""Validate the independent pre-opening GB10 geometry artifact."""

from validation.holdout import sha256
from validation.v02_inputs import TARGETS
from validation.v02_score import CACHES, require_digest
from validation.v03_artifacts import load_archives
from validation.v03_ldmatrix import canonical_ir
from validation.v03_plan import FAMILIES

DIAGNOSTIC_SOURCES = (
    "crates/vgpu-core/src/from_ir.rs",
    "crates/vgpu-core/src/l2/mod.rs",
    "crates/vgpu-core/src/python.rs",
    "validation/v03_near_l2_diagnostic.py",
)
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


def _metric(entry):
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
        or not entry["reason"]
    ):
        raise ValueError("Expected an explicit unavailable geometry reason")
    return False


def _coverage(rows, inputs, official_ir):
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
        if rows[family].keys() != cases.keys():
            raise ValueError("Geometry case coverage differs from the manifest")
        for case, keys in cases.items():
            records = rows[family][case]
            if set(records) != keys:
                raise ValueError("Geometry configuration coverage differs from the manifest")
            for config in sorted(keys):
                record = records[config]
                ir = official_ir[f"gb10-{family}"][case][config]
                if set(record) != set(CACHES):
                    raise ValueError("Geometry must cover both cache regimes")
                for cache in CACHES:
                    metrics = record[cache]
                    if set(metrics) != {"w1", "w2"}:
                        raise ValueError("Both model footprints must be reported explicitly")
                    for metric in ("w1", "w2"):
                        in_band = _metric(metrics[metric])
                        if ir["status"] != "ok" and metrics[metric]["status"] == "ok":
                            raise ValueError("Geometry reports bytes without a matched official IR")
                        if in_band:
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
    if artifact.get("inputs") != expected:
        raise ValueError("Near-L2 geometry inputs differ from the frozen official inputs")
    require_digest(artifact.get("result_sha256"), "Near-L2 results")
    rows = artifact["rows"]
    if artifact["result_sha256"] != sha256(canonical_ir(rows)):
        raise ValueError("Near-L2 result digest mismatch")
    hits = _coverage(rows, inputs, official["ir"])
    counts = {family: sum(map(len, cases.values())) for family, cases in rows.items()}
    if artifact.get("configuration_counts") != counts:
        raise ValueError("Near-L2 configuration counts differ from the manifest")
    if artifact.get("w1_w2_hits") != hits:
        raise ValueError("Near-L2 flags differ from the registered closed band")
    triplet = {
        key: inputs["aot"]["cohorts"]["gb10-gemm"]["cases"][key]["wave_reference"]
        for key in RESIDENT_WAVE
    }
    if any(
        triplet[key]["ctas"] != count or triplet[key]["full_wave_capacity"] != 96
        for key, count in RESIDENT_WAVE.items()
    ):
        raise ValueError("Public AOT audit differs from the registered resident-wave triplet")
    if artifact.get("resident_wave") != triplet:
        raise ValueError("Near-L2 resident-wave summary differs from the public AOT audit")
    if artifact.get("near_l2_issue_29") != NEAR_L2_29:
        raise ValueError("Near-L2 issue 29 list differs from the registration")
    return artifact


def verify_geometry_before_release(root, freeze, inputs, release_inputs, official, sources):
    if "near_l2" not in freeze:
        raise ValueError("The freeze has no independent near-L2 artifact")
    records = load_archives(root, {"official": freeze["predictions"], "near_l2": freeze["near_l2"]})
    if records["official"] != official:
        raise ValueError("Official archive differs from the geometry binding")
    return verify_geometry(records["near_l2"], freeze, inputs, release_inputs, official, sources)

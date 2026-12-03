"""Exercise the pre-opening fit and geometry gates without labels or real fits."""

import json
from subprocess import check_output

import pytest

from validation import v03_plan
from validation.holdout import sha256
from validation.v03_artifacts import canonical_json
from validation.v03_fits import (
    APPROVED_STATUS,
    FEATURE_WIDTHS,
    FIT_CODE,
    FIT_SETTINGS,
    HISTORICAL_MANIFEST,
    SOURCES,
    TRAINING_REGISTRATION,
    load_bound_fit,
    load_fit_bundle,
    tagged_training_approval,
)
from validation.v03_geometry import (
    DIAGNOSTIC_SOURCES,
    HIGH_BYTES,
    LOW_BYTES,
    NEAR_L2_29,
    RESIDENT_WAVE,
    UNCOMPUTABLE_REASON,
    verify_geometry_before_release,
)
from validation.v03_ldmatrix import canonical_ir

DIGEST = "a" * 64
REVISION = "b" * 40
TAG = "c" * 40


@pytest.fixture
def fit_bundle():
    profiles = {
        device: {"path": f"{device}.json", "sha256": DIGEST} for device in ("gb10", "rtx4070")
    }
    build = {"commit": REVISION, "dirty": False, "result_class": "formal"}
    identity = {
        "profiles": profiles,
        "revision": REVISION,
        "tag_object": TAG,
        "build": build,
        "approval": {
            "status": "training_profiles_approved",
            "settings": FIT_SETTINGS,
            "profiles": profiles,
            "registration": {"commit": REVISION, "path": TRAINING_REGISTRATION, "sha256": DIGEST},
            "feature_code_sha256": dict.fromkeys(FIT_CODE, DIGEST),
        },
    }
    return identity, {
        "core_revision": REVISION,
        "registration": identity["approval"]["registration"].copy(),
        "feature_code_sha256": identity["approval"]["feature_code_sha256"].copy(),
        "tag_object": TAG,
        "build": build,
        "profile_sha256": dict.fromkeys(profiles, DIGEST),
        "training_profile_sha256": dict.fromkeys(profiles, DIGEST),
        "historical_manifest_sha256": HISTORICAL_MANIFEST,
        "settings": FIT_SETTINGS,
        "sources": {
            source: {"device": device, "split": split, "family": family, "rows": count}
            for source, (family, device, split, count) in SOURCES.items()
        },
        "training_inventory": {"sha256": DIGEST, "rows": 4740},
        "runtime": {"numpy": "fixture", "python": "fixture", "environment_sha256": DIGEST},
        "fits": {
            name: {
                "center": [1] * width,
                "scale": [2] * width,
                "weights": [3] * width,
                "intercept": 0,
                "training_inputs_sha256": DIGEST,
                "feature_matrix_sha256": DIGEST,
                "target": [0.0]
                * sum(count for family, _, _, count in SOURCES.values() if family == name),
            }
            for name, width in FEATURE_WIDTHS.items()
        },
    }


def test_single_explicit_fit_and_published_reference(tmp_path, fit_bundle):
    identity, bundle = fit_bundle
    path = "fit.json"
    raw = json.dumps(bundle).encode()
    (tmp_path / path).write_bytes(raw)
    digest = sha256(raw)
    reference = {"path": path, "sha256": digest}
    fits = load_bound_fit(tmp_path, path, digest, expected_binding=reference, **identity)
    assert {family: len(fit.weights) for family, fit in fits.items()} == FEATURE_WIDTHS
    with pytest.raises(ValueError, match="published freeze"):
        load_bound_fit(tmp_path, "different.json", digest, expected_binding=reference, **identity)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_bound_fit(tmp_path, path, DIGEST, **identity)


@pytest.mark.parametrize(
    ("token", "message"),
    [
        pytest.param(b"1e999", "Non-finite JSON number", id="positive-overflow"),
        pytest.param(b"-1e999", "Non-finite JSON number", id="negative-overflow"),
        pytest.param(b"NaN", "Non-finite JSON number", id="nan"),
        pytest.param(b"0, \"intercept\": 0", "Duplicate JSON field", id="duplicate-field"),
        pytest.param(b"9" * 10_000, "Invalid JSON", id="integer-digit-limit"),
        pytest.param(b"[" * 10_000 + b"0" + b"]" * 10_000, "Invalid JSON", id="nesting-limit"),
    ],
)
def test_bound_fit_rejects_invalid_json(tmp_path, fit_bundle, token, message):
    identity, bundle = fit_bundle
    raw = json.dumps(bundle).encode().replace(b'"intercept": 0', b'"intercept": ' + token, 1)
    path = "fit.json"
    (tmp_path / path).write_bytes(raw)
    digest = sha256(raw)
    with pytest.raises(ValueError, match=message):
        load_bound_fit(
            tmp_path, path, digest, expected_binding={"path": path, "sha256": digest}, **identity
        )


@pytest.mark.parametrize(
    "encoding",
    ["utf-8-sig", "utf-16", "utf-16-le", "utf-16-be", "utf-32", "utf-32-le", "utf-32-be"],
)
def test_bound_fit_rejects_non_utf8_json(tmp_path, fit_bundle, encoding):
    identity, bundle = fit_bundle
    raw = json.dumps(bundle).encode(encoding)
    path = tmp_path / "fit.json"
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="^Invalid JSON$"):
        load_bound_fit(tmp_path, path.name, sha256(raw), **identity)


@pytest.mark.parametrize(
    "invalid_utf8",
    [
        pytest.param(b"\xed\xa0\x80", id="surrogate"),
        pytest.param(b"\xc0\xaf", id="overlong"),
        pytest.param(b"\xe2\x82", id="truncated"),
    ],
)
def test_bound_fit_rejects_invalid_utf8_bytes(tmp_path, fit_bundle, invalid_utf8):
    identity, bundle = fit_bundle
    raw = json.dumps(bundle).encode().replace(b'"fixture"', b'"' + invalid_utf8 + b'"', 1)
    path = tmp_path / "fit.json"
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="^Invalid JSON$"):
        load_bound_fit(tmp_path, path.name, sha256(raw), **identity)


@pytest.mark.parametrize(("text", "ensure_ascii"), [("\u03bb", False), ("\ud800", True)])
def test_bound_fit_accepts_utf8_and_json_escapes(tmp_path, fit_bundle, text, ensure_ascii):
    identity, bundle = fit_bundle
    bundle["runtime"]["numpy"] = text
    raw = json.dumps(bundle, ensure_ascii=ensure_ascii).encode("utf-8")
    path = tmp_path / "fit.json"
    path.write_bytes(raw)
    fits = load_bound_fit(tmp_path, path.name, sha256(raw), **identity)
    assert {family: len(fit.weights) for family, fit in fits.items()} == FEATURE_WIDTHS


@pytest.mark.parametrize(
    "mutation",
    [
        "training_profile",
        "missing_approval",
        "tag",
        "core_revision",
        "build",
        "registration",
        "feature_code",
        "target",
        "row_count",
        "split",
        "scale",
        "width",
        "nan",
        "bool",
        "train_sha",
    ],
)
def test_reject_forged_fit_inputs(fit_bundle, mutation):
    identity, payload = fit_bundle
    if mutation == "training_profile":
        payload["training_profile_sha256"]["gb10"] = "2" * 64
    elif mutation == "missing_approval":
        identity["approval"] = None
    elif mutation == "tag":
        payload["tag_object"] = "3" * 40
    elif mutation == "core_revision":
        payload["core_revision"] = "4" * 40
    elif mutation == "build":
        payload["build"] = {"dirty": True}
    elif mutation == "registration":
        payload["registration"]["sha256"] = "4" * 64
    elif mutation == "feature_code":
        payload["feature_code_sha256"][FIT_CODE[0]] = "4" * 64
    elif mutation == "target":
        payload["fits"]["attention"]["target"].pop()
    elif mutation == "row_count":
        payload["training_inventory"]["rows"] -= 1
    elif mutation == "split":
        payload["sources"]["gb10-v02-gemm"]["split"] = "development"
    elif mutation == "scale":
        payload["fits"]["gemm"]["scale"][0] = 0
    elif mutation == "width":
        payload["fits"]["attention"]["center"].pop()
    elif mutation == "nan":
        payload["fits"]["gemm"]["weights"][0] = float("nan")
    elif mutation == "bool":
        payload["fits"]["gemm"]["weights"][0] = True
    else:
        payload["fits"]["gemm"]["training_inputs_sha256"] = "invalid"
    raw = json.dumps(payload).encode()
    with pytest.raises(ValueError):
        load_fit_bundle(raw, sha256(raw), **identity)


@pytest.mark.parametrize("mutation", [None, "proposed", "edit-revert", "profile-drift", "missing"])
def test_tagged_training_registration(tmp_path, monkeypatch, mutation):
    monkeypatch.setattr(v03_plan, "REPO_ROOT", tmp_path)

    def git(*args):
        return check_output(
            ["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", *args],
            cwd=tmp_path,
        )

    def write(path, raw):
        destination = tmp_path / path
        destination.parent.mkdir(exist_ok=True, parents=True)
        destination.write_bytes(raw)

    def commit(message):
        git("add", "-A")
        git("commit", "--quiet", "--allow-empty", "-m", message)
        return git("rev-parse", "HEAD").decode().strip()

    git("init", "--quiet", "-b", "main")
    commit("Start fixture")
    bindings = {}
    for device in ("gb10", "rtx4070"):
        path = f"profiles/{device}.json"
        bindings[device] = {"path": path, "sha256": sha256(device.encode())}
        write(path, device.encode())
    for path in FIT_CODE:
        write(path, path.encode())
    status = b"**Status: proposed.**" if mutation == "proposed" else APPROVED_STATUS
    record = status + b"\n" + json.dumps(bindings).encode()
    if mutation != "missing":
        write(TRAINING_REGISTRATION, record)
    registered = commit("Publish training registration")
    if mutation == "edit-revert":
        write(TRAINING_REGISTRATION, record + b"edited")
        commit("Edit registration")
        write(TRAINING_REGISTRATION, record)
        commit("Restore registration")
    if mutation == "profile-drift":
        write(bindings["gb10"]["path"], b"different")
    revision = commit("Final tree fixture")
    if mutation:
        with pytest.raises(ValueError):
            tagged_training_approval("main", revision, bindings)
    else:
        approval = tagged_training_approval("main", revision, bindings)
        assert approval["registration"] == {
            "commit": registered,
            "path": TRAINING_REGISTRATION,
            "sha256": sha256(record),
        }
        assert approval["feature_code_sha256"] == {path: sha256(path.encode()) for path in FIT_CODE}


@pytest.fixture
def geometry_package(tmp_path):
    from copy import deepcopy

    suite = {
        family: {
            "devices": {
                "gb10": {
                    "cases": [
                        {
                            "case_id": family,
                            "config_ids": ["config", "uncomputable", "failed_cfg", "unsup_cfg"],
                        }
                    ]
                }
            }
        }
        for family in FEATURE_WIDTHS
    }
    wave = {
        key: {
            "config_id": f"cfg-{count}",
            "ctas": count,
            "full_wave_capacity": 96,
            "resident_ctas_per_sm": 2,
            "resources": {"registers_per_thread": 64, "static_smem_bytes": 49152},
        }
        for key, count in RESIDENT_WAVE.items()
    }
    suite["aot"] = {
        "cohorts": {
            "gb10-gemm": {"cases": {key: {"wave_reference": row} for key, row in wave.items()}}
        }
    }
    official = {
        "ir": {
            f"gb10-{family}": {
                family: {
                    "config": {"status": "ok", "sha256": DIGEST},
                    "uncomputable": {"status": "ok", "sha256": DIGEST},
                    "failed_cfg": {
                        "status": "failed",
                        "stage": "capture_aot",
                        "reason": "compile error",
                    },
                    "unsup_cfg": {"status": "unsupported", "reason": ["smem_limit"]},
                }
            }
            for family in FEATURE_WIDTHS
        }
    }
    raw = canonical_ir(official)
    (tmp_path / "official.json").write_bytes(raw)
    freeze = {
        "revision": REVISION,
        "predictions": {"path": "official.json", "sha256": sha256(raw)},
        "profiles": {"gb10": {"sha256": DIGEST}},
    }
    source = dict.fromkeys(DIAGNOSTIC_SOURCES, DIGEST)
    release = {key: DIGEST for key in ("aot", "gemm", "attention")}
    ok_row = {
        "warm": {
            "w1": {"status": "ok", "bytes": LOW_BYTES},
            "w2": {"status": "ok", "bytes": HIGH_BYTES},
        },
        "cold": {
            "w1": {"status": "ok", "bytes": HIGH_BYTES + 1},
            "w2": {"status": "ok", "bytes": LOW_BYTES - 1},
        },
    }
    uncomputable_row = {
        cache: {
            metric: {"status": "uncomputable", "reason": UNCOMPUTABLE_REASON}
            for metric in ("w1", "w2")
        }
        for cache in ("warm", "cold")
    }
    failed_row = {
        cache: {
            metric: {
                "status": "missing",
                "reason": "official IR missing (capture_aot): compile error",
            }
            for metric in ("w1", "w2")
        }
        for cache in ("warm", "cold")
    }
    unsup_row = {
        cache: {
            metric: {"status": "unsupported", "reason": '["smem_limit"]'} for metric in ("w1", "w2")
        }
        for cache in ("warm", "cold")
    }
    rows = {
        family: {
            family: {
                "config": deepcopy(ok_row),
                "uncomputable": deepcopy(uncomputable_row),
                "failed_cfg": deepcopy(failed_row),
                "unsup_cfg": deepcopy(unsup_row),
            }
        }
        for family in FEATURE_WIDTHS
    }
    report = {
        "inputs": {
            "revision": REVISION,
            "target": "sm_121",
            "diagnostic_sources_sha256": source,
            "manifests": {family: DIGEST for family in FEATURE_WIDTHS},
            "aot_sha256": DIGEST,
            "ir_index_sha256": sha256(canonical_ir(official["ir"])),
            "profile_sha256": DIGEST,
            "official_predictions_sha256": freeze["predictions"]["sha256"],
        },
        "rows": rows,
        "configuration_counts": {family: 4 for family in FEATURE_WIDTHS},
        "w1_w2_hits": [
            {
                "family": family,
                "case_id": family,
                "config_id": "config",
                "cache": "warm",
                "metric": metric,
            }
            for family in FEATURE_WIDTHS
            for metric in ("w1", "w2")
        ],
        "resident_wave": wave,
        "near_l2_issue_29": NEAR_L2_29,
    }

    def write():
        report["result_sha256"] = sha256(canonical_ir(report["rows"]))
        payload = canonical_json(report)
        (tmp_path / "geometry.json").write_bytes(payload)
        freeze["near_l2"] = {"path": "geometry.json", "sha256": sha256(payload)}

    return freeze, suite, release, official, source, report, write


def test_geometry_distinguishes_closed_band_and_unavailable(tmp_path, geometry_package):
    freeze, suite, release, official, source, report, write = geometry_package
    write()
    assert (
        verify_geometry_before_release(tmp_path, freeze, suite, release, official, source) == report
    )


@pytest.mark.parametrize(
    "mutation",
    [
        "missing_artifact",
        "missing_case",
        "wrong_config",
        "missing_cache",
        "wrong_digest",
        "wrong_code",
        "bad_flag",
        "unknown_status",
        "incorrect_triplet",
        "combined_near_l2",
        "ok_as_missing",
        "failed_as_uncomputable",
        "failed_stage_mismatch",
        "unsup_as_missing",
        "w1_w2_availability_split",
        "w1_w2_reason_split",
        "uncomputable_as_unsupported",
        "unsupported_as_uncomputable",
    ],
)
def test_geometry_rejects_unbound_or_incomplete_artifacts(tmp_path, geometry_package, mutation):
    freeze, suite, release, official, source, report, write = geometry_package
    if mutation == "missing_case":
        report["rows"]["attention"].clear()
    if mutation == "wrong_config":
        entries = report["rows"]["gemm"]["gemm"]
        entries["other"] = entries.pop("config")
    if mutation == "missing_cache":
        del report["rows"]["gemm"]["gemm"]["config"]["cold"]
    if mutation == "wrong_code":
        report["inputs"]["diagnostic_sources_sha256"] = {}
    if mutation == "bad_flag":
        report["w1_w2_hits"].pop()
    if mutation == "unknown_status":
        report["rows"]["gemm"]["gemm"]["config"]["warm"]["w1"] = {"status": "unknown"}
    if mutation == "incorrect_triplet":
        report["resident_wave"] = {}
    if mutation == "combined_near_l2":
        report["near_l2_issue_29"] = {}
    if mutation == "ok_as_missing":
        report["rows"]["gemm"]["gemm"]["config"]["cold"] = {
            metric: {"status": "missing", "reason": "forged"} for metric in ("w1", "w2")
        }
    if mutation == "failed_as_uncomputable":
        report["rows"]["gemm"]["gemm"]["failed_cfg"]["warm"] = {
            metric: {"status": "uncomputable", "reason": UNCOMPUTABLE_REASON}
            for metric in ("w1", "w2")
        }
    if mutation == "failed_stage_mismatch":
        report["rows"]["gemm"]["gemm"]["failed_cfg"]["warm"] = {
            metric: {
                "status": "missing",
                "reason": "official IR missing (frozen_frontend): compile error",
            }
            for metric in ("w1", "w2")
        }
    if mutation == "unsup_as_missing":
        report["rows"]["gemm"]["gemm"]["unsup_cfg"]["warm"] = {
            metric: {"status": "missing", "reason": '["smem_limit"]'} for metric in ("w1", "w2")
        }
    if mutation == "w1_w2_availability_split":
        report["rows"]["gemm"]["gemm"]["config"]["cold"]["w2"] = {
            "status": "uncomputable",
            "reason": UNCOMPUTABLE_REASON,
        }
    if mutation == "w1_w2_reason_split":
        report["rows"]["gemm"]["gemm"]["uncomputable"]["warm"]["w2"] = {
            "status": "unsupported",
            "reason": "Occupancy(TooMuchSharedMemory { bytes: 1, max: 0 })",
        }
    if mutation == "uncomputable_as_unsupported":
        report["rows"]["gemm"]["gemm"]["uncomputable"]["warm"] = {
            metric: {"status": "unsupported", "reason": UNCOMPUTABLE_REASON}
            for metric in ("w1", "w2")
        }
    if mutation == "unsupported_as_uncomputable":
        report["rows"]["gemm"]["gemm"]["uncomputable"]["warm"] = {
            metric: {"status": "uncomputable", "reason": "Occupancy(TooMuchSharedMemory)"}
            for metric in ("w1", "w2")
        }
    write()
    if mutation == "missing_artifact":
        del freeze["near_l2"]
    if mutation == "wrong_digest":
        freeze["near_l2"]["sha256"] = DIGEST
    with pytest.raises(ValueError):
        verify_geometry_before_release(tmp_path, freeze, suite, release, official, source)


def test_freeze_is_never_published_without_geometry(tmp_path, monkeypatch):
    from validation import v03_predict

    def rejected(*args):
        raise ValueError("The freeze has no independent near-L2 artifact")

    monkeypatch.setattr(v03_predict, "verify_archives", rejected)
    destination = tmp_path / "freeze.json"
    with pytest.raises(ValueError, match="no independent"):
        v03_predict.publish_verified_freeze(tmp_path, destination, {}, {}, {})
    assert not destination.exists()

"""Test archive identities and scoring order without accessing workload inputs."""

import json
from copy import deepcopy

import pytest

from validation import v03_score
from validation.holdout import sha256
from validation.v02_inputs import DRAWS, SEED
from validation.v02_score import CACHES, METHODS
from validation.v03_coverage import freeze_coverage
from validation.v03_forecast_rows import SENSITIVITY_SCENARIOS
from validation.v03_ldmatrix import transform_sha256
from validation.v03_plan import DEVICES, FAMILIES

REVISION = "1" * 40
CODE = "2" * 40
DIGEST = "3" * 64


@pytest.fixture
def frozen_archives(tmp_path, monkeypatch):
    from validation import v03_archives

    monkeypatch.setattr(v03_archives, "diagnostic_source_digests", lambda *args: {})
    monkeypatch.setattr(v03_archives, "verify_geometry_before_release", lambda *args: None)
    cases = [{"case_id": "fixture", "config_ids": ["tile"]}]
    inputs = {
        family: {"devices": {device: {"cases": cases} for device in DEVICES}} for family in FAMILIES
    }
    inputs["attention"]["configs"] = [{"config_id": "tile", "num_stages": 2}]
    build = {"commit": REVISION, "dirty": False, "result_class": "formal"}
    failed = {
        cache: {method: {"tile": {"status": "unsupported", "build": build}} for method in METHODS}
        for cache in CACHES
    }
    names = {f"{device}-{family}" for device in DEVICES for family in FAMILIES}
    all_forecasts = {name: {"fixture": failed} for name in names}
    all_ir = {name: {"fixture": {"tile": {"status": "unsupported"}}} for name in names}
    rtx = {name for name in names if name.startswith("rtx4070-")}
    release = {
        "inputs": {"gemm": DIGEST, "attention": DIGEST, "history": DIGEST, "aot": DIGEST},
        "capture_profiles": {device: DIGEST for device in DEVICES},
    }
    freeze = {
        "score_code_commit": CODE,
        "revision": REVISION,
        "tag_object": REVISION,
        "release_sha256": DIGEST,
        "score_approval_sha256": DIGEST,
        "profiles": {"fixture": {"sha256": DIGEST}},
        "near_l2": {"path": "geometry.json", "sha256": DIGEST},
        "build": build,
        "fits": {"path": "fit.json", "sha256": DIGEST},
        "seals": {},
    }
    identity = {
        "revision": REVISION,
        "tag_object": REVISION,
        "prediction_code_commit": CODE,
        "profiles": freeze["profiles"],
        "fits": freeze["fits"],
        "inputs": release["inputs"],
        "draws": DRAWS,
        "seed": SEED,
        "build": build,
    }
    core_forecasts = {
        name: {"fixture": {cache: {"core": failed[cache]["core"]} for cache in CACHES}}
        for name in names
    }
    archives = {
        "official": {
            **identity,
            "role": "official",
            "id": "official",
            "forecasts": all_forecasts,
            "ir": all_ir,
        },
        "sensitivity": {
            **identity,
            "role": "sensitivity",
            "id": "sensitivity",
            "ir": {name: all_ir[name] for name in rtx},
            "scenarios": {
                scenario: {
                    "profile_sha256": DIGEST,
                    "forecasts": {name: all_forecasts[name] for name in rtx},
                }
                for scenario in sorted(SENSITIVITY_SCENARIOS)
            },
        },
        "ldmatrix": {
            **identity,
            "role": "control/ldmatrix",
            "id": "ldmatrix",
            "transform_sha256": transform_sha256(),
            "variants": {
                key: {"forecasts": deepcopy(core_forecasts), "ir": deepcopy(all_ir)}
                for key in ("corrected", "legacy")
            },
        },
    }

    def write():
        refs = {}
        for key, record in archives.items():
            path = tmp_path / (key + ".json")
            path.write_bytes(raw := json.dumps(record).encode())
            refs[key] = {"path": path.name, "sha256": sha256(raw)}
        freeze["forecast_coverage"] = freeze_coverage(
            {
                "official": archives["official"],
                "sensitivity": archives["sensitivity"],
                "control/ldmatrix": archives["ldmatrix"],
            }
        )
        freeze.update(
            predictions=refs["official"],
            sensitivity=refs["sensitivity"],
            controls={"ldmatrix": refs["ldmatrix"]},
        )

    return inputs, release, freeze, archives, write


@pytest.mark.parametrize(
    "change",
    (
        "swap",
        "missing",
        "unknown",
        "wrong-sha",
        "role",
        "identity",
        "tag-object",
        "build-identity",
        "cache",
        "sensitivity",
        "control_extra_method",
        "missing_official_copy",
        "coverage_receipt",
        "missing_geometry",
        "shared_copy",
        "sensitivity_shared_copy",
        "control",
    ),
)
def test_invalid_archives_stop_before_first_report_open(
    tmp_path, monkeypatch, frozen_archives, change
):
    inputs, release, freeze, archives, write = frozen_archives
    if change == "role":
        archives["ldmatrix"]["id"] = "sensitivity"
    if change == "identity":
        archives["ldmatrix"]["prediction_code_commit"] = REVISION
    if change == "tag-object":
        archives["official"]["tag_object"] = CODE
    if change == "build-identity":
        archives["ldmatrix"]["build"] = {**freeze["build"], "extra": True}
    if change == "cache":
        archives["official"]["forecasts"]["gb10-gemm"]["fixture"].pop("cold")
    if change == "control_extra_method":
        methods = archives["ldmatrix"]["variants"]["legacy"]["forecasts"]["gb10-gemm"]["fixture"][
            "cold"
        ]
        methods["roofline_wave"] = methods["core"]
    if change == "sensitivity":
        archives["sensitivity"]["scenarios"].pop(next(iter(SENSITIVITY_SCENARIOS)))
    if change == "control":
        archives["ldmatrix"]["variants"].pop("legacy")
    if change == "missing_official_copy":
        del archives["official"]["forecasts"]["gb10-gemm"]["fixture"]["warm"]["core"]["tile"]
    if change == "shared_copy":
        official = archives["official"]
        binding = {"status": "failed", "stage": "capture_aot", "reason": "fixture"}
        official["ir"]["gb10-gemm"]["fixture"]["tile"] = binding
        rows = deepcopy(official["forecasts"]["gb10-gemm"]["fixture"])
        for methods in rows.values():
            for by_key in methods.values():
                by_key["tile"].update(binding)
        rows["warm"]["roofline_wave"]["tile"] = {"status": "ok", "nominal_latency_ns": 2}
        official["forecasts"]["gb10-gemm"]["fixture"] = rows
    if change == "sensitivity_shared_copy":
        scenario = next(iter(archives["sensitivity"]["scenarios"].values()))
        rows = deepcopy(scenario["forecasts"]["rtx4070-gemm"]["fixture"])
        rows["warm"]["roofline_wave"]["tile"] = {
            "status": "failed",
            "stage": "capture_aot",
            "reason": "unexpected",
        }
        scenario["forecasts"]["rtx4070-gemm"]["fixture"] = rows
    write()
    if change == "missing_geometry":
        del freeze["near_l2"]
    if change == "coverage_receipt":
        freeze["forecast_coverage"]["unique_artifact_mismatches"] = [{"unexpected": True}]
    if change == "swap":
        freeze["predictions"], freeze["sensitivity"] = freeze["sensitivity"], freeze["predictions"]
    if change == "missing":
        freeze["controls"].clear()
    if change == "unknown":
        freeze["controls"]["unknown"] = freeze["predictions"]
    if change == "wrong-sha":
        freeze["predictions"]["sha256"] = DIGEST
    monkeypatch.setattr(v03_score, "verify_reports", lambda *a: pytest.fail("opened a report"))
    with pytest.raises(ValueError):
        v03_score.run_scoring(
            "main",
            tmp_path,
            tmp_path,
            tmp_path / "result.json",
            freeze,
            DIGEST,
            DIGEST,
            release,
            inputs,
        )
    assert not list(tmp_path.glob(".v03-score-*"))


def test_run_uses_only_official_rows_and_rejects_second_output(
    tmp_path, monkeypatch, frozen_archives
):
    inputs, release, freeze, archives, write = frozen_archives
    write()
    snapshots = object()
    marker = tmp_path / f".v03-score-{DIGEST}.started.json"

    def prepare(_freeze, _inputs, _root, _aot, official, capture_profiles):
        assert capture_profiles == release["capture_profiles"]
        assert official == archives["official"]["forecasts"]
        return {}

    def score(_collection, raw):
        assert raw is snapshots
        assert marker.is_file()
        return {f"{d}-{f}": {"pass": True, "cases": {}} for d in DEVICES for f in FAMILIES}

    monkeypatch.setattr(v03_score, "verify_published_seals", lambda *_: None)
    monkeypatch.setattr(v03_score, "prepare_collection", prepare)
    monkeypatch.setattr(v03_score, "verify_collection_reports", lambda _: snapshots)
    monkeypatch.setattr(v03_score, "score_collection", score)
    result = tmp_path / "result.json"
    v03_score.run_scoring(
        "main", tmp_path, tmp_path, result, freeze, DIGEST, DIGEST, release, inputs
    )
    first_result = result.read_bytes()
    with pytest.raises(FileExistsError):
        v03_score.run_scoring(
            "main",
            tmp_path,
            tmp_path,
            tmp_path / "second.json",
            freeze,
            DIGEST,
            DIGEST,
            release,
            inputs,
        )
    assert result.read_bytes() == first_result
    assert json.loads(result.read_bytes())["devices"] == {"gb10": True, "rtx4070": True}


def test_control_failure_keeps_published_score_and_blocks_reentry(
    tmp_path, monkeypatch, frozen_archives
):
    inputs, release, freeze, _, write = frozen_archives
    write()
    result = tmp_path / "result.json"
    unchanged = {}

    def control(*args):
        unchanged["bytes"] = result.read_bytes()
        raise ValueError("injected control failure")

    monkeypatch.setattr(v03_score, "verify_published_seals", lambda *_: None)
    monkeypatch.setattr(v03_score, "prepare_collection", lambda *args: {})
    monkeypatch.setattr(v03_score, "verify_collection_reports", lambda _: {})
    monkeypatch.setattr(
        v03_score,
        "score_collection",
        lambda *_: {f"{d}-{f}": {"pass": True, "cases": {}} for d in DEVICES for f in FAMILIES},
    )
    monkeypatch.setattr(v03_score, "ldmatrix_report", control)
    with pytest.raises(ValueError, match="injected control failure"):
        v03_score.run_scoring(
            "main", tmp_path, tmp_path, result, freeze, DIGEST, DIGEST, release, inputs
        )
    assert result.read_bytes() == unchanged["bytes"]
    with pytest.raises(FileExistsError):
        v03_score.run_scoring(
            "main",
            tmp_path,
            tmp_path,
            tmp_path / "retry.json",
            freeze,
            DIGEST,
            DIGEST,
            release,
            inputs,
        )


FAMILY_OPERANDS = {"gemm": ("triton", "smem_load_AB"), "attention": ("triton-aot", "smem_load_QKV")}


def _captured(device, family):
    frontend, operand = FAMILY_OPERANDS[family]
    target = DEVICES[device]
    return {
        "status": "ok",
        "metadata": {
            "config": {},
            "frontend": frontend,
            "target_vendor": "nvidia",
            "target_arch": target,
            "toolchain": {
                "artifact_hash_version": "2",
                "ptx_sha256": "a" * 64,
                "ttgir_sha256": "b" * 64,
                "compiler": "triton",
                "compiler_version": "3.9.0",
                "assembler": "ptxas",
                "assembler_version": "13.0",
                "target_sm_compiled": target,
                "enable_fp_fusion": True,
            },
        },
        "launch": {"grid": [1, 1, 1], "dynamic_smem_bytes": 0},
        "resources": {"registers_per_thread": 32, "static_smem_bytes": 64},
        "body": {
            "prologue": {"ops": []},
            "epilogue": {"ops": []},
            "pipeline_loop": {
                "ops": [
                    {
                        "kind": "smem_load",
                        "op_id": operand,
                        "bytes_per_cta": 96,
                        "ptx_ldmatrix_bytes_per_cta": 64,
                        "ttgir_tile_bytes_per_cta": 16,
                    }
                ]
            },
        },
    }


@pytest.fixture
def produced_freeze(tmp_path, monkeypatch):
    """Write the producer's own bundle to disk and describe it in a formal freeze record."""
    from validation import v03_archives
    from validation.v02_inputs import TARGETS
    from validation.v03_forecast_rows import LAUNCH_FIELDS, assemble_case_rows
    from validation.v03_geometry import DIAGNOSTIC_SOURCES, NEAR_L2_29, RESIDENT_WAVE
    from validation.v03_ldmatrix import canonical_ir
    from validation.v03_predict import assemble_forecast_bundle

    build = {"commit": REVISION, "dirty": False, "result_class": "formal"}
    keys = ["matched", "compile_failed", "over_limit"]
    cases = [{"case_id": "fixture", "config_ids": keys}]
    inputs = {
        family: {
            "configs": [{"config_id": key, "num_stages": 2} for key in keys],
            "devices": {device: {"cases": cases} for device in DEVICES},
        }
        for family in FAMILIES
    }
    wave = {key: {"ctas": count, "full_wave_capacity": 96} for key, count in RESIDENT_WAVE.items()}
    inputs["aot"] = {
        "cohorts": {
            "gb10-gemm": {"cases": {key: {"wave_reference": row} for key, row in wave.items()}}
        }
    }
    release = {
        "inputs": {key: sha256(key.encode()) for key in ("gemm", "attention", "history", "aot")}
    }
    profile = json.dumps(
        {"measured": {"overhead": {field: {"value": 2.0} for field in LAUNCH_FIELDS}}}
    ).encode()
    identity = {
        "revision": REVISION,
        "tag_object": CODE,
        "build": build,
        "score_code_commit": CODE,
        "score_approval_sha256": DIGEST,
        "release_sha256": DIGEST,
        "profiles": {device: {"path": f"{device}.json", "sha256": DIGEST} for device in DEVICES},
        "fits": {"path": "fit.json", "sha256": DIGEST},
        "inputs": release["inputs"],
    }

    def read_aot(device, family, case):
        return {
            "matched": _captured(device, family),
            "compile_failed": {"status": "compile_failed", "reason": "fixture"},
            "over_limit": {"status": "resource_exceeded", "exceeded": ["registers_per_thread"]},
        }

    def predict(key, method, cache, ir, profile_bytes):
        scale = json.loads(profile_bytes)["measured"]["overhead"]["launch_overhead_us"]["value"]
        nominal = 1.0 + scale + ir["body"]["pipeline_loop"]["ops"][0]["bytes_per_cta"]
        if method != "core":
            return {"status": "ok", "nominal_latency_ns": nominal}
        draws = {str(index): nominal for index in range(DRAWS + 1)}
        return {"status": "ok", "nominal_latency_ns": nominal, "draws": draws, "build": build}

    def predict_case(device, family, case, configs, captured, base, variants):
        return assemble_case_rows(
            family,
            case,
            captured,
            base,
            variants,
            lambda key: deepcopy(captured[key]),
            predict,
            build,
            (),
        )

    bundle, coverage = assemble_forecast_bundle(
        identity,
        inputs,
        read_aot,
        predict_case,
        dict.fromkeys(DEVICES, profile),
        lambda: ("toolchain",),
    )
    freeze = {
        key: identity[key]
        for key in (
            "revision",
            "tag_object",
            "build",
            "score_code_commit",
            "score_approval_sha256",
            "release_sha256",
            "profiles",
            "fits",
        )
    }
    freeze.update(forecast_coverage=coverage, seals={})
    sources = {path: b"source " + path.encode() for path in DIAGNOSTIC_SOURCES}

    def tagged_file(command, reference):
        revision, path = reference.split(":", 1)
        assert (command, revision) == ("show", REVISION)
        return sources[path]

    monkeypatch.setattr(v03_archives, "git", tagged_file)

    def write():
        names = {"official": "predictions", "sensitivity": "sensitivity"}
        for role, archive in bundle.items():
            path = tmp_path / (role.replace("/", "-") + ".json")
            path.write_bytes(raw := canonical_ir(archive))
            reference = {"path": path.name, "sha256": sha256(raw)}
            if role in names:
                freeze[names[role]] = reference
            else:
                freeze["controls"] = {"ldmatrix": reference}
        official_ir = bundle["official"]["ir"]
        rows = {
            family: {
                "fixture": {
                    key: {
                        cache: {
                            metric: (
                                {"status": "ok", "bytes": 1024}
                                if binding["status"] == "ok"
                                else {"status": "missing", "reason": binding["status"]}
                            )
                            for metric in ("w1", "w2")
                        }
                        for cache in CACHES
                    }
                    for key, binding in official_ir[f"gb10-{family}"]["fixture"].items()
                }
            }
            for family in FAMILIES
        }
        geometry = canonical_ir(
            {
                "inputs": {
                    "revision": REVISION,
                    "target": TARGETS["gb10"],
                    "diagnostic_sources_sha256": {
                        path: sha256(raw) for path, raw in sources.items()
                    },
                    "manifests": {family: release["inputs"][family] for family in FAMILIES},
                    "aot_sha256": release["inputs"]["aot"],
                    "ir_index_sha256": sha256(canonical_ir(official_ir)),
                    "profile_sha256": freeze["profiles"]["gb10"]["sha256"],
                    "official_predictions_sha256": freeze["predictions"]["sha256"],
                },
                "rows": rows,
                "result_sha256": sha256(canonical_ir(rows)),
                "configuration_counts": {family: len(keys) for family in FAMILIES},
                "w1_w2_hits": [],
                "resident_wave": wave,
                "near_l2_issue_29": NEAR_L2_29,
            }
        )
        (tmp_path / "geometry.json").write_bytes(geometry)
        freeze["near_l2"] = {"path": "geometry.json", "sha256": sha256(geometry)}

    return inputs, release, freeze, bundle, write


def test_produced_bundle_passes_the_archive_verifier(tmp_path, produced_freeze):
    from validation.v03_predict import publish_verified_freeze

    inputs, release, freeze, bundle, write = produced_freeze
    write()
    official = bundle["official"]["forecasts"]["rtx4070-gemm"]["fixture"]["warm"]
    assert official["core"]["matched"]["status"] == "ok"
    assert official["core"]["compile_failed"]["stage"] == "capture_aot"
    assert official["neusight_style"]["over_limit"]["status"] == "unsupported"
    destination = tmp_path / "freeze.json"
    publish_verified_freeze(tmp_path, destination, freeze, inputs, release["inputs"])
    assert json.loads(destination.read_bytes()) == freeze


@pytest.mark.parametrize(
    "change",
    (
        "missing-code-commit",
        "missing-inputs",
        "approval-field-name",
        "different-inputs",
        "wrong-sha",
        "swap-official-sensitivity",
        "swap-official-control",
    ),
)
def test_produced_bundle_with_changed_identity_or_reference_is_rejected(
    tmp_path, produced_freeze, change
):
    from validation.v03_predict import publish_verified_freeze

    inputs, release, freeze, bundle, write = produced_freeze
    official = bundle["official"]
    if change == "missing-code-commit":
        del official["prediction_code_commit"]
    if change == "missing-inputs":
        del bundle["sensitivity"]["inputs"]
    if change == "approval-field-name":
        control = bundle["control/ldmatrix"]
        control["score_code_commit"] = control.pop("prediction_code_commit")
    if change == "different-inputs":
        official["inputs"] = {**official["inputs"], "aot": DIGEST}
    write()
    if change == "wrong-sha":
        freeze["sensitivity"]["sha256"] = DIGEST
    if change == "swap-official-sensitivity":
        freeze["predictions"], freeze["sensitivity"] = freeze["sensitivity"], freeze["predictions"]
    if change == "swap-official-control":
        freeze["predictions"], freeze["controls"]["ldmatrix"] = (
            freeze["controls"]["ldmatrix"],
            freeze["predictions"],
        )
    destination = tmp_path / "freeze.json"
    with pytest.raises(ValueError):
        publish_verified_freeze(tmp_path, destination, freeze, inputs, release["inputs"])
    assert not destination.exists()

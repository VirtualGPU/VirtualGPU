"""Exercise registered forecast failure propagation with synthetic artifacts."""

from copy import deepcopy

import pytest

from validation.holdout import sha256
from validation.v02_score import CACHES, METHODS
from validation.v03_coverage import check_shared_failures, descriptive_coverage, freeze_coverage
from validation.v03_forecast_rows import (
    forecast_configuration,
    prepare_configuration,
    prepare_forecast_run,
)
from validation.v03_ldmatrix import canonical_ir

BUILD = {"commit": "1" * 40, "dirty": False, "result_class": "formal"}


def unexpected(*args):
    pytest.fail("Unexpected extraction, transformation or prediction")


def artifact():
    return {
        "status": "ok",
        "metadata": {
            "config": {},
            "toolchain": {
                "artifact_hash_version": "2",
                "ptx_sha256": "a" * 64,
                "ttgir_sha256": "b" * 64,
                "compiler": "triton",
                "compiler_version": "3.9",
                "assembler": "ptxas",
                "assembler_version": "13.0",
                "target_sm_compiled": "sm_89",
                "enable_fp_fusion": True,
            },
        },
        "launch": {"grid": [1, 1, 1], "dynamic_smem_bytes": 0},
        "resources": {"registers_per_thread": 32, "static_smem_bytes": 64},
    }


@pytest.mark.parametrize("stage", ["capture_aot", "frozen_frontend", "artifact_match", "ttgir"])
def test_failure_fans_out_without_prediction(stage):
    captured = artifact()

    def extract():
        if stage == "frozen_frontend":
            raise RuntimeError("frontend failed")
        ir = deepcopy(captured)
        ir["metadata"]["toolchain"][f"{'ttgir' if stage == 'ttgir' else 'ptx'}_sha256"] = "c" * 64
        return ir

    if stage == "capture_aot":
        captured = {"status": "compile_failed", "reason": "capture failed"}
        extract = unexpected
    ir, status = prepare_configuration(captured, extract, (RuntimeError,))
    assert ir is None
    assert status["stage"] == ("artifact_match" if stage == "ttgir" else stage)
    profile = object()
    result = forecast_configuration(
        "gemm", ir, status, profile, {"scenario": profile}, unexpected, BUILD
    )
    for branch in (result["official"], result["sensitivity"]["scenario"]):
        assert set(branch) == set(CACHES)
        for methods in branch.values():
            assert set(methods) == set(METHODS)
            for row in methods.values():
                assert (row["status"], row["stage"], row["reason"]) == (
                    "failed",
                    status["stage"],
                    status["reason"],
                )
                assert "nominal_latency_ns" not in row
    for arm in result["control"].values():
        assert all(set(methods) == {"core"} for methods in arm.values())


def test_resource_exceeded_is_retained_as_unsupported():
    ir, status = prepare_configuration(
        {"status": "resource_exceeded", "exceeded": ["residency"]}, unexpected, ()
    )
    forecasts = forecast_configuration("gemm", ir, status, None, {}, unexpected, BUILD)
    rows = {
        cache: {method: {"tile": row} for method, row in methods.items()}
        for cache, methods in forecasts["official"].items()
    }
    check_shared_failures({"gb10-gemm": {"case": rows}}, {"gb10-gemm": {"case": {"tile": status}}})
    assert all(
        row["status"] == "unsupported" and "stage" not in row
        for methods in forecasts["official"].values()
        for row in methods.values()
    )


def matching_failure():
    binding = {
        "status": "failed",
        "stage": "artifact_match",
        "reason": "fixture mismatch",
        "artifact_check": {"status": "mismatch", "ttgir_match": True, "differences": ["grid"]},
    }
    rows = {cache: {method: {"tile": deepcopy(binding)} for method in METHODS} for cache in CACHES}
    return rows, binding


@pytest.mark.parametrize("mutation", ["ok", "stage", "reason", "evidence"])
def test_inconsistent_shared_failure_is_rejected(mutation):
    rows, binding = matching_failure()
    copy = rows["warm"]["roofline_wave"]["tile"]
    updates = {
        "ok": {"status": "ok", "nominal_latency_ns": 10},
        "stage": {"stage": "capture_aot"},
        "reason": {"reason": "different"},
        "evidence": {"artifact_check": {"status": "matched", "ttgir_match": True}},
    }
    copy.update(updates[mutation])
    with pytest.raises(ValueError, match="inconsistent"):
        check_shared_failures(
            {"gb10-gemm": {"case": rows}}, {"gb10-gemm": {"case": {"tile": binding}}}
        )


def test_role_coverage_counts_one_mismatch_key_and_keeps_missing_reasons():
    rows, binding = matching_failure()
    cases = {"gb10-gemm": {"case": rows}}
    official = {"forecasts": cases, "ir": {"gb10-gemm": {"case": {"tile": binding}}}}
    coverage = freeze_coverage(
        {
            "official": official,
            "sensitivity": {"scenarios": {}},
            "control/ldmatrix": {"variants": {}},
        }
    )
    assert coverage["official"]["gb10-gemm"]["failed_rows_by_stage"] == {"artifact_match": 6}
    assert len(coverage["unique_artifact_mismatches"]) == 1
    assert coverage["unique_artifact_mismatches"][0]["artifact_check"] == binding["artifact_check"]
    row = {
        "kendall_tau_b": None,
        "top_k_regret": None,
        "mean_absolute_relative_error": None,
        "scored_configs": 0,
        "measured_configs": 1,
        "top_k_hit": False,
        "pair_confusion": {},
    }
    score = {
        "cohorts": {
            "gb10-gemm": {
                "cases": {
                    "case": {"cache": {cache: dict.fromkeys(METHODS, row) for cache in CACHES}}
                }
            }
        }
    }
    report = descriptive_coverage(official, score)
    detail = report["gb10-gemm"]["case"]["warm"]["core"]
    assert detail["prediction_coverage"]["missing"]["tile"]["reason"] == binding["reason"]
    assert detail["scoring_coverage"] == {"scored": 0, "eligible_measured": 1}


def test_method_unsupported_is_not_a_shared_failure():
    rows = {cache: {method: {"tile": {"status": "ok"}} for method in METHODS} for cache in CACHES}
    rows["warm"]["roofline_wave"]["tile"] = {
        "status": "unsupported",
        "reason": "method unsupported",
    }
    check_shared_failures(
        {"gb10-gemm": {"case": rows}},
        {"gb10-gemm": {"case": {"tile": {"status": "ok", "sha256": "a" * 64}}}},
    )


def test_missing_shared_failure_copy_is_rejected():
    rows, binding = matching_failure()
    del rows["warm"]["roofline_wave"]["tile"]
    with pytest.raises(ValueError, match="missing official forecast copy"):
        check_shared_failures(
            {"gb10-gemm": {"case": rows}}, {"gb10-gemm": {"case": {"tile": binding}}}
        )


def test_toolchain_failure_withholds_entire_unpublished_run():
    observed = iter((("original",), ("changed",)))
    with pytest.raises(ValueError, match="identities changed"):
        prepare_forecast_run(lambda: next(observed), lambda: {"unpublished": [object()]})


def test_toolchain_failure_before_generation():
    def failed():
        raise ValueError("SHA mismatch")

    with pytest.raises(ValueError, match="SHA mismatch"):
        prepare_forecast_run(failed, unexpected)


def test_matched_case_keeps_all_rows_and_transforms_only_control_ir():
    from validation.v03_forecast_rows import assemble_case_rows

    captured = artifact()
    captured["metadata"].update(frontend="triton", target_vendor="nvidia", target_arch="sm_89")
    captured["body"] = {
        "prologue": {"ops": []},
        "epilogue": {"ops": []},
        "pipeline_loop": {
            "ops": [
                {
                    "kind": "smem_load",
                    "op_id": "smem_load_AB",
                    "bytes_per_cta": 96,
                    "ptx_ldmatrix_bytes_per_cta": 64,
                    "ttgir_tile_bytes_per_cta": 16,
                }
            ]
        },
    }
    profiles = b"official"
    extracted = []

    def extract(key):
        extracted.append(key)
        return deepcopy(captured)

    def predict(key, method, cache, ir, profile):
        assert key == "matched"
        return {
            "status": "ok",
            "nominal_latency_ns": ir["body"]["pipeline_loop"]["ops"][0]["bytes_per_cta"],
            "profile": profile,
        }

    result = assemble_case_rows(
        "gemm",
        {"config_ids": ["matched", "unsupported"]},
        {
            "matched": captured,
            "unsupported": {"status": "resource_exceeded", "exceeded": ["registers"]},
        },
        profiles,
        {"scenario": b"variant"},
        extract,
        predict,
        BUILD,
        (),
    )
    assert extracted == ["matched"]
    official = result["forecasts"]["warm"]["core"]
    corrected = result["controls"]["corrected"]["warm"]["core"]
    legacy = result["controls"]["legacy"]["warm"]["core"]
    assert official == corrected
    assert official["matched"]["nominal_latency_ns"] == 96
    assert legacy["matched"]["nominal_latency_ns"] == 48
    assert official["unsupported"]["status"] == legacy["unsupported"]["status"] == "unsupported"
    varied = result["sensitivity"]["scenario"]["warm"]["core"]
    assert varied["matched"]["profile"] == b"variant"
    official_ir = result["ir"]["official"]["matched"]["sha256"]
    assert result["ir_bodies"] == {official_ir: canonical_ir(captured)}
    assert sha256(result["ir_bodies"][official_ir]) == official_ir
    assert result["ir"]["legacy"]["matched"]["sha256"] not in result["ir_bodies"]
    assert result["ir"]["legacy"]["matched"]["modified_ops"] == [
        {"op_id": "smem_load_AB", "before": 96, "after": 48}
    ]


def test_sensitivity_changes_only_registered_values():
    import json

    from validation.v03_forecast_rows import LAUNCH_FIELDS, sensitivity_profiles

    original = {
        "measured": {
            "overhead": {
                name: {"value": number, "uncertainty": 1.0}
                for number, name in enumerate(LAUNCH_FIELDS, 1)
            },
            "memory": {"spill_reload_latency_by_count": [1, 2, 3]},
        }
    }
    variants = sensitivity_profiles(json.dumps(original).encode())
    assert len(variants) == 12
    for key, raw in variants.items():
        changed, factor = key.split("/")
        expected = deepcopy(original)
        for name in LAUNCH_FIELDS if changed == "all_launch_fields" else (changed,):
            expected["measured"]["overhead"][name]["value"] *= float(factor)
        assert json.loads(raw) == expected


def test_sensitivity_report_contains_rank_and_pair_changes_without_labels():
    from validation.v03_coverage import sensitivity_case_report

    def rows(a, b):
        latencies = {
            "a": {"status": "ok", "nominal_latency_ns": a},
            "b": {"status": "ok", "nominal_latency_ns": b},
        }
        return {"warm": {"roofline_wave": latencies}}

    variation = sensitivity_case_report(rows(50, 100), rows(100, 50))["warm"]["roofline_wave"]
    assert variation["shortlists"] == {"official": ["a", "b"], "sensitivity": ["b", "a"]}
    assert variation["changed_pair_predictions"] == [
        {"configs": ["a", "b"], "official": "a_faster", "sensitivity": "b_faster"}
    ]


def test_full_bundle_separates_roles_and_binds_sensitivity_profiles():
    import json

    from validation.v03_forecast_rows import LAUNCH_FIELDS, assemble_case_rows
    from validation.v03_predict import assemble_forecast_bundle

    profile = json.dumps(
        {"measured": {"overhead": {field: {"value": 1} for field in LAUNCH_FIELDS}}}
    ).encode()
    case = {"case_id": "only", "config_ids": ["tile"]}
    inputs = {
        family: {
            "configs": [{"config_id": "tile"}],
            "devices": {device: {"cases": [case]} for device in ("gb10", "rtx4070")},
        }
        for family in ("gemm", "attention")
    }
    calls = []

    def aot(device, family, case):
        calls.append((device, family, case["case_id"]))
        return {"tile": {"status": "compile_failed", "reason": "fixture"}}

    def predict_case(device, family, case, configs, capture, base, variants):
        assert set(configs) == {"tile"}
        return assemble_case_rows(
            family, case, capture, base, variants, unexpected, unexpected, BUILD, ()
        )

    identity = {
        "revision": BUILD["commit"],
        "tag_object": "2" * 40,
        "build": BUILD,
        "score_code_commit": "3" * 40,
        "score_approval_sha256": "4" * 64,
        "release_sha256": "5" * 64,
        "profiles": {"fixture": {}},
        "fits": {"path": "fit.json", "sha256": "6" * 64},
        "inputs": {"gemm": "7" * 64},
    }
    bundle, coverage, bodies = assemble_forecast_bundle(
        identity,
        inputs,
        aot,
        predict_case,
        {"gb10": profile, "rtx4070": profile},
        lambda: ("same toolchain",),
    )
    assert len(calls) == 4 and len(bundle["official"]["forecasts"]) == 4
    for archive in bundle.values():
        assert archive["prediction_code_commit"] == identity["score_code_commit"]
        assert archive["inputs"] == identity["inputs"]
        assert not {"score_code_commit", "score_approval_sha256", "release_sha256"} & set(archive)
    assert len(bundle["sensitivity"]["scenarios"]) == 12
    for scenario in bundle["sensitivity"]["scenarios"].values():
        assert set(scenario["forecasts"]) == {"rtx4070-attention", "rtx4070-gemm"}
        assert len(scenario["profile_sha256"]) == 64
    for variant in bundle["control/ldmatrix"]["variants"].values():
        assert set(variant["forecasts"]) == set(bundle["official"]["forecasts"])
        assert set(variant["forecasts"]["gb10-attention"]["only"]["cold"]) == {"core"}
    assert coverage["official"]["gb10-gemm"]["failed_rows_by_stage"] == {"capture_aot": 6}
    assert bodies == {}


@pytest.mark.parametrize(
    ("reason", "public"),
    (
        ("[Errno 2] No such file: '/home/user/my dir/x.ptx'", "[Errno 2] No such file: '<path>'"),
        ('File "/opt/a b/c.py", line 3, in f', 'File "<path>", line 3, in f'),
        ("opened `/srv/cache (old)/k.json` twice", "opened `<path>` twice"),
        ("/tmp/work/k.ptx:12:3: error: bad operand", "<path>:12:3: error: bad operand"),
        ("copy /a/b.ptx to /c/d.cubin.", "copy <path> to <path>."),
        ("(/a/b) [/c/d, /e] {/f}", "(<path>) [<path>, <path>] {<path>}"),
        ("PATH=/usr/local/bin:/usr/bin", "PATH=<path>:<path>"),
        ("ptxas /x/k.ptx -o /x/k.cubin failed", "ptxas <path> -o <path> failed"),
        ("see file:///home/user/x.ptx", "see file://<path>"),
        ("see file://localhost/home/user/x.ptx now", "see file://localhost<path> now"),
        ("outer \"cannot open '/a/b c/d'\" end", "outer \"cannot open '<path>'\" end"),
        ("first '/a/b\nsecond line", "first '<path>\nsecond line"),
        ("directory /var/tmp/ is full", "directory <path> is full"),
        ("/only/a/path", "<path>"),
        ("already <path> here", "already <path> here"),
    ),
)
def test_public_reason_replaces_absolute_paths_only(reason, public):
    from validation.v03_forecast_rows import public_reason

    assert public_reason(reason) == public
    assert public_reason(public) == public


@pytest.mark.parametrize(
    "reason",
    (
        "",
        "/",
        "a / b",
        "ratio 3/4 and/or n/a",
        "x = a/b + c/d",
        "kernel m64n128k32-w4-s4-g1 for sm_89/ptxas",
        "tolerance +/- 2 on 2026/11/30",
        "http://example.com/a/b",
        "relative ../a/b and ~/c stay",
        "</tag> and $HOME/x",
        "shared memory 163840 B exceeds 101376 B",
    ),
)
def test_public_reason_keeps_text_without_absolute_paths(reason):
    from validation.v03_forecast_rows import public_reason

    assert public_reason(reason) == reason


def test_public_reason_cases_that_need_a_decision():
    """Unquoted paths are cut at the first delimiter. The rest of such a path stays public."""
    from validation.v03_forecast_rows import public_reason

    assert public_reason("cannot open /home/user/my dir/x.ptx") == "cannot open <path> dir/x.ptx"
    assert public_reason("cannot open /srv/a,b/x.ptx") == "cannot open <path>,b/x.ptx"
    assert public_reason("cannot open /srv/a(1)/x.ptx") == "cannot open <path>(1)<path>"
    assert public_reason("C:/Users/name/x.ptx") == "C:<path>"
    assert public_reason("see //server/share/x") == "see //server/share/x"
    with pytest.raises(ValueError):
        public_reason(["registers_per_thread"])


APPROVED = ("/srv/run", "/srv/run/cache", "/opt/tools/bin/ptxas", "/srv")


@pytest.mark.parametrize(
    ("reason", "public"),
    (
        ("cannot write /srv/run/cache/k.ptx now", "cannot write <path> now"),
        ("cannot write /srv/run/cache/a/b/c.json, retry", "cannot write <path>, retry"),
        ("at /srv/run/cache.", "at <path>."),
        ("at /srv/run/cache/k.ptx. Next sentence", "at <path>. Next sentence"),
        ("root /srv/run/ only", "root <path> only"),
        ("/srv/run:/srv/run/cache:/usr/bin", "<path>:<path>:<path>"),
        ("tool /opt/tools/bin/ptxas failed", "tool <path> failed"),
        ("tool /opt/tools/bin/ptxas-extra failed", "tool <path> failed"),
        ("near /srv/running/x and /srvx/y", "near <path> and <path>"),
        ("file:///srv/run/k.ptx", "file://<path>"),
        ("'/srv/run/my dir/k.ptx' missing", "'<path>' missing"),
        ("open /srv/run/k.ptx\u00e9\u00e8 failed", "open <path>\u00e9\u00e8 failed"),
        ("open /srv/run/k.ptx(1) failed", "open <path>(1) failed"),
        ("ratio 3/4 under /srv", "ratio 3/4 under <path>"),
        ("see srv/run/cache and run/cache", "see srv/run/cache and run/cache"),
        ("prefix-/srv/run/x", "prefix-/srv/run/x"),
    ),
)
def test_public_reason_ends_approved_paths_on_component_boundaries(reason, public):
    from validation.v03_forecast_rows import public_reason

    assert public_reason(reason, APPROVED) == public
    assert public_reason(reason, reversed(APPROVED)) == public


def test_public_reason_with_approved_paths_still_has_known_gaps():
    from validation.v03_forecast_rows import public_reason

    # A tool created a name with a space below an approved directory, without quotes.
    assert public_reason("open /srv/run/my dir/k.ptx", APPROVED) == "open <path> dir/k.ptx"
    # A path that was never bound and holds a comma.
    assert public_reason("open /var/a,b/k.ptx", APPROVED) == "open <path>,b/k.ptx"
    # Other text that follows an unbound path without a delimiter is swallowed.
    assert public_reason("open /var/k.ptx\u00e9\u00e8 failed", APPROVED) == "open <path> failed"
    for invalid in (
        "relative/run",
        "/srv/my dir",
        "/srv/a,b",
        "/srv/\u00e9",
        "/srv//run",
        "/srv/run/",
        "/srv/./run",
        "/srv/../run",
        "/srv/+run",
        "/-srv/run",
        "/",
    ):
        with pytest.raises(ValueError, match="Approved paths"):
            public_reason("text", (invalid,))


def test_public_reason_matches_every_level_of_a_longest_approved_path():
    from validation.v03_forecast_rows import public_reason

    approved = ("/a", "/a/b.c", "/a/b.c/d+e", "/a/b.c/d+e/f-g", "/.cache/x")
    for path in approved:
        for tail in ("", "/k.ptx", "/n/k.ptx"):
            for close in (" end", ", end", ": end", ") end", ". End", "\n"):
                assert public_reason(f"open {path}{tail}{close}", approved) == f"open <path>{close}"
    assert public_reason("open /a/b.cx/k and /a/b.c/d+ex", approved) == "open <path> and <path>"
    assert public_reason("open /.cache/x/k and /.cachex", approved) == "open <path> and <path>"


def test_public_reason_limits_stay_visible():
    """These outputs show why the replacement is not a privacy guarantee."""
    from validation.v03_forecast_rows import public_reason

    approved = ("/srv/run",)
    assert public_reason("see file://host.example/srv/run/k", approved) == (
        "see file://host.example/srv/run/k"
    )
    assert public_reason('open "/srv/run/a\\"b/k.ptx" now', approved) == 'open "<path>"b/k.ptx" now'
    assert (
        public_reason("open /srv/run/\u00e9t\u00e9/k.ptx", approved)
        == "open <path>\u00e9t\u00e9<path>"
    )
    assert public_reason("open C:\\Users\\name\\k.ptx", approved) == "open C:\\Users\\name\\k.ptx"
    assert public_reason("decrease /2 and retry", approved) == "decrease <path> and retry"
    assert public_reason("open /srv/run/+k and /-opt/x", approved) == "open <path> and /-opt/x"
    assert public_reason("open /srv/run/k.", approved) == "open <path>."

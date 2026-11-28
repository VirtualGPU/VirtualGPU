"""CPU-only checks of the per-barrier sync charge's test
(docs/results/analysis/v0.3-barrier-sync-form-registration.md)."""

import json

import pytest

from microbench import long_capture, long_launch
from validation import barrier_sync as bs


def sass_text(counts):
    lines = []
    for (b, stage, warps), bars in counts.items():
        lines.append(
            f"\t\tFunction : _Z23barrier_pipeline_kernelILi{b}ELi{stage}ELi{warps}EEvPK5uint4Pfmii"
        )
        lines += ["        /*0010*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;"] * bars
    return "\n".join(lines) + "\n"


def resources_text(keys, local=0):
    return "".join(
        f" Function void barrier_pipeline_kernel<{b}, {s}, {w}>(uint4 const*, float*, unsigned long, int, int):\n"
        f"  REG:40 STACK:0 SHARED:0 LOCAL:{local} CONSTANT[0]:400\n"
        for b, s, w in keys
    )


ALL = [(b, s, w) for b in bs.BARRIERS for s in (4096, 16384) for w in (4, 8)]


def test_mode_is_opt_in_and_identified_by_its_design_fields():
    assert "barrier-pipeline" in long_capture.OPT_IN_MODES
    assert "barrier-pipeline" not in long_capture.MODES
    row = {
        "barriers_per_step": 4,
        "num_warps": 8,
        "stage_bytes": 4096,
        "mma_chain_len": 16,
        "ctas_per_sm": 2,
    }
    assert (
        long_launch.identity("barrier-pipeline", ("barrier_pipeline",), row)["barriers_per_step"]
        == 4
    )
    assert long_launch.pilot_target("barrier-pipeline", row) == long_launch.PILOT_MIN_NS


def test_sass_check_needs_b_barriers_and_no_local_memory_in_every_instance():
    good = {k: k[0] for k in ALL}
    assert bs.sass_check(sass_text(good), resources_text(ALL))["status"] == "passed"
    bad = {**good, (4, 4096, 8): 3}
    out = bs.sass_check(sass_text(bad), resources_text(ALL))
    assert out["status"] == "failed" and out["instances"]["B4_S4096_W8"]["bar_sync"] == 3
    assert bs.sass_check(sass_text(good), resources_text(ALL, local=8))["status"] == "failed"
    assert bs.sass_check(sass_text(good), resources_text(ALL[1:]))["status"] == "failed"


def test_the_form_constant_is_the_barrier_step_empty_step_slope():
    m = {e["num_warps"]: e["per_barrier_ns"]["value"] for e in bs.barrier_step_ns()}
    assert m[4] == pytest.approx(7.80, abs=0.01) and m[8] == pytest.approx(10.92, abs=0.01)


def frozen_and_run(tmp_path, base_error=0.05, form_error=0.05, valid=5):
    points, merged = {}, []
    for warps in (4, 8):
        for stage in (4096, 16384):
            for mma in (0, 16):
                for cps in (1, 2):
                    for b in bs.BARRIERS:
                        row = {
                            "barriers_per_step": b,
                            "num_warps": warps,
                            "stage_bytes": stage,
                            "mma_chain_len": mma,
                            "ctas_per_sm": cps,
                        }
                        measured = 100.0 + 10.0 * b
                        current = 100.0 * (1 + base_error)
                        form = current if b <= 1 else measured * (1 + form_error)
                        points[bs.point_key(row)] = {"current_ns": current, "form_ns": form}
                        merged.append({**row, "ns_per_step_samples": [measured] * 5})
    rounds = [{"results": {"barrier-pipeline": {"status": "valid"}}}] * valid
    state = {"rounds": rounds, "rule_three": {"barrier-pipeline": {"status": "passed"}}}
    (tmp_path / "capture-state.json").write_text(json.dumps(state))
    (tmp_path / "merged-barrier-pipeline.json").write_text(json.dumps({"barrier_pipeline": merged}))
    return {"points": points, "excluded": {}}


def test_score_applies_the_gate_and_the_pass_rule(tmp_path):
    out = bs.score(frozen_and_run(tmp_path), tmp_path)
    assert out["judged_configurations"] == 16 and out["test_points"] == 64
    assert out["verdict"] == "passed"
    assert bs.score(frozen_and_run(tmp_path, form_error=0.12), tmp_path)["verdict"] == "not passed"
    # The base step missed by more than 10%: no configuration is judged.
    out = bs.score(frozen_and_run(tmp_path, base_error=0.3), tmp_path)
    assert out["verdict"].startswith("not judged (fewer than 8")
    out = bs.score(frozen_and_run(tmp_path, valid=4), tmp_path)
    assert out["verdict"] == "not judged (capture not qualified)"

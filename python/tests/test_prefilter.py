"""Unit tests for the analytic GEMM config prefilter (no Triton or GPU needed).

The prefilter lives in ``virtualgpu.autotune`` so the sealed R1 workflow's
source inventory (``validation/r1_gb10.py`` SOURCES) stays unchanged.
"""

from __future__ import annotations

from virtualgpu.autotune import (
    accumulator_regs_per_thread,
    classify_gemm_configs,
    dtype_elem_bytes,
    min_pipeline_smem_bytes,
    pipeline_smem_bytes,
    prefilter_specs_from_profile,
)

# sm_89-class limits (RTX 4060/4070 profiles carry these exact values).
_SPECS = {
    "shared_mem_per_sm_bytes": 102400,
    "max_shared_mem_per_block_bytes": 101376,
    "max_registers_per_thread": 255,
    "warp_size": 32,
}


def _cfg(bm=128, bn=128, bk=64, warps=8, stages=3):
    return {"BM": bm, "BN": bn, "BK": bk, "num_warps": warps, "num_stages": stages}


def test_dtype_elem_bytes_known_and_unknown() -> None:
    assert dtype_elem_bytes("f16") == 2
    assert dtype_elem_bytes("BF16") == 2  # case-insensitive
    assert dtype_elem_bytes("f32") == 4
    assert dtype_elem_bytes("fp8") == 1
    assert dtype_elem_bytes("int7") is None


def test_pipeline_smem_formulas() -> None:
    assert min_pipeline_smem_bytes(128, 128, 64, 2) == (128 + 128) * 64 * 2
    assert pipeline_smem_bytes(128, 128, 64, 2, 3) == 3 * (128 + 128) * 64 * 2


def test_accumulator_regs() -> None:
    assert accumulator_regs_per_thread(128, 128, 8) == 16384 / 256
    assert accumulator_regs_per_thread(256, 256, 4) == 512.0


def test_feasible_config_has_no_warnings() -> None:
    verdicts = classify_gemm_configs([("a", _cfg())], specs=_SPECS, elem_bytes=2)
    assert len(verdicts) == 1
    v = verdicts[0]
    assert v.feasible
    assert v.reason is None
    assert v.warnings == ()


def test_single_stage_overflow_is_rejected() -> None:
    # (256+256)*128*2 = 131072 B > 101376 B: fails at ANY stage count.
    verdicts = classify_gemm_configs(
        [("big", _cfg(bm=256, bn=256, bk=128, stages=1))], specs=_SPECS, elem_bytes=2
    )
    v = verdicts[0]
    assert not v.feasible
    assert v.reason is not None and v.reason.startswith("smem_overflow")


def test_requested_stages_over_budget_flagged_not_rejected() -> None:
    # 5 stages need 163840 B > 101376 B, but the single-stage floor (32768 B) fits:
    # the compiler may clamp stages, so the config stays feasible with a warning.
    verdicts = classify_gemm_configs([("clamp", _cfg(stages=5))], specs=_SPECS, elem_bytes=2)
    v = verdicts[0]
    assert v.feasible
    assert v.reason is None
    assert "smem_stage_clamp_risk" in v.warnings


def test_accumulator_over_register_limit_flagged() -> None:
    # 256*256 fp32 accumulators over 4 warps = 512 regs/thread > 255.
    verdicts = classify_gemm_configs(
        [("acc", _cfg(bm=256, bn=256, bk=32, warps=4, stages=2))], specs=_SPECS, elem_bytes=2
    )
    v = verdicts[0]
    assert v.feasible
    assert "register_spill_risk" in v.warnings


def test_missing_block_keys_feasible_with_warning() -> None:
    verdicts = classify_gemm_configs([("odd", {"num_warps": 4})], specs=_SPECS, elem_bytes=2)
    v = verdicts[0]
    assert v.feasible
    assert "prefilter_incomplete" in v.warnings


def test_boundary_floor_equal_to_limit_is_feasible() -> None:
    specs = dict(_SPECS, max_shared_mem_per_block_bytes=32768)
    verdicts = classify_gemm_configs([("edge", _cfg())], specs=specs, elem_bytes=2)
    assert verdicts[0].feasible


def test_specs_from_profile_fallbacks() -> None:
    full = prefilter_specs_from_profile({"specs": dict(_SPECS)})
    assert full["max_smem_per_block"] == 101376
    assert full["max_regs_per_thread"] == 255
    assert full["warp_size"] == 32
    # No per-block field: fall back to the per-SM budget.
    no_block = prefilter_specs_from_profile({"specs": {"shared_mem_per_sm_bytes": 102400}})
    assert no_block["max_smem_per_block"] == 102400
    # Nothing at all: no limit, so nothing is ever rejected.
    empty = prefilter_specs_from_profile({})
    assert empty["max_smem_per_block"] is None


def test_unknown_dtype_disables_smem_rejection() -> None:
    verdicts = classify_gemm_configs(
        [("big", _cfg(bm=256, bn=256, bk=128, stages=1))], specs=_SPECS, elem_bytes=None
    )
    v = verdicts[0]
    assert v.feasible
    assert "prefilter_dtype_unknown" in v.warnings

"""Tests for microbench/ascend/collect_ascend_profile.py and v0.4.0 Ascend profile fields."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from virtualgpu.profile import ProfileValidationError, validate_profile

from microbench.ascend.collect_ascend_profile import (
    PROFILE_REVISION,
    SUITE_VERSION,
    build_ascend_profile,
)
from scripts.check_profiles import check

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = REPO_ROOT / "schemas" / "gpu_profile.schema.json"


def _minimal_raw_ascend(ai_cores: int = 24) -> dict[str, Any]:
    active_list = [1, 2, 4, 8, 12, 16, 20, ai_cores] if ai_cores == 24 else [1, 2, 4, 8, 10, 15, 20]
    dram_curve = [
        {"active_cores": ac, "gbps": [min(1650.0, 140.0 * ac + s) for s in (-1.0, 0.0, 1.0)]}
        for ac in active_list
    ]
    l2_curve = [
        {"active_cores": ac, "gbps": [min(5200.0, 300.0 * ac + s) for s in (-2.0, 0.0, 2.0)]}
        for ac in active_list
    ]
    return {
        "device_id": 0,
        "ai_core_cnt": ai_cores,
        "samples": 3,
        "dram_read_by_active_cores": dram_curve,
        "dram_write_gbps": [1780.0, 1785.0, 1790.0],
        "l2_read_by_active_cores": l2_curve,
        "l2_write_gbps": [4300.0, 4320.0, 4340.0],
        "l2_rescan_sweep": [
            {"working_set_bytes": 67108864, "gbps": [5150.0, 5170.0, 5180.0]},
            {"working_set_bytes": 201326592, "gbps": [4850.0, 4880.0, 4900.0]},
            {"working_set_bytes": 268435456, "gbps": [2500.0, 2550.0, 2600.0]},
            {"working_set_bytes": 402653184, "gbps": [1690.0, 1700.0, 1710.0]},
            {"working_set_bytes": 805306368, "gbps": [1685.0, 1690.0, 1695.0]},
        ],
        "l2_latency_ns": [117.0, 118.5, 120.0],
        "dram_latency_ns": [224.0, 226.0, 228.0],
        "smem_bw_per_core_gbps": [1810.0, 1825.0, 1830.0],
        "smem_latency_ns": [11.5, 11.7, 11.8],
        "cube_mmad_f16_tflops_per_core": [13.5, 13.6, 13.7],
        "cube_mmad_bf16_tflops_per_core": [13.4, 13.5, 13.6],
        "fp32_fma_tflops": [14.1, 14.2, 14.3],
        "non_mma_issue_rate_per_core_gips": [9.0, 9.1, 9.2],
        "sfu_tflops": [2.4, 2.5, 2.6],
        "sfu_issue_rate_per_core_gips": [1.5, 1.6, 1.7],
        "launch_overhead_1core_us": [5.1, 5.2, 5.3],
        "launch_overhead_fullcore_us": [5.4, 5.5, 5.6],
        "host_launch_overhead_us": [12.0, 12.2, 12.4],
        "dispatch_first_wave": [
            {"cta_id": i, "sm_id": i, "start_ns": float(i * 20)} for i in range(ai_cores)
        ],
        "gmem_load_issue_controlled": [
            {
                "load_width_bytes": 4,
                "batch_loads_per_thread": 128,
                "num_warps": 1,
                "bytes_in_flight": ai_cores * 128 * 64 * 2,
                "length": 6144,
                "launch_ns": [1_520_000.0, 1_550_000.0, 1_580_000.0],
                "issue_rate_gwarp_inst_per_sm": [0.42, 0.43, 0.44],
                "delivered_bw_per_sm_gbps": [53.0, 54.0, 55.0],
            }
        ],
    }


def _v04_raw_ascend(ai_cores: int = 24) -> dict[str, Any]:
    raw = _minimal_raw_ascend(ai_cores)
    raw.update(
        {
            "cube_mmad_i8_tflops_per_core": {
                "length": 32768,
                "launch_ns": [1_610_000.0, 1_620_000.0, 1_635_000.0],
                "samples": [26.8, 27.1, 27.3],
            },
            "cube_mmad_i4_tflops_per_core": {
                "length": 32768,
                "launch_ns": [1_580_000.0, 1_600_000.0, 1_615_000.0],
                "samples": [52.0, 52.5, 53.1],
            },
            "aic_mte1_bw_per_core_gbps": {
                "length": 32768,
                "launch_ns": [2_310_000.0, 2_330_000.0, 2_340_000.0],
                "samples": [454.0, 457.0, 460.0],
            },
            "aic_mte1_transpose_bw_per_core_by_dtype": {
                "f16": {
                    "length": 32768,
                    "launch_ns": [2_400_000.0, 2_420_000.0, 2_440_000.0],
                    "samples": [440.0, 444.0, 448.0],
                },
                "bf16": {
                    "length": 32768,
                    "launch_ns": [2_410_000.0, 2_430_000.0, 2_450_000.0],
                    "samples": [438.0, 442.0, 446.0],
                },
                "s8": {
                    "length": 16384,
                    "launch_ns": [2_900_000.0, 2_950_000.0, 3_000_000.0],
                    "samples": [178.0, 180.0, 182.0],
                },
            },
            "aic_fixpipe_bw_per_core_by_mode": [
                {
                    "mode": mode,
                    "dst_level": dst_level,
                    "active_cores": ai_cores,
                    "tile_m": 128,
                    "tile_n": 128,
                    "length": 2048,
                    "launch_ns": [1_700_000.0, 1_720_000.0, 1_750_000.0],
                    "bw_per_core_gbps": [bw - 2.0, bw, bw + 2.0],
                }
                for mode, warm_bw, cold_bw in (
                    ("f32_to_f32", 160.0, 72.0),
                    ("f32_to_f16", 140.0, 68.0),
                    ("f32_to_bf16", 138.0, 67.0),
                    ("i32_to_f16_deq", 132.0, 65.0),
                    ("f32_to_i8_quant", 96.0, 52.0),
                )
                for dst_level, bw in (("gm_warm_l2", warm_bw), ("gm_cold", cold_bw))
            ],
            "aiv_mte3_write_bw_by_transfer_size": [
                {
                    "mem_level": level,
                    "active_cores": ac,
                    "chunk_bytes": chunk,
                    "length": 2048,
                    "launch_ns": [1_550_000.0, 1_570_000.0, 1_590_000.0],
                    "gbps": [bw * 0.99, bw, bw * 1.01],
                }
                for level, scale in (("l2", 1.0), ("dram", 0.42))
                for ac, cscale in ((1, 0.08), (ai_cores, 0.95))
                for chunk, base in (
                    (256, 400.0),
                    (1024, 1200.0),
                    (4096, 2600.0),
                    (16384, 3800.0),
                    (65536, 4200.0),
                )
                for bw in (base * scale * cscale,)
            ],
            "aic_scalar_issue_rate_per_core_gips": {
                "length": 32768,
                "launch_ns": [1_720_000.0, 1_750_000.0, 1_780_000.0],
                "samples": [1.75, 1.78, 1.81],
            },
            "aic_scalar_op_ns": {
                "length": 32768,
                "launch_ns": [1_560_000.0, 1_580_000.0, 1_600_000.0],
                "samples": [0.55, 0.56, 0.57],
            },
            "aic_scalar_gm_read_ns": {
                "length": 16384,
                "launch_ns": [1_920_000.0, 1_950_000.0, 1_980_000.0],
                "samples": [118.0, 121.0, 124.0],
            },
        }
    )
    return raw


def _write_910b2_ini(tmp_path: Path) -> Path:
    ini = tmp_path / "Ascend910B2.ini"
    ini.write_text(
        "[SoCInfo]\n"
        "ai_core_cnt=24\n"
        "cube_core_cnt=24\n"
        "vector_core_cnt=48\n"
        "l2_size=201326592\n"
        "[AICoreSpec]\n"
        "l1_size=524288\n"
        "l0_a_size=65536\n"
        "l0_b_size=65536\n"
        "l0_c_size=131072\n"
        "ub_size=196608\n"
        "cube_freq=1800\n",
        encoding="utf-8",
    )
    return ini


def test_build_ascend_profile_v04_fields_pass_schema_and_check(tmp_path: Path) -> None:
    ini = _write_910b2_ini(tmp_path)
    profile = build_ascend_profile(
        _v04_raw_ascend(24),
        soc_name="Ascend910B2",
        sku="Huawei Ascend 910B2",
        driver_version="26.2.rc1",
        toolkit_version="CANN 9.2.1",
        platform_ini=ini,
    )
    assert profile["provenance"]["suite_version"] == SUITE_VERSION
    assert profile["provenance"]["profile_revision"] == PROFILE_REVISION
    assert profile["specs"]["sm_count"] == 24

    mma = profile["measured"]["compute"]["mma_tflops_per_sm_by_warps"]
    assert "cube.mmad:i8:i8:i32:16x16x32" in mma
    assert "cube.mmad:i4:i4:i32:16x16x64" in mma
    assert (
        mma["cube.mmad:i8:i8:i32:16x16x32"][0]["tflops_per_sm"]["launch"]["min_ns"] == 1_610_000.0
    )
    assert any(s["a_dtype"] == "i8" and s["k"] == 32 for s in profile["specs"]["mma_shapes"])
    assert any(s["a_dtype"] == "i4" and s["k"] == 64 for s in profile["specs"]["mma_shapes"])

    mem = profile["measured"]["memory"]
    assert mem["aic_mte1_bw_per_sm_gbps"]["value"] == 457.0
    assert set(mem["aic_mte1_transpose_bw_per_sm_by_dtype"]) == {"bf16", "f16", "i8"}
    assert mem["aic_mte1_transpose_bw_per_sm_by_dtype"]["i8"]["value"] == 180.0
    assert len(mem["aic_fixpipe_bw_per_sm_by_mode"]) == 10
    assert len(mem["aiv_mte3_write_bw_by_transfer_size"]) == 20
    assert (
        mem["gmem_load_issue_controlled"][0]["issue_rate_gwarp_inst_per_sm"]["launch"]["length"]
        == 6144
    )

    assert profile["measured"]["compute"]["aic_scalar_issue_rate_per_sm_gips"]["value"] == 1.78
    assert profile["measured"]["pipeline"]["aic_scalar_op_ns"]["value"] == 0.56
    assert profile["measured"]["pipeline"]["aic_scalar_gm_read_ns"]["value"] == 121.0

    validate_profile(profile, schema_path=SCHEMA_PATH)
    out = tmp_path / "ascend910b2.json"
    out.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    errors, summary = check(out)
    assert errors == [], errors
    assert summary is not None and "Huawei Ascend 910B2, ascend910b2" in summary


def test_build_ascend_profile_backwards_compatible_without_v04_keys(tmp_path: Path) -> None:
    ini = _write_910b2_ini(tmp_path)
    profile = build_ascend_profile(
        _minimal_raw_ascend(24),
        soc_name="Ascend910B2",
        sku="Huawei Ascend 910B2",
        platform_ini=ini,
    )
    mem = profile["measured"]["memory"]
    assert "aic_mte1_bw_per_sm_gbps" not in mem
    assert "aic_mte1_transpose_bw_per_sm_by_dtype" not in mem
    assert "aic_fixpipe_bw_per_sm_by_mode" not in mem
    assert "aiv_mte3_write_bw_by_transfer_size" not in mem
    assert "aic_scalar_issue_rate_per_sm_gips" not in profile["measured"]["compute"]
    assert (
        "cube.mmad:i8:i8:i32:16x16x32"
        not in profile["measured"]["compute"]["mma_tflops_per_sm_by_warps"]
    )
    validate_profile(profile, schema_path=SCHEMA_PATH)


def test_build_ascend_profile_infers_core_counts_without_platform_ini() -> None:
    profile = build_ascend_profile(
        _v04_raw_ascend(24),
        soc_name="Ascend910B2",
        sku="Huawei Ascend 910B2",
    )
    assert profile["specs"]["sm_count"] == 24
    assert profile["specs"]["ascend"]["cube_cores"] == 24
    assert profile["specs"]["ascend"]["vector_cores"] == 48
    validate_profile(profile, schema_path=SCHEMA_PATH)


def test_semantic_checks_reject_bad_fixpipe_and_mte3_points(tmp_path: Path) -> None:
    ini = _write_910b2_ini(tmp_path)
    base = build_ascend_profile(
        _v04_raw_ascend(24),
        soc_name="Ascend910B2",
        sku="Huawei Ascend 910B2",
        platform_ini=ini,
    )

    bad_fp_sm = copy.deepcopy(base)
    bad_fp_sm["measured"]["memory"]["aic_fixpipe_bw_per_sm_by_mode"][0]["active_sms"] = 25
    with pytest.raises(ProfileValidationError, match="aic_fixpipe_bw_per_sm_by_mode"):
        validate_profile(bad_fp_sm, schema_path=SCHEMA_PATH)

    bad_fp_dup = copy.deepcopy(base)
    fp_list = bad_fp_dup["measured"]["memory"]["aic_fixpipe_bw_per_sm_by_mode"]
    fp_list.append(copy.deepcopy(fp_list[0]))
    with pytest.raises(ProfileValidationError, match="duplicate point"):
        validate_profile(bad_fp_dup, schema_path=SCHEMA_PATH)

    bad_mte3_order = copy.deepcopy(base)
    mte3 = bad_mte3_order["measured"]["memory"]["aiv_mte3_write_bw_by_transfer_size"]
    mte3[1]["chunk_bytes"] = mte3[0]["chunk_bytes"]
    with pytest.raises(ProfileValidationError, match="strictly increasing"):
        validate_profile(bad_mte3_order, schema_path=SCHEMA_PATH)

    bad_mte3_peak = copy.deepcopy(base)
    mte3_dram = [
        pt
        for pt in bad_mte3_peak["measured"]["memory"]["aiv_mte3_write_bw_by_transfer_size"]
        if pt["mem_level"] == "dram"
    ]
    mte3_dram[-1]["bw_gbps"]["value"] = 3000.0
    mte3_dram[-1]["bw_gbps"]["ci95_low"] = 2990.0
    mte3_dram[-1]["bw_gbps"]["ci95_high"] = 3010.0
    with pytest.raises(ProfileValidationError, match="exceeds dram_bw_write_gbps"):
        validate_profile(bad_mte3_peak, schema_path=SCHEMA_PATH)

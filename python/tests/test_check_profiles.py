"""Tests for profile collection L1 mapping and scripts/check_profiles.py sanity gates."""

from __future__ import annotations

import copy
from pathlib import Path

from virtualgpu.profile import load_profile

from microbench.collect_profile import (
    BUILD_MODES,
    arch_carveout_options,
    arch_mma_shapes,
    arch_unified_l1_bytes,
    build_profile,
)
from scripts.check_profiles import (
    SANITY_CHECK_ALLOWLIST,
    check,
    launch_errors,
    not_applicable_errors,
    sanity_errors,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE_PROFILE = REPO_ROOT / "schemas" / "examples" / "profile_example.json"


def test_arch_unified_l1_bytes_includes_reserved_l1() -> None:
    assert arch_unified_l1_bytes(7, 5, 65536) == 98304
    assert arch_unified_l1_bytes(8, 0, 167936) == 196608
    assert arch_unified_l1_bytes(8, 6, 102400) == 131072
    assert arch_unified_l1_bytes(8, 7, 167936) == 196608
    assert arch_unified_l1_bytes(8, 9, 102400) == 131072
    assert arch_unified_l1_bytes(9, 0, 233472) == 262144
    assert arch_unified_l1_bytes(10, 0, 233472) == 262144
    assert arch_unified_l1_bytes(10, 3, 233472) == 262144
    assert arch_unified_l1_bytes(12, 0, 102400) == 131072
    assert arch_unified_l1_bytes(12, 1, 102400) == 131072
    assert arch_unified_l1_bytes(99, 0, 524288) == 524288


def test_example_and_clean_profiles_pass_sanity_errors() -> None:
    example = load_profile(EXAMPLE_PROFILE)
    assert sanity_errors(example) == []

    for name in (
        "ascend910b2.json",
        "ascend910b3.json",
        "gb10.json",
        "l4.json",
        "l40s.json",
        "rtx3070.json",
        "rtx4070.json",
        "rtxpro5000-72gb.json",
        "rtxpro6000.json",
        "t4.json",
    ):
        path = REPO_ROOT / "profiles" / name
        if path.is_file():
            errors, summary = check(path)
            assert errors == [], f"{name}: {errors}"
            assert summary is not None


def test_sanity_rejects_inflated_dram_write_bw() -> None:
    profile = copy.deepcopy(load_profile(EXAMPLE_PROFILE))
    profile["identity"]["sku"] = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
    mem = profile["measured"]["memory"]
    mem["dram_bw_read_gbps"]["value"] = 1510.4
    mem["dram_bw_read_gbps"]["ci95_low"] = 1500.0
    mem["dram_bw_read_gbps"]["ci95_high"] = 1520.0
    mem["dram_bw_by_active_sms"][-1]["bw_gbps"]["value"] = 1510.4
    mem["dram_bw_write_gbps"]["value"] = 1962.7
    mem["dram_bw_write_gbps"]["ci95_low"] = 1950.0
    mem["dram_bw_write_gbps"]["ci95_high"] = 1970.0

    errs = sanity_errors(profile)
    assert any("exceeds theoretical DRAM peak" in e for e in errs)
    assert any("exceeds 1.15x dram_bw_read_gbps" in e for e in errs)


def test_sanity_rejects_active_sm_curve_drop_and_shortfall() -> None:
    profile = copy.deepcopy(load_profile(EXAMPLE_PROFILE))
    curve = profile["measured"]["memory"]["dram_bw_by_active_sms"]
    curve[-1]["bw_gbps"]["value"] = curve[-2]["bw_gbps"]["value"] * 0.65

    errs = sanity_errors(profile)
    assert any("drops below 0.90x previous point" in e for e in errs)
    assert any("is below 0.90x dram_bw_read_gbps" in e for e in errs)


def test_sanity_accepts_cp_async_l2_ceiling_when_ld_global_is_capped() -> None:
    profile = copy.deepcopy(load_profile(EXAMPLE_PROFILE))
    mem = profile["measured"]["memory"]
    mem["l2_bw_read_gbps"]["value"] = 5000.0
    mem["l2_bw_by_active_sms"][-1]["bw_gbps"]["value"] = 2980.0

    errs_without_cp = sanity_errors(profile)
    assert any("full-chip L2 active-SM curve ceiling" in e for e in errs_without_cp)

    cp_curve = copy.deepcopy(mem["l2_bw_by_active_sms"])
    cp_curve[-1]["bw_gbps"]["value"] = 4950.0
    mem["l2_bw_by_active_sms_cp_async"] = cp_curve
    assert sanity_errors(profile) == []


def test_sanity_rejects_missing_reserved_l1_capacity() -> None:
    profile = copy.deepcopy(load_profile(EXAMPLE_PROFILE))
    smem = profile["specs"]["shared_mem_per_sm_bytes"]
    profile["specs"]["l1_size_bytes"] = smem
    profile["specs"]["l1_smem_unified_bytes"] = smem

    errs = sanity_errors(profile)
    assert any("must exceed specs.shared_mem_per_sm_bytes" in e for e in errs)


def test_issue8_allowlist_skips_sanity_until_recollected() -> None:
    for rel in ("profiles/a100-80gb.json",):
        path = REPO_ROOT / rel
        if not path.is_file():
            continue
        assert rel in SANITY_CHECK_ALLOWLIST
        raw_errs = sanity_errors(load_profile(path))
        assert len(raw_errs) >= 2
        errs_skipped, summary = check(path, skip_sanity=True)
        assert errs_skipped == []
        assert summary is not None


def test_long_launch_profile_requires_launch_of_every_timed_value() -> None:
    profile = load_profile(REPO_ROOT / "profiles" / "gb10.json")
    profile["provenance"]["capture_protocol"] = {
        "minimum_launch_ns": 1e6,
        "freeze_manifest_sha256": "0" * 64,
        "rounds": [],
        "rule_three": {},
    }
    errors = launch_errors(profile)
    assert errors and all("no launch record" in e for e in errors)
    for leaf in [profile["measured"]["compute"]["fp32_fma_tflops"]]:
        leaf["launch"] = {"length": 40000, "min_ns": 0.9e6, "median_ns": 1.0e6}
    assert any("fp32_fma_tflops: launch of 900000 ns" in e for e in launch_errors(profile))
    spill = profile["measured"]["memory"]["spill_reload_latency_by_count"][0]
    assert not any("extra_ns_vs_zero" in e for e in launch_errors(profile))
    assert any(
        e.startswith("measured.memory.spill_reload_latency_by_count[0].iter_time_ns")
        for e in launch_errors(profile)
    )
    assert "extra_ns_vs_zero" in spill


def test_long_launch_check_skips_every_value_of_a_derived_field() -> None:
    # serial_stage_overhead_ns holds an intercept and a slope per point, fitted, not timed.
    profile = load_profile(REPO_ROOT / "profiles" / "gb10.json")
    profile["provenance"]["capture_protocol"] = {
        "minimum_launch_ns": 1e6,
        "freeze_manifest_sha256": "0" * 64,
        "rounds": [],
        "rule_three": {},
    }
    assert profile["measured"]["compute"]["serial_stage_overhead_ns"][0]["intercept_ns"]
    assert not any("serial_stage_overhead_ns" in e for e in launch_errors(profile))


def test_long_launch_profile_names_the_modes_that_do_not_apply_on_its_arch() -> None:
    from microbench import long_launch, profile_launch

    protocol = {
        "minimum_launch_ns": 1e6,
        "freeze_manifest_sha256": "0" * 64,
        "rounds": [],
        "rule_three": {},
    }
    t4 = load_profile(REPO_ROOT / "profiles" / "t4.json")
    t4["provenance"]["capture_protocol"] = copy.deepcopy(protocol)
    assert any("expected" in e for e in not_applicable_errors(t4))  # no record on sm_75
    record = profile_launch.not_captured(long_launch.not_applicable(7, 5))
    t4["provenance"]["capture_protocol"]["not_applicable"] = record
    assert not_applicable_errors(t4) == []
    t4["measured"]["memory"]["l2_merge_by_sharing"] = []
    assert not_applicable_errors(t4) == [
        "measured.memory.l2_merge_by_sharing: its mode l2-merge does not apply on this architecture"
    ]

    gb10 = load_profile(REPO_ROOT / "profiles" / "gb10.json")
    gb10["provenance"]["capture_protocol"] = copy.deepcopy(protocol)
    assert not_applicable_errors(gb10) == []
    gb10["provenance"]["capture_protocol"]["not_applicable"] = record
    assert any("expected []" in e for e in not_applicable_errors(gb10))


def test_sanity_rejects_mma_drop_with_more_warps() -> None:
    profile = copy.deepcopy(load_profile(EXAMPLE_PROFILE))
    curve = next(iter(profile["measured"]["compute"]["mma_tflops_per_sm_by_warps"].values()))
    curve[-1]["tflops_per_sm"]["value"] = curve[-2]["tflops_per_sm"]["value"] * 0.85

    errs = sanity_errors(profile)
    assert any("mma_tflops_per_sm_by_warps" in e and "drops below 0.90x" in e for e in errs)


def test_sanity_rejects_rescan_hit_rate_rising_past_l2() -> None:
    profile = copy.deepcopy(load_profile(EXAMPLE_PROFILE))

    def point(ratio: float, hit: float) -> dict:
        return {"working_set_ratio_to_l2": ratio, "estimated_hit_rate": {"value": hit}}

    rescan = [point(0.25, 0.5), point(0.5, 1.0), point(1.0, 1.0), point(2.0, 0.0)]
    profile["measured"]["memory"]["l2_rescan_hit_rate_by_working_set"] = rescan
    assert sanity_errors(profile) == []

    rescan.append(point(3.0, 0.15))
    errs = sanity_errors(profile)
    assert any("l2_rescan_hit_rate_by_working_set[4]" in e for e in errs)


def test_sm75_carveout_and_mma_shapes() -> None:
    assert arch_carveout_options(7, 5, 65536) == [32768, 65536]
    assert arch_mma_shapes(7, 5) == [
        {
            "op_class": "mma.sync",
            "a_dtype": "f16",
            "b_dtype": "f16",
            "acc_dtype": "f32",
            "m": 16,
            "n": 8,
            "k": 8,
        },
    ]
    assert len(arch_mma_shapes(8, 0)) == 2


def test_sm75_t4_build_profile_passes_check_and_predicts(tmp_path: Path) -> None:
    import json

    from virtualgpu import _core

    query = {
        "device": 0,
        "name": "Tesla T4",
        "major": 7,
        "minor": 5,
        "integrated": False,
        "runtime_version": 12080,
        "driver_version": 55054,
        "sm_count": 40,
        "warp_size": 32,
        "max_threads_per_sm": 1024,
        "max_warps_per_sm": 32,
        "max_blocks_per_sm": 16,
        "max_threads_per_block": 1024,
        "registers_per_sm": 65536,
        "registers_per_block": 65536,
        "shared_mem_per_sm_bytes": 65536,
        "shared_mem_per_block_bytes": 49152,
        "max_shared_mem_per_block_optin_bytes": 65536,
        "reserved_shared_mem_per_cta_bytes": 0,
        "l2_size_bytes": 4194304,
        "total_global_mem_bytes": 15828320256,
        "memory_bus_width_bits": 256,
        "clock_khz": 1590000,
        "mem_clock_khz": 5001000,
    }
    dram_s = [260.0, 261.0, 260.5]
    l2_s = [1100.0, 1105.0, 1102.0]
    lat_s = [25.0, 25.2, 25.1]
    warp_rate = [{"warps_per_sm": 4, "rate_gwarp_inst_per_sm_samples": [0.75, 0.76, 0.75]}]
    raws = {
        "dram-bw": {
            "read_curve": [
                {"target_sms": 1, "gbps_samples": [35.0, 35.2, 35.1]},
                {"target_sms": 40, "gbps_samples": dram_s},
            ],
            "write_full": [{"gbps_samples": [245.0, 246.0, 245.5]}],
        },
        "mma": {
            "mma": {
                "mma.sync:f16:f16:f32:16x8x8": [
                    {"mma_warps_per_sm": 1, "tflops_per_sm_samples": [0.8, 0.81, 0.8]},
                    {"mma_warps_per_sm": 4, "tflops_per_sm_samples": [1.55, 1.56, 1.55]},
                    {"mma_warps_per_sm": 8, "tflops_per_sm_samples": [1.56, 1.57, 1.56]},
                ]
            },
            "fp32_fma_tflops_samples": [7.8, 7.9, 7.85],
        },
        "l2": {
            "read_curve": [
                {"target_sms": 1, "gbps_samples": [55.0, 55.5, 55.2]},
                {"target_sms": 40, "gbps_samples": l2_s},
            ],
            "read_curve_cp_async": [],
            "write_full_gbps_samples": [980.0, 985.0, 982.0],
            "capacity_sweep": [
                {"working_set_bytes": 393216, "median_gbps": 1100.0},
                {"working_set_bytes": 1048576, "median_gbps": 1095.0},
                {"working_set_bytes": 3932160, "median_gbps": 1020.0},
                {"working_set_bytes": 4390912, "median_gbps": 620.0},
                {"working_set_bytes": 8388608, "median_gbps": 270.0},
                {"working_set_bytes": 10485760, "median_gbps": 262.0},
            ],
        },
        "cp-async": {
            "cp_async_bw_per_sm_gbps_samples": [],
            "smem_bw_per_sm_gbps_samples": [165.0, 166.0, 165.5],
        },
        "latency": {
            "smem_latency_ns_samples": lat_s,
            "l2_latency_ns_samples": [135.0, 136.0, 135.5],
            "l2_latency_loaded_ns_samples": [220.0, 222.0, 221.0],
            "dram_latency_ns_samples": [290.0, 292.0, 291.0],
            "dram_latency_loaded_ns_samples": [480.0, 485.0, 482.0],
        },
        "launch": {
            "device_launch_overhead_us_samples": [3.1, 3.2, 3.15],
            "host_launch_overhead_us_samples": [5.2, 5.4, 5.3],
            "per_cta_launch_latency_ns_samples": [12.0, 12.2, 12.1],
        },
        "latency-curve": {
            "dram_latency_by_bw": [
                {
                    "bg_blocks": 0,
                    "bg_threads": 0,
                    "achieved_bw_gbps_samples": [0.0],
                    "latency_ns_samples": [290.0, 291.0],
                },
                {
                    "bg_blocks": 39,
                    "bg_threads": 256,
                    "achieved_bw_gbps_samples": [230.0],
                    "latency_ns_samples": [470.0, 472.0],
                },
            ],
            "l2_latency_by_bw": [
                {
                    "bg_blocks": 0,
                    "bg_threads": 0,
                    "achieved_bw_gbps_samples": [0.0],
                    "latency_ns_samples": [135.0, 136.0],
                },
                {
                    "bg_blocks": 39,
                    "bg_threads": 256,
                    "achieved_bw_gbps_samples": [950.0],
                    "latency_ns_samples": [215.0, 217.0],
                },
            ],
        },
        "l2-rescan": {
            "points": [
                {
                    "working_set_bytes": 1048576,
                    "ratio_to_l2": 0.25,
                    "pass1_bw_gbps_samples": dram_s,
                    "pass2_bw_gbps_samples": l2_s,
                },
                {
                    "working_set_bytes": 4194304,
                    "ratio_to_l2": 1.0,
                    "pass1_bw_gbps_samples": dram_s,
                    "pass2_bw_gbps_samples": [800.0, 805.0, 802.0],
                },
                {
                    "working_set_bytes": 8388608,
                    "ratio_to_l2": 2.0,
                    "pass1_bw_gbps_samples": dram_s,
                    "pass2_bw_gbps_samples": [265.0, 266.0, 265.5],
                },
            ]
        },
        "mlp": {
            "dram_bw_by_bytes_in_flight": [
                {
                    "issue_mode": "ld_global_v4",
                    "bytes_in_flight": 4096,
                    "active_ctas": 1,
                    "bytes_per_cta": 4096,
                    "gbps_samples": [14.0, 14.2, 14.1],
                },
                {
                    "issue_mode": "ld_global_v4",
                    "bytes_in_flight": 655360,
                    "active_ctas": 40,
                    "bytes_per_cta": 16384,
                    "gbps_samples": dram_s,
                },
            ],
            "l2_bw_by_bytes_in_flight": [
                {
                    "issue_mode": "ld_global_v4",
                    "bytes_in_flight": 4096,
                    "active_ctas": 1,
                    "bytes_per_cta": 4096,
                    "gbps_samples": [30.0, 30.2, 30.1],
                },
                {
                    "issue_mode": "ld_global_v4",
                    "bytes_in_flight": 655360,
                    "active_ctas": 40,
                    "bytes_per_cta": 16384,
                    "gbps_samples": l2_s,
                },
            ],
        },
        "closed-loop": {
            "dram_closed_loop": [
                {
                    "issue_mode": "ld_global_v4",
                    "tokens": 0,
                    "active_ctas": 40,
                    "stage_bytes": 4096,
                    "compute_ns": 0.0,
                    "bw_gbps_samples": [240.0, 241.0, 240.5],
                    "turnaround_ns_samples": [680.0, 682.0, 681.0],
                }
            ],
            "l2_closed_loop": [
                {
                    "issue_mode": "ld_global_v4",
                    "tokens": 0,
                    "active_ctas": 40,
                    "stage_bytes": 4096,
                    "compute_ns": 0.0,
                    "bw_gbps_samples": [960.0, 965.0, 962.0],
                    "turnaround_ns_samples": [170.0, 171.0, 170.5],
                }
            ],
        },
        "l2-merge": {"l2_merge_by_sharing": []},
        "stage-overhead": {
            "stage_sync_overhead_ns": [
                {
                    "issue_mode": "ld_global_v4",
                    "num_warps": 4,
                    "tokens": 0,
                    "overhead_ns_samples": [28.0, 28.2, 28.1],
                }
            ],
            "fixed_sync_ns": [
                {"num_warps": 4, "tokens": 1, "overhead_ns_samples": [14.0, 14.2, 14.1]},
                {"num_warps": 8, "tokens": 1, "overhead_ns_samples": [18.0, 18.2, 18.1]},
            ],
            "min_async_roundtrip_ns_samples": [],
        },
        "closed-loop-mma": {"dram_closed_loop_mma": []},
        "mma-chain": {
            "mma_chain_latency": [
                {
                    "variant": "mma_only_independent",
                    "num_warps": 4,
                    "tile_bytes": 0,
                    "ldmatrix_x4_per_warp": 0,
                    "mma_chain_len": 4,
                    "stage_time_ns_samples": [32.0, 32.2, 32.1],
                },
                {
                    "variant": "mma_only_independent",
                    "num_warps": 4,
                    "tile_bytes": 0,
                    "ldmatrix_x4_per_warp": 0,
                    "mma_chain_len": 16,
                    "stage_time_ns_samples": [92.0, 92.4, 92.2],
                },
            ]
        },
        "serial-fill": {
            "serial_stage_fill": [
                {
                    "transfer_mode": "ld_st",
                    "read_mode": "fill_only",
                    "num_warps": 4,
                    "stage_bytes": 4096,
                    "active_ctas": 40,
                    "stage_time_ns_samples": [180.0, 182.0, 181.0],
                    "effective_bytes_per_ns_samples": [22.6, 22.5, 22.6],
                }
            ]
        },
        "sync-loop": {
            "sync_stage_loop": [
                {
                    "mem_level": "dram",
                    "transfer_mode": "ld_st_sync",
                    "ctas_per_sm": 1,
                    "active_ctas": 40,
                    "num_warps": 4,
                    "stage_bytes": 4096,
                    "mma_chain_len": 16,
                    "solo_compute_ns": 90.0,
                    "bw_gbps_samples": [210.0, 212.0, 211.0],
                    "turnaround_ns_samples": [780.0, 782.0, 781.0],
                    "mma_tflops_per_sm_samples": [0.42, 0.43, 0.42],
                }
            ]
        },
        "gmem-issue": {
            "gmem_load_issue_per_sm": [
                {
                    "active_sms": 40,
                    "load_width_bytes": 16,
                    "num_warps": 8,
                    "issue_rate_gwarp_inst_per_sm_samples": [0.4, 0.41, 0.4],
                    "delivered_bw_per_sm_gbps_samples": [25.6, 26.2, 25.6],
                }
            ]
        },
        "spill-latency": {
            "reload_latency_by_count": [
                {
                    "regime": "l1_hit",
                    "dependency_mode": "batch_before_dep",
                    "num_warps": 4,
                    "resident_threads_per_sm": 128,
                    "frame_bytes_per_thread": 256,
                    "reload_count": 0,
                    "iter_time_ns_samples": [15.0, 15.1, 15.0],
                },
                {
                    "regime": "l1_hit",
                    "dependency_mode": "batch_before_dep",
                    "num_warps": 4,
                    "resident_threads_per_sm": 128,
                    "frame_bytes_per_thread": 256,
                    "reload_count": 4,
                    "iter_time_ns_samples": [27.0, 27.2, 27.1],
                },
            ]
        },
        "strided-mlp": {"dram_bw_by_bytes_in_flight_strided": []},
        "sfu-shfl": {
            "sfu_issue_rate_per_sm_gips": warp_rate,
            "sfu_rcp_issue_rate_per_sm_gips": warp_rate,
            "shfl_issue_rate_per_sm_gips": warp_rate,
            "shfl_idx_issue_rate_per_sm_gips": warp_rate,
            "shfl_latency_ns_samples": [18.0, 18.2, 18.1],
        },
        "mma-softmax-chain": {
            "mma_softmax_chain": [
                {
                    "ctas_per_sm": 1,
                    "num_warps": 4,
                    "mma_per_half": 16,
                    "softmax_ops": 8,
                    "solo_mma_ns": 180.0,
                    "solo_softmax_ns": 60.0,
                    "iter_time_ns_samples": [245.0, 246.0, 245.5],
                }
            ]
        },
        "sync-loop-ablation": {
            "sync_stage_loop_ablation": [
                {
                    "variant": "ld_st_sync",
                    "ctas_per_sm": 1,
                    "active_ctas": 40,
                    "num_warps": 4,
                    "stage_bytes": 4096,
                    "mma_chain_len": 16,
                    "bw_gbps_samples": [210.0, 211.0, 210.5],
                    "turnaround_ns_samples": [780.0, 782.0, 781.0],
                }
            ]
        },
        "gmem-issue-controlled": {
            "gmem_load_issue_controlled": [
                {
                    "load_width_bytes": 16,
                    "batch_loads_per_thread": 4,
                    "num_warps": 4,
                    "bytes_in_flight": 8192,
                    "issue_rate_gwarp_inst_per_sm_samples": [0.38, 0.39, 0.38],
                    "delivered_bw_per_sm_gbps_samples": [24.3, 25.0, 24.3],
                }
            ]
        },
        "l1-carveout": {
            "l1_carveout_sweep": [
                {
                    "smem_carveout_bytes": 0,
                    "points": [
                        {"ws_bytes": 4096, "latency_ns_samples": [22.0, 22.1, 22.0]},
                        {"ws_bytes": 8192, "latency_ns_samples": [22.1, 22.2, 22.1]},
                        {"ws_bytes": 16384, "latency_ns_samples": [22.2, 22.3, 22.2]},
                        {"ws_bytes": 65536, "latency_ns_samples": [130.0, 131.0, 130.5]},
                        {"ws_bytes": 81920, "latency_ns_samples": [132.0, 133.0, 132.5]},
                        {"ws_bytes": 98304, "latency_ns_samples": [134.0, 135.0, 134.5]},
                        {"ws_bytes": 131072, "latency_ns_samples": [135.0, 136.0, 135.5]},
                    ],
                },
                {
                    "smem_carveout_bytes": 65536,
                    "points": [
                        {"ws_bytes": 4096, "latency_ns_samples": [22.0, 22.1, 22.0]},
                        {"ws_bytes": 8192, "latency_ns_samples": [22.1, 22.2, 22.1]},
                        {"ws_bytes": 16384, "latency_ns_samples": [22.2, 22.3, 22.2]},
                        {"ws_bytes": 32768, "latency_ns_samples": [128.0, 129.0, 128.5]},
                        {"ws_bytes": 49152, "latency_ns_samples": [132.0, 133.0, 132.5]},
                        {"ws_bytes": 65536, "latency_ns_samples": [134.0, 135.0, 134.5]},
                        {"ws_bytes": 98304, "latency_ns_samples": [135.0, 136.0, 135.5]},
                    ],
                },
            ]
        },
        "sync-loop-multicta": {"sync_stage_loop": []},
        "sync-loop-reconcile": {"sync_stage_loop": []},
    }

    profile = build_profile(
        query,
        raws["dram-bw"],
        {"sm_count": 40, "probes": []},
        *[raws[m] for m in BUILD_MODES[1:]],
        [{"sm_clock_mhz": 1590.0, "mem_clock_mhz": 5001.0}],
    )

    assert profile["identity"]["arch"] == "sm_75"
    assert profile["provenance"]["profile_revision"] == "0.24.0-posthoc"
    assert profile["provenance"]["suite_version"] == "0.24.0"
    assert profile["specs"]["capabilities"]["cp_async"] is False
    assert profile["specs"]["l1_size_bytes"] == 98304
    assert profile["specs"]["shared_mem_carveout_options_bytes"] == [32768, 65536]
    assert profile["measured"]["async_pipeline"]["cp_async_bw_per_sm_gbps"] is None
    assert profile["measured"]["pipeline"]["min_async_roundtrip_ns"] is None
    assert profile["measured"]["pipeline"]["fixed_sync_ns"][0]["overhead_ns"]["method"] == (
        "cuda_empty_bar_sync"
    )
    assert "dram_bw_by_bytes_in_flight_strided" not in profile["measured"]["memory"]
    assert "dram_closed_loop_mma" not in profile["measured"]["memory"]
    assert "l2_merge_by_sharing" not in profile["measured"]["memory"]

    out_path = tmp_path / "t4.json"
    out_path.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    errors, summary = check(out_path)
    assert errors == [], errors
    assert summary is not None and "Tesla T4, sm_75" in summary

    # Verify check_profiles catches impossible DRAM bandwidth for all three T4 SKU aliases.
    for sku_alias in ("NVIDIA T4", "NVIDIA Tesla T4", "Tesla T4"):
        inflated = copy.deepcopy(profile)
        inflated["identity"]["sku"] = sku_alias
        inflated["measured"]["memory"]["dram_bw_read_gbps"]["value"] = 335.0
        inflated["measured"]["memory"]["dram_bw_read_gbps"]["ci95_high"] = 340.0
        inflated["measured"]["memory"]["dram_bw_by_active_sms"][-1]["bw_gbps"]["value"] = 335.0
        assert any("exceeds theoretical DRAM peak" in e for e in sanity_errors(inflated)), sku_alias

    # Verify sm_80+ still rejects empty cp.async results instead of silently dropping or nulling.
    import pytest
    from virtualgpu.profile import ProfileValidationError

    query_sm80 = {**query, "major": 8, "minor": 0, "name": "NVIDIA A100-SXM4-40GB"}
    valid_sm80_raws = copy.deepcopy(raws)
    sm80_mma_pts = [
        {"mma_warps_per_sm": 1, "tflops_per_sm_samples": [0.8, 0.81, 0.8]},
        {"mma_warps_per_sm": 4, "tflops_per_sm_samples": [1.55, 1.56, 1.55]},
        {"mma_warps_per_sm": 8, "tflops_per_sm_samples": [1.56, 1.57, 1.56]},
    ]
    valid_sm80_raws["mma"]["mma"] = {
        "mma.sync:f16:f16:f32:16x8x16": sm80_mma_pts,
        "mma.sync:bf16:bf16:f32:16x8x16": sm80_mma_pts,
    }
    valid_sm80_raws["cp-async"]["cp_async_bw_per_sm_gbps_samples"] = [25.0, 25.2, 25.1]
    valid_sm80_raws["stage-overhead"]["min_async_roundtrip_ns_samples"] = [150.0, 151.0, 150.5]
    valid_sm80_raws["strided-mlp"]["dram_bw_by_bytes_in_flight_strided"] = [
        {
            "segment_bytes": 16,
            "stride_bytes": 128,
            "active_ctas": 40,
            "bytes_per_cta": 4096,
            "bytes_in_flight": 163840,
            "gbps_samples": [210.0, 211.0, 210.5],
        }
    ]
    valid_sm80_raws["closed-loop-mma"]["dram_closed_loop_mma"] = [
        {
            "ctas_per_sm": 1,
            "active_ctas": 40,
            "tokens": 2,
            "num_warps": 4,
            "stage_bytes": 4096,
            "ldmatrix_bytes_per_stage": 0,
            "mma_iters_per_stage": 4,
            "solo_compute_ns": 80.0,
            "bw_gbps_samples": [210.0, 211.0, 210.5],
            "turnaround_ns_samples": [780.0, 782.0, 781.0],
            "mma_tflops_per_sm_samples": [0.42, 0.43, 0.42],
            "tensor_util_samples": [0.5, 0.51, 0.5],
        }
    ]
    valid_sm80_raws["l2-merge"]["l2_merge_by_sharing"] = [
        {
            "active_ctas": 40,
            "sharing": 1,
            "bytes_per_cta": 4096,
            "stagger_stages": 0,
            "turnaround_ns_samples": [300.0, 302.0, 301.0],
            "dram_unique_bw_gbps_samples": [210.0, 211.0, 210.5],
            "l2_to_sm_bw_gbps_samples": [210.0, 211.0, 210.5],
        }
    ]

    def run_sm80(overrides: dict[str, dict[str, object]]) -> dict[str, object]:
        r = copy.deepcopy(valid_sm80_raws)
        for mode, patch in overrides.items():
            r[mode].update(patch)
        return build_profile(
            query_sm80,
            r["dram-bw"],
            {"sm_count": 40, "probes": []},
            *[r[m] for m in BUILD_MODES[1:]],
            [{"sm_clock_mhz": 1410.0, "mem_clock_mhz": 1215.0}],
        )

    sm80_ok = run_sm80({})
    assert sm80_ok["identity"]["arch"] == "sm_80"
    assert sm80_ok["measured"]["async_pipeline"]["cp_async_bw_per_sm_gbps"] is not None
    assert sm80_ok["measured"]["pipeline"]["min_async_roundtrip_ns"] is not None

    with pytest.raises(ValueError, match="no median for empty data"):
        run_sm80({"cp-async": {"cp_async_bw_per_sm_gbps_samples": []}})
    with pytest.raises(ValueError, match="no median for empty data"):
        run_sm80({"stage-overhead": {"min_async_roundtrip_ns_samples": []}})
    for mode, key in (
        ("strided-mlp", "dram_bw_by_bytes_in_flight_strided"),
        ("closed-loop-mma", "dram_closed_loop_mma"),
        ("l2-merge", "l2_merge_by_sharing"),
    ):
        with pytest.raises(ProfileValidationError):
            run_sm80({mode: {key: []}})

    # Verify vgpu-core predicts a synchronous 16x8x8 FP16 GEMM Kernel IR using the T4 profile.
    gemm_ir = json.loads((REPO_ROOT / "schemas" / "examples" / "gemm_sm89.json").read_text())
    gemm_ir["metadata"]["target_arch"] = "sm_75"
    loop = gemm_ir["body"]["pipeline_loop"]
    loop["num_stages"] = 1
    loop["prefetch_distance"] = 0
    loop["async_copy"] = "none"
    for op in loop["ops"]:
        op["stage_offset"] = 0
        if op["kind"] == "mma":
            op["inst_mnk"] = [16, 8, 8]
            op["count"] = 512
    pred = _core.predict(json.dumps(gemm_ir), json.dumps(profile), "cold", 16, 17, False)
    assert pred["status"] == "ok", pred
    assert pred["makespan_ns"] > 0.0

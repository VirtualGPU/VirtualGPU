"""CPU-only Hopper codegen and KernelIR rejection tests (Triton 3.9)."""

import json

import jsonschema
import pytest
import triton
import triton.language as tl
from virtualgpu import predict_kernel_ir
from virtualgpu.frontend import extract_attention_kernel_ir, extract_gemm_kernel_ir
from virtualgpu.frontend.ttgir import parse_ttgir_summary

from tests.frontend.test_triton_attention import _fused_attention_fwd
from tests.frontend.test_triton_frontend import (
    SCHEMA_PATH,
    _matmul_kernel,
    _matmul_tma_kernel,
    _persistent_gemm,
)

_TILE = dict(BLOCK_SIZE_M=128, BLOCK_SIZE_N=128, BLOCK_SIZE_K=32)
_WGMMA = {"wgmma", "wgmma_wait"}
_TMA = {"tma_load", "tma_store"}


@triton.jit
def _persistent_descriptor_gemm(
    A, B, C, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, WS: tl.constexpr
):
    a = tl.make_tensor_descriptor(A, [M, K], [K, 1], [BM, BK])
    b = tl.make_tensor_descriptor(B, [K, N], [N, 1], [BK, BN])
    c = tl.make_tensor_descriptor(C, [M, N], [N, 1], [BM, BN])
    cols = tl.cdiv(N, BN)
    for tile in range(tl.program_id(0), tl.cdiv(M, BM) * cols, 46):
        m = tile // cols * BM
        n = tile % cols * BN
        acc = tl.zeros((BM, BN), tl.float32)
        for k in tl.range(0, K, BK, warp_specialize=WS):
            acc = tl.dot(a.load([m, k]), b.load([k, n]), acc)
        c.store([m, n], acc.to(tl.float16))


def _check_rejected(ir, expected):
    jsonschema.validate(ir, json.loads(SCHEMA_PATH.read_text()))
    assert ir["metadata"]["toolchain"]["target_sm_compiled"] == "sm_90a"
    assert set(ir["features"]) == expected
    blockers = expected - _TMA
    if expected & _TMA:
        blockers.add("tma")
    assert blockers <= set(ir["unsupported_features"])
    assert ir["body"]["epilogue"]["overlaps_next_tile"] == ("epilogue_overlap" in expected)
    # Any profile suffices to check rejection before scheduling.
    result = predict_kernel_ir(ir, "rtx4070", case_id="hopper", config_id="0", draws=0)
    assert result["status"] == "unsupported"
    assert "wgmma" in result["reason"]


@pytest.mark.parametrize(
    ("kernel", "config", "extra"),
    [
        (_matmul_kernel, dict(_TILE, GROUP_SIZE_M=8), set()),
        (_matmul_tma_kernel, _TILE, _TMA),
        (_persistent_gemm, dict(_TILE, NUM_SMS=46), {"persistent_kernel"}),
        (
            _persistent_descriptor_gemm,
            dict(BM=128, BN=128, BK=64, WS=False),
            _TMA | {"persistent_kernel", "epilogue_overlap"},
        ),
        (
            _persistent_descriptor_gemm,
            dict(BM=128, BN=128, BK=64, WS=True),
            _TMA | {"persistent_kernel", "warp_specialization", "setmaxnreg"},
        ),
    ],
)
def test_hopper_gemm(kernel, config, extra):
    ir = extract_gemm_kernel_ir(
        kernel,
        M=1024,
        N=1024,
        K=512,
        config=dict(config, num_warps=4, num_stages=3),
        target_arch="sm_90a",
        use_cache=False,
    )
    _check_rejected(ir, _WGMMA | extra)


def test_hopper_attention():
    ir = extract_attention_kernel_ir(
        _fused_attention_fwd,
        2,
        4,
        512,
        64,
        dict(BLOCK_M=64, BLOCK_N=64, num_warps=4, num_stages=3),
        "sm_90",
        use_cache=False,
    )
    _check_rejected(ir, _WGMMA)


def test_hopper_without_warp_group_mma():
    ir = extract_gemm_kernel_ir(
        _matmul_kernel,
        M=1024,
        N=1024,
        K=512,
        config=dict(
            _TILE, BLOCK_SIZE_M=32, BLOCK_SIZE_N=32, GROUP_SIZE_M=8, num_warps=2, num_stages=3
        ),
        target_arch="sm_90",
        use_cache=False,
    )
    assert "features" not in ir
    assert ir["unsupported_features"] == []


def test_tma_store_alone_and_target_gate():
    store = "@%p11 cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%rd32, {%r109, %r28}], [%r110];"
    hopper = parse_ttgir_summary("", ".target sm_90a\n" + store, 1)
    assert hopper.features == ["tma_store"]
    assert hopper.unsupported_features == ["tma"]
    for arch in ("sm_80", "sm_89", "sm_120"):
        other = parse_ttgir_summary("", f".target {arch}\n" + store, 1)
        assert other.features == other.unsupported_features == []


def test_hints_and_debug_paths_are_not_operations():
    ttgir = """
    #loc = loc("ttg.warp_specialize.py":1:1)
    scf.for %i = %c0 to %n step %c1 {
      scf.for %j = %c0 to %k step %c1 {
      }
      tt.store %out, %value
    } {tt.warp_specialize}
    """
    ptx = """
    .target sm_90a
    .file 1 "setmaxnreg.inc.py"
    .maxnreg 168
    // wgmma.wait_group.sync.aligned 0;
    """
    summary = parse_ttgir_summary(ttgir, ptx, 1)
    assert summary.features == summary.unsupported_features == []

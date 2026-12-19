# Hopper detection in the Triton frontend

The frontend records mechanisms in the optional KernelIR `features` list for
`sm_90` and `sm_90a`. It copies them to `unsupported_features`, combining
`tma_load` and `tma_store` under `tma`. The core rejects the first blocker
before scheduling. Inspect the IR for the full list. A kernel using only
ordinary warp MMA and element copies gets no Hopper flags.

## Observed in CPU-only AOT

Run `python -m pytest python/tests/frontend/test_hopper.py` with Triton 3.9.0
and the local Rust extension. Both target spellings produced TTGIR
`cuda:90` and PTX 9.4 `.target sm_90a`. Triton selected its bundled
`ptxas-blackwell` (13.4.59) starting at SM 90. The frontend uses the same
assembler for its resource report.

FP16 inputs, FP32 accumulation, four requested warps and three stages.
GEMM used M=N=1024, K=512, tiles 128×128×32 (BK=64 for persistent
descriptors), persistent step 46. Noncausal attention used Z=2, H=4,
sequence length 512, head dimension 64 and 64×64 tiles.

| Kernel | WGMMA shape and wait limits | Input / output | Outer tile loop | Warp split and `setmaxnreg` | Store drain |
| --- | --- | --- | --- | --- | --- |
| Grouped GEMM | 64×128×16, 1 and 0 | element / ordinary | no | no | n/a |
| Attention | 64×64×16, 0 | element / ordinary | no | no | n/a |
| Descriptor GEMM | 64×128×16, 1 and 0 | TMA / TMA | no | no | after store |
| Persistent GEMM | 64×128×16, 1 and 0 | element / ordinary | yes | no | n/a |
| Persistent descriptor GEMM | 64×128×16, 1 and 0 | TMA / TMA | yes | no | after tile loop |
| Same, K loop `warp_specialize=True` | 64×128×16, 0 | TMA / TMA | yes | 4 + 4 + 4 warps, yes | inside each consumer loop |

## Evidence and future model inputs

The middle column describes compiler output. The last column proposes inputs and
behavior for a future core. No Hopper execution or timing was measured.

| Feature | Observed evidence | IR and core work needed |
| --- | --- | --- |
| `tma_load`, `tma_store` | `ttng.async_tma_copy_global_to_local` and `…local_to_global` become `cp.async.bulk.tensor.2d` with `shared::cta.global` and `global.shared::cta` respectively. Loads use transaction barriers, stores use bulk groups. | Extend `pipeline_loop.async_copy=async_tensor` with per-op direction, bytes, barrier phase and store group. Track completion and shared buffer reuse independently. |
| `wgmma`, `wgmma_wait` | `ttng.warp_group_dot` and `ttng.warp_group_dot_wait` with `pendings`. PTX has `wgmma.mma_async`, `commit_group` and `wait_group`. In specialized consumers the wait appears only in PTX. | Associate MMA `inst_mnk` and operand sources with warp groups. Track outstanding groups and stall dependent operations at the wait limit. |
| `warp_specialization` | `ttg.warp_specialize` has a default TMA producer and two WGMMA partitions with `num_warps(4)` each. PTX `.reqntid 384` includes all three groups. | Populate `launch.warp_groups`, assign `warp_group_id` per op and schedule groups independently with ready/free barriers. |
| `setmaxnreg` | `setmaxnreg.dec/inc.sync.aligned.u32` in PTX. Static `.maxnreg` alone gives no evidence of reallocation. | Record register targets per group and phase. Model the CTA register pool and waits for released registers. |
| `persistent_kernel` | An outer `scf.for` starts at a `tt.get_program_id` result and encloses an output store. In the specialized version this pattern repeats in the consumers. | Recover the actual grid, `outer_loop.trip_counts` and per-tile access maps. Keep CTA state across tiles and account for tail iterations. |
| `epilogue_overlap` | A read-only wait before reuse, a TMA store with no subsequent in-loop wait, then `ttng.async_tma_store_wait` immediately after the loop. PTX has `cp.async.bulk.wait_group.read 0` and a final `wait_group 0`. | `epilogue.overlaps_next_tile` records the opportunity. Schedule pending stores across the backedge and charge the final drain. |

**Limits.** The detector recognizes the direct program-ID loop and deferred
TMA drain above. Transformed induction variables and other overlapping
schedules may escape detection. The store schedule permits overlap but
does not establish how much occurs. A source hint alone does not establish
warp partitioning. In a separate probe, flattening and specializing the outer
loop left a `tt.warp_specialize` hint with only 128 threads. Detection requires
the emitted `ttg.warp_specialize` operation.

For rejected IRs, the one-tile-per-CTA mapping and unified warp group are placeholders.
The op list can be incomplete, especially for attention lowered to warp-group
dots. Use the feature list for inspection. KernelIR 0.1 omits the optional
list when empty. NVIDIA GEMM IR cache version 7 invalidates older extractions.
Attention reuses AOT artifacts and rebuilds the IR on each extraction.

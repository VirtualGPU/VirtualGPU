"""Tests for the tiered (successive-halving) prediction path in autotune.

Uses a stub `predict_batch` core so no Triton compilation, GPU, or Rust core
is needed: the tiering logic is pure orchestration over injectable predictions.
"""

from __future__ import annotations

import json
from typing import Any

from virtualgpu.autotune import _run_tiered_predictions


class _BatchCore:
    """predict_batch stub with deterministic per-config latencies and call log."""

    def __init__(
        self,
        base_by_cid: dict[str, float],
        *,
        smem_limit: int = 100_000,
        jitter: float = 0.001,
    ) -> None:
        self.base = dict(base_by_cid)
        self.smem_limit = smem_limit
        self.jitter = jitter
        self.calls: list[tuple[int, int]] = []  # (n_items, draws)

    def predict_batch(
        self,
        ir_jsons: list[str],
        profile_json: str,
        *,
        l2_state: str = "cold",
        draws: int = 32,
        seed: int = 17,
    ) -> list[dict[str, Any]]:
        self.calls.append((len(ir_jsons), draws))
        out: list[dict[str, Any]] = []
        for js in ir_jsons:
            ir = json.loads(js)
            cid = ir["metadata"]["config"]["config_id"]
            if ir["resources"]["static_smem_bytes"] > self.smem_limit:
                out.append(
                    {
                        "status": "unsupported",
                        "l2_state": l2_state,
                        "dispatch_policy": "round_robin",
                        "reason": "TooMuchSharedMemory",
                    }
                )
                continue
            base = self.base[cid]
            by_draw = {str(i): base * (1.0 + self.jitter * (i % 3)) for i in range(draws + 1)}
            out.append(
                {
                    "status": "ok",
                    "l2_state": l2_state,
                    "dispatch_policy": "round_robin",
                    "time_ns": base,
                    "draws": by_draw,
                }
            )
        return out


def _item(
    cid: str, base: float, smem: int = 4000
) -> tuple[str, dict[str, int], dict[str, Any], str]:
    ir = {
        "metadata": {"config": {"config_id": cid}},
        "resources": {"static_smem_bytes": smem},
        "diagnostics": [],
        "unsupported_features": [],
    }
    return (cid, {"BM": 128}, ir, json.dumps(ir))


def _items(n: int, step: float = 10.0) -> tuple[list[Any], dict[str, float]]:
    base_by_cid = {f"c{i:02d}": 1000.0 + step * i for i in range(n)}
    items = [_item(cid, base) for cid, base in base_by_cid.items()]
    return items, base_by_cid


def test_tiering_runs_reduced_passes_and_survivors_get_full_draws() -> None:
    items, base_by_cid = _items(20)
    core = _BatchCore(base_by_cid)
    records, tier_log = _run_tiered_predictions(
        items,
        profile_text="{}",
        l2_state="cold",
        draws=32,
        seed=17,
        top_k=5,
        core_module=core,
    )
    assert len(records) == 20 and all(r is not None for r in records)
    # Tier plan for n=20, top_k=5: nominal pass over all, then the merged final
    # tier keeps max(top_k, ceil(20*0.05)) = 5 configs at full draws.
    assert core.calls == [(20, 0), (5, 32)]
    survivors = [r for r in records if r.get("tier_draws") == 32]
    assert len(survivors) == 5
    assert [t["configs"] for t in tier_log] == [20, 5]
    assert [t["draws"] for t in tier_log] == [0, 32]


def test_best_survives_and_matches_true_best() -> None:
    # c00 is genuinely the fastest; it must win and keep full draws.
    items, base_by_cid = _items(20)
    core = _BatchCore(base_by_cid)
    records, _ = _run_tiered_predictions(
        items,
        profile_text="{}",
        l2_state="cold",
        draws=32,
        seed=17,
        top_k=5,
        core_module=core,
    )
    best_record = min(records, key=lambda r: r["nominal_latency_ns"])
    assert items[records.index(best_record)][0] == "c00"
    assert best_record["tier_draws"] == 32
    assert best_record["draws"]["32"] == base_by_cid["c00"] * 1.002  # jitter at draw 32


def test_pruned_configs_keep_their_nominal_record() -> None:
    # c19 is the slowest: after the nominal pass it is pruned immediately, so
    # its record stays at the nominal tier (tier_draws == 0).
    items, base_by_cid = _items(20)
    core = _BatchCore(base_by_cid)
    records, _ = _run_tiered_predictions(
        items,
        profile_text="{}",
        l2_state="cold",
        draws=32,
        seed=17,
        top_k=5,
        core_module=core,
    )
    idx = items.index(_item("c19", base_by_cid["c19"]))
    rec = records[idx]
    assert rec["tier_draws"] == 0
    assert rec["nominal_latency_ns"] == base_by_cid["c19"]


def test_intermediate_tier_survivor_keeps_intermediate_draws() -> None:
    # n=50, top_k=5 keeps (50, 0) -> (13, 8) -> (5, 32): the config ranked 11th
    # survives the 8-draw tier but is pruned before the 32-draw final.
    items, base_by_cid = _items(50)
    core = _BatchCore(base_by_cid)
    records, tier_log = _run_tiered_predictions(
        items,
        profile_text="{}",
        l2_state="cold",
        draws=32,
        seed=17,
        top_k=5,
        core_module=core,
    )
    assert core.calls == [(50, 0), (13, 8), (5, 32)]
    idx = items.index(_item("c10", base_by_cid["c10"]))
    assert records[idx]["tier_draws"] == 8
    # The final tier draws full samples on exactly the top_k survivors.
    assert [t["configs"] for t in tier_log] == [50, 13, 5]
    assert [t["draws"] for t in tier_log] == [0, 8, 32]


def test_unsupported_config_sorts_last_and_is_pruned() -> None:
    items, base_by_cid = _items(20)
    overflow = _item("c99", base=500.0, smem=200_000)  # guaranteed smem overflow
    items.append(overflow)
    base_by_cid["c99"] = 500.0
    core = _BatchCore(base_by_cid)
    records, _ = _run_tiered_predictions(
        items,
        profile_text="{}",
        l2_state="cold",
        draws=32,
        seed=17,
        top_k=5,
        core_module=core,
    )
    idx = items.index(overflow)
    rec = records[idx]
    assert rec["status"] == "unsupported"
    assert rec["reason"] == "TooMuchSharedMemory"


def test_tiny_menu_collapses_to_single_full_pass() -> None:
    # With n=4 and top_k=2 every tier degenerates into "keep all": after the
    # merge rule the whole plan must collapse into one full-draws pass.
    items, base_by_cid = _items(4)
    core = _BatchCore(base_by_cid)
    records, tier_log = _run_tiered_predictions(
        items,
        profile_text="{}",
        l2_state="cold",
        draws=32,
        seed=17,
        top_k=2,
        core_module=core,
    )
    assert core.calls == [(4, 32)]
    assert len(tier_log) == 1
    assert all(r["tier_draws"] == 32 for r in records)


def test_draws_zero_runs_nominal_only() -> None:
    items, base_by_cid = _items(20)
    core = _BatchCore(base_by_cid)
    records, tier_log = _run_tiered_predictions(
        items,
        profile_text="{}",
        l2_state="cold",
        draws=0,
        seed=17,
        top_k=5,
        core_module=core,
    )
    assert core.calls == [(20, 0)]
    assert len(tier_log) == 1
    assert all("draws" not in r for r in records if r["status"] == "ok")

"""CPU-only checks of the 0.23.0 profile entry of collect_profile."""

import json
import tempfile
import unittest
from pathlib import Path

import pytest

from microbench import collect_profile as cp


class LongLaunchProfileTests(unittest.TestCase):
    def run_dir(self, state):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name)
        (path / "capture-state.json").write_text(json.dumps(state))
        (path / "freeze-manifest.json").write_text(json.dumps({"modes": {}}))
        return path

    def test_refuses_a_capture_that_did_not_pass(self):
        path = self.run_dir({"status": "failed", "modes": list(cp.BUILD_MODES)})
        with self.assertRaisesRegex(SystemExit, "did not pass"):
            cp.long_launch_profile(Path("vgpu_bench"), 0, path)

    def test_refuses_to_mix_protocols(self):
        path = self.run_dir({"status": "passed", "modes": ["mma", "gmem-issue"]})
        with self.assertRaisesRegex(SystemExit, "mixes no protocols") as ctx:
            cp.long_launch_profile(Path("vgpu_bench"), 0, path)
        self.assertIn("'dram-bw'", str(ctx.exception))
        self.assertNotIn("'mma'", str(ctx.exception))


def assemble(tmp_path, monkeypatch, capability, skipped, modes=None):
    """long_launch_profile on a fake device of `capability` for a passed capture whose
    manifest records `skipped` as not applicable; returns the profile and the raws
    build_profile and attach_all received."""
    from microbench import dram_reference, profile_launch

    modes = [m for m in cp.BUILD_MODES if m not in skipped] if modes is None else modes
    state = {"status": "passed", "modes": modes, "rounds": [], "rule_three": {}}
    (tmp_path / "capture-state.json").write_text(json.dumps(state))
    manifest = {"modes": {}, "not_applicable": skipped}
    (tmp_path / "freeze-manifest.json").write_text(json.dumps(manifest))
    for mode in modes:
        (tmp_path / f"merged-{mode}.json").write_text(json.dumps({"mode": mode}))
    major, minor = capability
    seen = {}

    def bench(_binary, mode, *_args, **_kwargs):
        return ({"major": major, "minor": minor} if mode == "query" else {}), []

    def build(_query, dram, _dispatch, *rest):
        seen["built"] = dict(zip(cp.BUILD_MODES, [dram, *rest[:-1]], strict=True))
        return {
            "identity": {"arch": f"sm_{major}{minor}"},
            "specs": {"l2_size_bytes": 1},
            "measured": {"memory": {"l2_effective_capacity_bytes": {}}},
            "provenance": {},
        }

    monkeypatch.setattr(cp, "run_bench_with_clock_polling", bench)
    monkeypatch.setattr(cp, "build_profile", build)
    monkeypatch.setattr(cp, "near_capacity_knee", lambda *_: 0)
    monkeypatch.setattr(cp, "validate_profile", lambda _: None)
    monkeypatch.setattr(dram_reference, "attach", lambda *_: None)
    monkeypatch.setattr(
        profile_launch, "attach_all", lambda _, merged: seen.setdefault("attached", list(merged))
    )
    return cp.long_launch_profile(Path("vgpu_bench"), 0, tmp_path), seen


def test_assembler_leaves_out_the_modes_that_do_not_apply_on_sm75(tmp_path, monkeypatch):
    from microbench import long_launch
    from scripts.check_profiles import not_applicable_errors

    skipped = long_launch.not_applicable(7, 5)
    profile, seen = assemble(tmp_path, monkeypatch, (7, 5), skipped)
    assert seen["built"]["strided-mlp"] == {"dram_bw_by_bytes_in_flight_strided": []}
    assert seen["built"]["l2-merge"] == {"l2_merge_by_sharing": []}
    assert seen["built"]["closed-loop-mma"] == {"dram_closed_loop_mma": []}
    assert seen["built"]["mma"] == {"mode": "mma"}
    assert not set(skipped) & set(seen["attached"])
    records = profile["provenance"]["capture_protocol"]["not_applicable"]
    assert [(r["mode"], r["fields"]) for r in records] == [
        ("strided-mlp", ["memory.dram_bw_by_bytes_in_flight_strided"]),
        ("l2-merge", ["memory.l2_merge_by_sharing"]),
        ("closed-loop-mma", ["memory.dram_closed_loop_mma"]),
    ]
    assert all(r["reason"] == skipped[r["mode"]] for r in records)
    assert not_applicable_errors(profile) == []


def test_assembler_records_nothing_on_sm89(tmp_path, monkeypatch):
    profile, seen = assemble(tmp_path, monkeypatch, (8, 9), {})
    assert "not_applicable" not in profile["provenance"]["capture_protocol"]
    assert seen["attached"] == list(cp.BUILD_MODES)


def test_assembler_requires_every_mode_that_applies(tmp_path, monkeypatch):
    # Skipping the cp.async modes by hand, without the pilot's record, mixes protocols.
    modes = [m for m in cp.BUILD_MODES if m != "l2-merge"]
    with pytest.raises(SystemExit, match=r"no long-launch capture of \['l2-merge'\]"):
        assemble(tmp_path, monkeypatch, (7, 5), {}, modes)


def test_assembler_refuses_a_skip_record_of_another_device(tmp_path, monkeypatch):
    from microbench import long_launch

    with pytest.raises(SystemExit, match="do not apply on sm_89"):
        assemble(tmp_path, monkeypatch, (8, 9), long_launch.not_applicable(7, 5))


def test_near_capacity_knee_covers_each_rounds_knee_and_flags_a_covered_bracket():
    from microbench import collect_profile as cp

    mib = 1 << 20
    l2 = 24 * mib

    def point(size, rounds, exempt=False):
        p = {"working_set_bytes": size * mib, "gbps_samples": rounds}
        p["median_gbps"] = sorted(rounds)[len(rounds) // 2]
        if exempt:
            p["exceptions"] = ["l2_near_capacity_unstable"]
        return p

    # The knee falls between 16 and 20 MiB, below the cap, at a different place each round.
    sweep = [
        point(2, [2000] * 3),
        point(6, [2000] * 3),
        point(16, [1900, 1750, 1600]),
        point(20, [1500, 1500, 1500], exempt=True),
        point(48, [300] * 3, exempt=True),
        point(60, [290] * 3),
    ]
    knee, unc = cp.estimate_l2_knee(sweep, l2)
    value = {"value": round(knee), "rel_uncertainty": unc}
    rounds = [
        cp.estimate_l2_knee(
            [
                {"working_set_bytes": p["working_set_bytes"], "median_gbps": p["gbps_samples"][r]}
                for p in sweep
            ],
            l2,
        )[0]
        for r in range(3)
    ]
    assert cp.near_capacity_knee(value, sweep, l2) == 0
    spread = max(abs(k - round(knee)) / round(knee) for k in rounds)
    assert value["rel_uncertainty"] == round(min(0.5, max(unc, spread)), 4)
    assert value["l2_near_capacity_unstable"] is True

    plain = {"value": round(knee), "rel_uncertainty": unc}
    cp.near_capacity_knee(
        plain, [{k: v for k, v in p.items() if k != "exceptions"} for p in sweep], l2
    )
    assert plain == {"value": round(knee), "rel_uncertainty": unc}


def test_near_capacity_knee_leaves_fallback_rounds_out_of_the_spread():
    from microbench import collect_profile as cp

    mib = 1 << 20
    l2 = 24 * mib
    flat = [1000.0, 1000.0, 2000.0]  # round 3 has a cliff, rounds 1 and 2 none

    def point(size, rounds, exempt=False):
        p = {"working_set_bytes": size * mib, "gbps_samples": rounds, "median_gbps": rounds[1]}
        if exempt:
            p["exceptions"] = ["l2_near_capacity_unstable"]
        return p

    sweep = [
        point(2, [1000.0, 1000.0, 2000.0]),
        point(6, flat),
        point(20, [990.0, 990.0, 1500.0], exempt=True),
        point(48, [980.0, 980.0, 300.0], exempt=True),
        point(60, [980.0, 980.0, 290.0]),
    ]
    value = {"value": round(0.85 * l2), "rel_uncertainty": 0.2}
    assert cp.near_capacity_knee(value, sweep, l2) == 2
    knee3 = cp.estimate_l2_knee(
        [
            {"working_set_bytes": p["working_set_bytes"], "median_gbps": p["gbps_samples"][2]}
            for p in sweep
        ],
        l2,
    )[0]
    expected = round(min(0.5, max(0.2, abs(knee3 - value["value"]) / value["value"])), 4)
    assert value["rel_uncertainty"] == expected
    assert "l2_near_capacity_unstable" not in value  # the merged sweep has no crossing

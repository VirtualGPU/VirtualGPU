"""Synthetic checks for the offline GB10 R1 preparation."""

import json
import math
from hashlib import sha256

import pytest

from microbench import long_launch, sync_load_share
from validation import r1_gb10 as r1


def test_prediction_uses_the_same_ir_and_profile_for_both_forms(monkeypatch):
    profile = b"{}"
    monkeypatch.setattr(r1, "PROFILE_SHA256", sha256(profile).hexdigest())

    def ir(steps):
        return json.dumps({"body": {"pipeline_loop": {"trip_counts": steps}}}).encode()

    pairs = {key: (ir(5), ir(11)) for key in r1.POINTS}
    settings = []

    def predict(irs, profile_text, **kwargs):
        assert profile_text == "{}"
        assert irs == [raw.decode() for pair in pairs.values() for raw in pair]
        settings.append(kwargs)
        return [{"status": "ok", "makespan_ns": ns} for ns in [11, 23] * len(pairs)]

    assert len(pairs) == 24
    assert len(r1.JUDGED_DEFAULT) == 9
    result = r1.prediction_slopes(profile, pairs, predict)
    assert all(
        row["base"]["ns_per_step"] == row["r1"]["ns_per_step"] == 2 for row in result.values()
    )
    assert settings == [
        {"l2_state": "warm", "draws": 0, "seed": 17, "sync_l1_reuse": enabled}
        for enabled in (False, True)
    ]
    with pytest.raises(ValueError, match="profile or prediction inventory"):
        r1.prediction_slopes(b"[]", pairs, predict)
    with pytest.raises(ValueError, match="output"):
        r1.prediction_slopes(profile, pairs, lambda *_args, **_kwargs: [])


@pytest.fixture
def captures():
    points = []
    for level, ctas, sharing, load in r1.POINTS.values():
        points.append(
            {
                "level": level,
                "ctas_per_sm": ctas,
                "sharing": sharing,
                "load": load,
                "region_bytes": (64 << 10) if level == "l2" else (4 << 20),
                "dynamic_smem_bytes": {1: 101376, 2: 50176, 3: 33024, 4: 24576}[ctas],
                "ctas_per_sm_fit": ctas,
                "steps": 1500,
                "launch_ns_samples": [1_500_000] * 15,
                "smids_by_launch": [list(range(48)) * ctas for _ in range(18)],
                "sm_mhz_before": 1000,
                "sm_mhz_after": 1000,
            }
        )
    raw = {
        "compute_capability": 121,
        "sm_count": 48,
        "smid_slots": 48,
        "samples": 15,
        "warmup": 3,
        "shared_mem_per_sm_bytes": 102400,
        "reserved_shared_mem_per_cta_bytes": 1024,
        "points": points,
    }
    _, schedule = long_launch.freeze(sync_load_share.MODE, raw)
    return schedule, [
        {"host_check": {"status": "passed"}, "raw": json.loads(json.dumps(raw))} for _ in range(3)
    ]


def test_one_host_void_is_replaced_but_two_are_not(captures):
    schedule, runs = captures
    void = {"host_check": {"status": "failed"}, "raw": {}}
    report = r1.reduce_processes(schedule, [void, *runs], quartile_method="inclusive")
    assert report["status"] == "qualified"
    assert report["host_voids"] == [0]
    assert set(report["measured"].values()) == {1000}
    assert (
        r1.reduce_processes(schedule, [void, void, *runs], quartile_method="inclusive")["status"]
        == "not decided"
    )
    assert (
        r1.reduce_processes(schedule, [*runs, void], quartile_method="inclusive")["status"]
        == "not decided"
    )


@pytest.mark.parametrize("level, status", [("dram", "qualified"), ("l2", "not decided")])
def test_any_launch_placement_violation_is_retained(captures, level, status):
    schedule, runs = captures
    row = next(p for p in runs[1]["raw"]["points"] if p["level"] == level)
    row["smids_by_launch"][0][0] = 1
    report = r1.reduce_processes(schedule, runs, quartile_method="inclusive")
    assert report["status"] == status
    key = "/".join(str(row[field]) for field in sync_load_share.KEY_FIELDS)
    assert report["flags"][key] == [
        {"process": 1, "reason": "observed placement does not match the requested CTA count"}
    ]


def test_strict_capture_thresholds(captures):
    schedule, runs = captures
    row = next(p for p in runs[2]["raw"]["points"] if p["level"] == "l2")
    row["launch_ns_samples"] = [1_500_000] * 7 + [1_650_000] * 7 + [2_250_000]
    assert r1.reduce_processes(schedule, runs, quartile_method="inclusive")["status"] == "qualified"
    row["launch_ns_samples"][-1] += 1
    report = r1.reduce_processes(schedule, runs, quartile_method="inclusive")
    assert report["status"] == "not decided"
    key = "/".join(str(row[field]) for field in sync_load_share.KEY_FIELDS)
    assert {"process": 2, "reason": "rule 2"} in report["flags"][key]
    row["launch_ns_samples"] = [1_650_000] * 15
    assert r1.reduce_processes(schedule, runs, quartile_method="inclusive")["status"] == "qualified"
    row["launch_ns_samples"] = [1_650_001] * 15
    report = r1.reduce_processes(schedule, runs, quartile_method="inclusive")
    assert {"process": None, "reason": "rule 3"} in report["flags"][key]


def test_decision_order_and_all_cg_controls():
    def pred(base, fitted):
        return {"base": {"ns_per_step": base}, "r1": {"ns_per_step": fitted}}

    predictions = {key: pred(100, 100) for key in r1.POINTS}
    measured = {key: 100 for key, point in r1.POINTS.items() if point[0] == "l2"}
    judged = sorted(r1.JUDGED_DEFAULT)
    for key in judged[:3]:
        predictions[key] = pred(120, 102)
    predictions[judged[3]] = pred(100, 102)
    cg = next(key for key in r1.POINTS if key.startswith("dram/") and key.endswith("/cg"))
    predictions[cg] = pred(100, math.nextafter(100, math.inf))
    assert r1.score_predictions(predictions, measured, "qualified")["verdict"] == "not decided"

    predictions[judged[3]] = pred(120, 102)
    assert r1.score_predictions(predictions, measured, "qualified")["verdict"] == "reject on GB10"
    predictions[cg] = pred(100, 100)
    assert r1.score_predictions(predictions, measured, "not decided")["verdict"] == "not decided"
    assert r1.score_predictions(predictions, measured, "qualified")["verdict"] == "adopt on GB10"

    for key in judged[:4]:
        predictions[key] = pred(120, 110)
    assert r1.score_predictions(predictions, measured, "qualified")["verdict"] == "reject on GB10"
    for key in judged[:4]:
        predictions[key] = pred(160, 125)
    assert not r1.score_predictions(predictions, measured, "qualified")["both_wrong"]
    for key in judged[:4]:
        predictions[key] = pred(160, 126)
    assert r1.score_predictions(predictions, measured, "qualified")["both_wrong"]


def test_approval_checks_published_sha_and_actual_input_bytes(tmp_path, monkeypatch):
    bindings = {
        "binary": b"synthetic binary",
        "schedule": b"synthetic schedule",
        "sass": b"synthetic sass",
        "resources": b"synthetic resources",
    }
    bindings["schedule_record"] = json.dumps(
        {
            "mode": sync_load_share.MODE,
            "schedule_sha256": sha256(bindings["schedule"]).hexdigest(),
        }
    ).encode()
    bindings["sass_receipt"] = json.dumps(
        {
            "status": "passed",
            "mode": sync_load_share.MODE,
            "architecture": "sm_121",
            **{
                f"{name}_sha256": sha256(bindings[name]).hexdigest()
                for name in ("binary", "sass", "resources")
            },
        }
    ).encode()
    raw = json.dumps(
        {
            "device": "gb10",
            "profile_sha256": r1.PROFILE_SHA256,
            "capture_inputs": {name: sha256(value).hexdigest() for name, value in bindings.items()},
        }
    ).encode()
    digest = sha256(raw).hexdigest()
    bundle = tmp_path / "freeze.json"
    bundle.write_bytes(raw)

    def published(command, **_kwargs):
        assert command[-1] == f"refs/remotes/origin/main:{r1.APPROVAL_PATH}"
        return json.dumps({"status": "approved", "freeze_sha256": digest}).encode()

    monkeypatch.setattr(r1.subprocess, "check_output", published)
    assert r1.approved_freeze(bundle, digest, bindings) == json.loads(raw)
    with pytest.raises(ValueError, match="not approved"):
        r1.approved_freeze(bundle, "0" * 64, bindings)
    with pytest.raises(ValueError, match="capture inputs"):
        r1.approved_freeze(bundle, digest, {**bindings, "binary": b"changed"})
    bundle.write_bytes(raw + b"\n")
    with pytest.raises(ValueError, match="freeze SHA"):
        r1.approved_freeze(bundle, digest, bindings)

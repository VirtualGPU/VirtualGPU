"""Offline inputs and decision helpers for the GB10 R1 comparison."""

from __future__ import annotations

import argparse
import json
import math
import re
import struct
import subprocess
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from statistics import median, quantiles

from microbench import long_capture, long_launch, sync_load_share

ROOT = Path(__file__).resolve().parent.parent
PROFILE_SHA256 = "f5fa8ecccc7900bf409a2c06f6119fd57c1c915c5d97d537d152335612ab0006"
APPROVAL_PATH = "validation/r1-gb10-approval.json"
MANIFEST_PATH = "docs/results/analysis/v0.3-r1-gb10-freeze/manifest.json"
CAPTURE_INPUTS = {"binary", "schedule", "schedule_record", "sass_receipt", "sass", "resources"}
POINTS = {"/".join(map(str, key)): key for key in sorted(sync_load_share.POINTS_BY_TARGET[121])}
JUDGED_DEFAULT = {
    key
    for key, (tier, ctas, sharing, load) in POINTS.items()
    if tier == "l2" and load == "default" and (ctas, sharing) != (2, "full")
}


def _positive_number(value):
    if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
        raise ValueError("Expected finite positive nanoseconds")
    return Fraction(str(value))


def validate_pilot_design(design):
    """Accept only the registered geometry and step counts, with no timings."""
    fields = set(long_launch.DESIGN_FIELDS[sync_load_share.MODE]["points"])
    if not isinstance(design, list) or len(design) != len(POINTS):
        raise ValueError("Expected the full pilot design inventory")
    actual = []
    for row in design:
        if not isinstance(row, dict) or row.keys() != fields | {"steps"}:
            raise ValueError("Pilot design contains fields outside the timing-free allowlist")
        if type(row["steps"]) is not int or row["steps"] < 2:
            raise ValueError("Expected an integer length for each pilot point")
        for field in ("ctas_per_sm", "dynamic_smem_bytes", "region_bytes"):
            if type(row[field]) is not int or row[field] <= 0:
                raise ValueError(f"Invalid pilot design field: {field}")
        key = _point_key(row)
        if key not in POINTS or any(
            row[field] != value
            for field, value in zip(sync_load_share.KEY_FIELDS, POINTS[key], strict=True)
        ):
            raise ValueError("Unexpected pilot design geometry")
        actual.append(key)
    if set(actual) != POINTS.keys():
        raise ValueError("Duplicate pilot design point")


def export_pilot(pilot_bytes):
    """Export design separately from the pilot original and its private checks."""
    pilot = json.loads(pilot_bytes)
    if (pilot["compute_capability"], pilot["sm_count"], pilot["samples"], pilot["warmup"]) != (
        121,
        48,
        3,
        1,
    ):
        raise ValueError("Unexpected pilot device or sample geometry")
    if any("sizing_trials" not in point for point in pilot["points"]):
        raise ValueError("The pilot is missing its sizing trials")
    placement = sync_load_share.point_checks(pilot)["points"]
    schedule, frozen = long_launch.freeze(sync_load_share.MODE, pilot)
    design = [
        {name: value for name, value in entry["point"].items() if name != "field"}
        | {"steps": entry["steps"]}
        for entry in frozen["points"]
    ]
    validate_pilot_design(design)
    exported = (json.dumps(design, sort_keys=True, indent=2) + "\n").encode()
    return exported, {
        "pilot_sha256": sha256(pilot_bytes).hexdigest(),
        "design_sha256": sha256(exported).hexdigest(),
        "schedule_sha256": sha256(schedule.encode()).hexdigest(),
        "placement": placement,
    }


def startup_gates(binary, run_dir, device):
    """Use the long-launch thermal and host gates before each GB10 process."""
    if device.get("integrated") is not True or device.get("sm_count") != 48:
        raise ValueError("Expected the integrated GB10 device before startup gates")
    return long_capture.round_gates(
        binary, run_dir, {"device": device}, long_capture.WARMUP_SECONDS
    )()


def prediction_slopes(profile_bytes, point_irs, predict_batch):
    """Predict from caller-provided IR and profile bytes with no capture input."""
    if sha256(profile_bytes).hexdigest() != PROFILE_SHA256 or point_irs.keys() != POINTS.keys():
        raise ValueError("The profile or prediction inventory differs from the registration")
    pairs = []
    for key in POINTS:
        short, long = map(json.loads, point_irs[key])
        short_len, long_len = (
            ir["body"]["pipeline_loop"].pop("trip_counts") for ir in (short, long)
        )
        if (
            type(long_len) is not int
            or type(short_len) is not int
            or not (0 < short_len == long_len // 2 and short == long)
        ):
            raise ValueError(f"{key}: invalid frozen length pair")
        pairs.append((key, short_len, long_len))

    irs = [raw.decode() for key in POINTS for raw in point_irs[key]]
    predictions = {key: {} for key in POINTS}
    for name, enabled in (("base", False), ("r1", True)):
        batch = predict_batch(
            irs,
            profile_bytes.decode(),
            l2_state="warm",
            draws=0,
            seed=17,
            sync_l1_reuse=enabled,
        )
        if len(batch) != len(irs):
            raise ValueError("Prediction output differs from the frozen inventory")
        run = iter(batch)
        for key, short_len, long_len in pairs:
            short, long = next(run), next(run)
            if short["status"] != "ok" or long["status"] != "ok":
                raise ValueError(f"{key}: unsupported prediction")
            short_ns, long_ns = short["makespan_ns"], long["makespan_ns"]
            _positive_number(short_ns)
            _positive_number(long_ns)
            slope = (long_ns - short_ns) / (long_len - short_len)
            _positive_number(slope)
            predictions[key][name] = {
                "short_makespan_ns": short_ns,
                "long_makespan_ns": long_ns,
                "ns_per_step": slope,
            }
    return predictions


def reduce_processes(schedule_record, runs):
    """Use inclusive rule 1 for qualification and report both algorithms."""
    flags = {key: [] for key in POINTS}
    medians = {key: [] for key in POINTS}
    host_voids = []
    rule1_counts = {}
    try:
        if schedule_record["mode"] != sync_load_share.MODE:
            raise ValueError("Expected a sync-load-share schedule")
        frozen = schedule_record["points"]
        frozen_keys = [_point_key(entry["point"]) for entry in frozen]
        if len(frozen_keys) != len(POINTS) or set(frozen_keys) != POINTS.keys():
            raise ValueError("The schedule does not cover the full point inventory")
        accepted = 0
        for index, run in enumerate(runs):
            if accepted == 3:
                raise ValueError("Unexpected process after the third accepted process")
            host = run["host_check"]["status"]
            if host == "failed":
                host_voids.append(index)
                if len(host_voids) > 1:
                    raise ValueError("More than one host-void process")
                continue
            if host != "passed":
                raise ValueError("Missing required host check")
            accepted += 1
            raw = run["raw"]
            if (raw["compute_capability"], raw["sm_count"], raw["samples"], raw["warmup"]) != (
                121,
                48,
                15,
                3,
            ):
                raise ValueError("Unexpected device, sample count or warmup count")
            placement = sync_load_share.point_checks(raw)["points"]
            counts = {
                tier: {"evaluated": 0, "inclusive": 0, "exclusive": 0} for tier in ("l2", "dram")
            }
            rule1_counts[index] = counts
            for key, expected, point, check in zip(
                frozen_keys, frozen, raw["points"], placement, strict=True
            ):
                point_flags, value = _process_point(expected, point, check, counts[POINTS[key][0]])
                flags[key].extend({"process": index, "reason": reason} for reason in point_flags)
                if value is not None:
                    medians[key].append(value)
        if accepted != 3:
            raise ValueError("Expected three accepted processes")
    except (ArithmeticError, KeyError, TypeError, ValueError) as exc:
        return {
            "status": "not decided",
            "reason": str(exc),
            "flags": flags,
            "host_voids": host_voids,
            "rule1_counts": rule1_counts,
            "process_medians": {key: list(map(float, values)) for key, values in medians.items()},
        }
    measured = {}
    for key, values in medians.items():
        if len(values) == 3:
            center = median(values)
            if (max(values) - min(values)) / center > Fraction(1, 10):
                flags[key].append({"process": None, "reason": "rule 3"})
            measured[key] = float(center)
    return {
        "status": "not decided"
        if any(flags[k] for k in POINTS if POINTS[k][0] == "l2")
        else "qualified",
        "flags": flags,
        "host_voids": host_voids,
        "rule1_counts": rule1_counts,
        "process_medians": {key: list(map(float, values)) for key, values in medians.items()},
        "measured": measured,
    }


def _point_key(point):
    return "/".join(str(point[name]) for name in sync_load_share.KEY_FIELDS)


def _process_point(expected, point, placement, counts):
    flags = list(placement["errors"])
    mode = sync_load_share.MODE
    if long_launch.identity(mode, ("points",), point) != expected["point"]:
        raise ValueError("Formal point order or geometry differs from the frozen schedule")
    if (
        type(point["steps"]) is not int
        or point["steps"] != expected["steps"]
        or point["steps"] <= 0
    ):
        raise ValueError("Formal step count differs from the frozen schedule")
    try:
        long_launch.check_samples(mode, point, 15)
        samples = list(map(_positive_number, point["launch_ns_samples"]))
    except (ArithmeticError, KeyError, TypeError, ValueError) as exc:
        return [*flags, str(exc)], None
    for name in ("sm_mhz_before", "sm_mhz_after"):
        try:
            _positive_number(point.get(name))
        except ValueError:
            flags.append(f"invalid {name}")
    center = median(samples)
    counts["evaluated"] += 1
    for method in ("inclusive", "exclusive"):
        q1, _, q3 = quantiles(samples, n=4, method=method)
        if (q3 - q1) / center > Fraction(1, 10):
            counts[method] += 1
            if method == "inclusive":
                flags.append("rule 1")
    if min(samples) < long_launch.CAPTURE_MIN_NS:
        flags.append("below launch floor")
    if max(samples) / min(samples) > Fraction(3, 2):
        flags.append("rule 2")
    return flags, center / point["steps"]


def score_predictions(predictions, measured, capture_status):
    """Apply the GB10 decision to already verified and qualified inputs."""
    if capture_status != "qualified":
        return {"verdict": "not decided", "reason": "capture not qualified"}
    if predictions.keys() != POINTS.keys() or any(
        key not in measured for key, point in POINTS.items() if point[0] == "l2"
    ):
        return {"verdict": "not decided", "reason": "missing required points"}

    errors = {}
    changed_cg = []
    try:
        for key in POINTS:
            if POINTS[key][0] == "l2":
                _positive_number(measured[key])
        for key, point in POINTS.items():
            row = predictions[key]
            base, r1 = (row[name]["ns_per_step"] for name in ("base", "r1"))
            base_exact, r1_exact = map(_positive_number, (base, r1))
            if point[-1] == "cg" and struct.pack("!d", base) != struct.pack("!d", r1):
                changed_cg.append(key)
            if key in JUDGED_DEFAULT and abs(r1_exact - base_exact) / base_exact > Fraction(2, 100):
                truth = _positive_number(measured[key])
                errors[key] = abs(base_exact - truth) / truth, abs(r1_exact - truth) / truth
    except (ArithmeticError, KeyError, TypeError, ValueError) as exc:
        return {"verdict": "not decided", "reason": f"invalid prediction or measurement: {exc}"}

    if len(errors) < 4:
        return {"verdict": "not decided", "reason": "fewer than four differing default points"}
    base_median = median([base for base, _ in errors.values()])
    r1_median = median([r1 for _, r1 in errors.values()])
    closer = sum(r1 < base for base, r1 in errors.values())
    adopt = 2 * r1_median < base_median and 3 * closer >= 2 * len(errors) and not changed_cg
    return {
        "verdict": "adopt on GB10" if adopt else "reject on GB10",
        "joint_verdict": "incomplete",
        "compared": sorted(errors),
        "base_median_absolute_relative_error": float(base_median),
        "r1_median_absolute_relative_error": float(r1_median),
        "closer": closer,
        "changed_cg": changed_cg,
        "both_wrong": min(base_median, r1_median) > Fraction(1, 4),
    }


def approved_freeze(frozen_path, expected_sha256, capture_inputs):
    """Read the exact approved bytes before any formal device operation."""
    if re.fullmatch(r"[0-9a-f]{64}", expected_sha256) is None:
        raise ValueError("Expected an independently supplied freeze SHA-256")
    published = subprocess.check_output(
        ["git", "show", f"refs/remotes/origin/main:{APPROVAL_PATH}"], cwd=ROOT
    )
    approval = json.loads(published)
    if (
        approval.get("status") != "approved"
        or approval.get("manifest") != MANIFEST_PATH
        or approval.get("freeze_sha256") != expected_sha256
    ):
        raise ValueError("The prediction freeze is not approved on main")
    path = Path(frozen_path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular frozen prediction file")
    frozen = path.read_bytes()
    if sha256(frozen).hexdigest() != expected_sha256:
        raise ValueError("Published prediction freeze SHA-256 differs")
    bundle = json.loads(frozen)
    if bundle.get("device") != "gb10" or bundle.get("profile_sha256") != PROFILE_SHA256:
        raise ValueError("The frozen device or profile differs from the registration")
    if capture_inputs.keys() != CAPTURE_INPUTS:
        raise ValueError("Expected all frozen capture inputs")
    local_bindings = {name: sha256(raw).hexdigest() for name, raw in capture_inputs.items()}
    if local_bindings != bundle.get("capture_inputs"):
        raise ValueError("The capture inputs differ from the approved freeze")
    record = json.loads(capture_inputs["schedule_record"])
    if record.get("mode") != sync_load_share.MODE:
        raise ValueError("The schedule is not for sync-load-share")
    long_launch.check_schedule(record, capture_inputs["schedule"])
    receipt = json.loads(capture_inputs["sass_receipt"])
    if (
        receipt.get("status") != "passed"
        or receipt.get("mode") != sync_load_share.MODE
        or receipt.get("architecture") not in {"sm_121", "sm_121a"}
        or any(
            receipt.get(f"{name}_sha256") != local_bindings[name]
            for name in ("binary", "sass", "resources")
        )
    ):
        raise ValueError("The SASS receipt does not qualify the bound GB10 binary")
    return bundle


def main():
    parser = argparse.ArgumentParser(description="Export a timing-free GB10 R1 pilot design.")
    parser.add_argument("pilot", type=Path)
    parser.add_argument("design", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    if args.design == args.receipt or args.design.exists() or args.receipt.exists():
        parser.error("Use two different new output paths")
    design, receipt = export_pilot(args.pilot.read_bytes())
    with args.design.open("xb") as stream:
        stream.write(design)
    with args.receipt.open("x") as stream:
        json.dump(receipt, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()

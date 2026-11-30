"""Acquire the registered GB10 R1 pilot or formal processes under the GPU lock."""

from __future__ import annotations

import argparse
import json
import subprocess
from hashlib import sha256
from pathlib import Path

from microbench import long_capture
from microbench import sync_load_share as share
from microbench.diagnostic_capture import bench
from validation import r1_gb10 as r1


def startup_gates(binary, run_dir, device):
    """Require thermal stability followed by the integrated host-quiet gate."""
    if device.get("integrated") is not True or device.get("sm_count") != 48:
        raise ValueError("Expected the integrated GB10 device before startup gates")
    return long_capture.round_gates(
        binary, run_dir, {"device": device}, long_capture.WARMUP_SECONDS
    )()


def _query(binary):
    device = long_capture.query(binary)
    if (
        device.get("integrated") is not True
        or (device.get("major"), device.get("minor")) != (12, 1)
        or device.get("sm_count") != 48
        or device.get("l2_size_bytes") != 24 << 20
    ):
        raise ValueError("Device query does not match the registered GB10 geometry")
    return device


def _checked_paths(args, bindings):
    for name in ("binary", "schedule") if "schedule" in bindings else ("binary",):
        if sha256(getattr(args, name).read_bytes()).hexdigest() != bindings[name]:
            raise ValueError(f"The local {name} changed after preflight")


def _launch(args, gate_dir, device, schedule, samples, warmup, probe, bindings):
    gate_dir.mkdir(exist_ok=False)
    try:
        _checked_paths(args, bindings)
        gates = startup_gates(args.binary, gate_dir, device)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        r1.write_new(
            gate_dir / "startup.json", r1.json_bytes({"status": "failed", "reason": str(exc)})
        )
        raise
    r1.write_new(gate_dir / "startup.json", r1.json_bytes({"status": "passed", "gates": gates}))
    # A marker separates a restartable startup failure from a possibly timed process.
    r1.write_new(gate_dir / "started", b"")
    try:
        result = long_capture.host_quiet.run_traced(
            bench(args.binary, share.MODE, schedule, samples, warmup, probe)
        )
    except subprocess.CalledProcessError as exc:
        r1.write_new(gate_dir / "stdout.txt", (exc.stdout or "").encode())
        r1.write_new(gate_dir / "stderr.txt", (exc.stderr or "").encode())
        r1.write_new(gate_dir / "returncode.json", r1.json_bytes(exc.returncode))
        raise
    raw = result.pop("stdout").encode()
    r1.write_new(gate_dir / "raw.json", raw)
    trace = r1.json_bytes(result)
    r1.write_new(gate_dir / "trace.json", trace)
    return {
        "raw": json.loads(raw),
        "host_check": result["host_check"],
        "attempt": gate_dir.name,
        "raw_sha256": sha256(raw).hexdigest(),
        "trace_sha256": sha256(trace).hexdigest(),
    }


def pilot(args):
    r1.registration_bindings()
    inputs = r1.capture_files(args, scheduled=False)
    bindings = {name: sha256(raw).hexdigest() for name, raw in inputs.items()}
    r1.check_binary_receipt(inputs, bindings)
    long_capture.dram_reference.require_lock()
    args.run_dir.mkdir(exist_ok=False)
    _checked_paths(args, bindings)
    device = _query(args.binary)
    r1.write_new(args.run_dir / "device.json", r1.json_bytes(device))
    launch_dir = args.run_dir / "pilot"
    result = _launch(args, launch_dir, device, "pilot", 3, 1, False, bindings)
    raw = (launch_dir / "raw.json").read_bytes()
    design, receipt = r1.export_pilot(raw)
    schedule, record = r1.frozen_schedule(result["raw"])
    receipt["binary_sha256"] = bindings["binary"]
    r1.write_new(args.run_dir / "design.json", design)
    r1.write_new(args.run_dir / "export-receipt.json", r1.json_bytes(receipt))
    r1.write_new(args.run_dir / "schedule", schedule)
    r1.write_new(args.run_dir / "schedule-record.json", r1.json_bytes(record))


def formal(args):
    inputs = r1.capture_files(args)
    bundle = r1.approved_freeze(args.manifest, args.freeze_sha256, inputs)
    long_capture.dram_reference.require_lock()
    header = {"freeze_sha256": args.freeze_sha256, "capture_inputs": bundle["capture_inputs"]}
    header_path = args.run_dir / "capture.json"
    if args.resume:
        if json.loads(header_path.read_bytes()) != header:
            raise ValueError("Existing capture is bound to a different freeze")
    else:
        args.run_dir.mkdir(exist_ok=False)
        r1.write_new(header_path, r1.json_bytes(header))
    prior, _ = r1.archive_runs(args.run_dir)
    statuses = [row["host_check"]["status"] for row in prior]
    if set(statuses) - {"passed", "failed"} or len(statuses) > 4:
        raise ValueError("Invalid archived capture status")
    if statuses.count("passed") >= 3 or statuses.count("failed") >= 2:
        return
    index = len(statuses)
    if any(args.run_dir.glob(f"attempt-{index:02d}-*/started")):
        raise ValueError("Cannot replace a process after timing may have begun")
    _checked_paths(args, bundle["capture_inputs"])
    device = _query(args.binary)
    device_path = args.run_dir / "device.json"
    if device_path.exists():
        prior_device = json.loads(device_path.read_bytes())
        fields = ("name", "major", "minor", "integrated", "sm_count", "l2_size_bytes", "device")
        if any(prior_device.get(key) != device.get(key) for key in fields):
            raise ValueError("The device identity changed on resume")
    else:
        r1.write_new(device_path, r1.json_bytes(device))
    while statuses.count("passed") < 3 and statuses.count("failed") < 2:
        index = len(statuses)
        attempts = len(list(args.run_dir.glob(f"attempt-{index:02d}-*")))
        gate_dir = args.run_dir / f"attempt-{index:02d}-{attempts:02d}"
        result = _launch(
            args, gate_dir, device, args.schedule, 15, 3, True, bundle["capture_inputs"]
        )
        r1.write_new(args.run_dir / f"process-{index:02d}.json", r1.json_bytes(result))
        status = result["host_check"]["status"]
        if status not in {"passed", "failed"}:
            raise ValueError("Missing required host check")
        statuses.append(status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pilot_parser = commands.add_parser("pilot")
    r1.capture_arguments(pilot_parser, scheduled=False)
    pilot_parser.add_argument("run_dir", type=Path)
    capture_parser = commands.add_parser("formal")
    r1.capture_arguments(capture_parser)
    capture_parser.add_argument("--manifest", type=Path, required=True)
    capture_parser.add_argument("--freeze-sha256", required=True)
    capture_parser.add_argument("--resume", action="store_true")
    capture_parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    if args.command == "pilot":
        pilot(args)
    else:
        formal(args)


if __name__ == "__main__":
    main()

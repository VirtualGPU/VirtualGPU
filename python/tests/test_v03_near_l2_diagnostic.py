"""Test the G4 near-L2 geometry reader and artifact generator with synthetic inputs."""

import json
import os
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from validation import v03_near_l2_diagnostic as diag
from validation import v03_plan, v03_predict, v03_score
from validation.holdout import sha256
from validation.v03_dependencies import APPROVED_SITES, import_closure
from validation.v03_geometry import (
    DIAGNOSTIC_SOURCES,
    HIGH_BYTES,
    LOW_BYTES,
    NEAR_L2_29,
    RESIDENT_WAVE,
    verify_geometry,
    verify_geometry_before_release,
)
from validation.v03_ldmatrix import canonical_ir

REVISION = "b" * 40
TAG_OBJECT = "c" * 40
SCORE_COMMIT = "d" * 40
RELEASE_SHA = "e" * 40
APPROVAL_SHA = "f" * 40
PROFILE_TEXT = canonical_ir({"identity": {"name": "gb10-fixture"}}).decode("utf-8")
PROFILE_SHA = sha256(PROFILE_TEXT.encode("utf-8"))
RTX_PROFILE_SHA = "2" * 64


def _write_ir(root: Path, payload: dict) -> tuple[str, Path]:
    raw = canonical_ir(payload)
    digest = sha256(raw)
    ir_dir = root / "ir"
    ir_dir.mkdir(exist_ok=True)
    path = ir_dir / f"{digest}.json"
    path.write_bytes(raw)
    return digest, path


def _build_fixture(tmp_path: Path):
    """Build a synthetic multi-case GB10 + RTX 4070 archive layout."""
    root = tmp_path / "run"
    root.mkdir()

    # Synthetic IR files: distinct configs plus two configs intentionally sharing duplicate IR.
    ir_digests = {}
    for name in ("low_m1", "low_exact", "low_p1", "high_m1", "high_exact", "high_p1"):
        ir_digests[name], _ = _write_ir(root, {"kind": "gemm", "tag": name})
    ir_digests["shared_dup"], _ = _write_ir(root, {"kind": "attention", "tag": "shared"})
    ir_digests["uncomputable"], _ = _write_ir(root, {"kind": "attention", "tag": "explicit"})
    ir_digests["core_unsupported"], _ = _write_ir(root, {"kind": "attention", "tag": "smem"})

    gemm_configs = ["low_m1", "low_exact", "low_p1", "high_m1", "high_exact", "high_p1"]
    attn_configs = [
        "dup_a",
        "dup_b",
        "uncomputable",
        "core_unsupported",
        "aot_unsupported",
        "aot_failed",
    ]
    rtx_gemm_ir, _ = _write_ir(root, {"kind": "gemm", "tag": "rtx"})
    rtx_attn_ir, _ = _write_ir(root, {"kind": "attention", "tag": "rtx"})

    wave = {key: {"ctas": count, "full_wave_capacity": 96} for key, count in RESIDENT_WAVE.items()}
    inputs = {
        "gemm": {
            "devices": {
                "gb10": {"cases": [{"case_id": "gemm-case-1", "config_ids": list(gemm_configs)}]},
                "rtx4070": {"cases": [{"case_id": "rtx-gemm-1", "config_ids": ["rtx_g0"]}]},
            }
        },
        "attention": {
            "devices": {
                "gb10": {"cases": [{"case_id": "attn-case-1", "config_ids": list(attn_configs)}]},
                "rtx4070": {"cases": [{"case_id": "rtx-attn-1", "config_ids": ["rtx_a0"]}]},
            }
        },
        "aot": {
            "cohorts": {
                "gb10-gemm": {
                    "cases": {key: {"wave_reference": row} for key, row in wave.items()},
                }
            }
        },
    }
    release_inputs = {
        "history": "1" * 64,
        "aot": "3" * 64,
        "gemm": "4" * 64,
        "attention": "5" * 64,
    }
    build = {"commit": REVISION, "dirty": False, "result_class": "formal"}
    profiles = {
        "gb10": {"path": "profiles/gb10-0.23.0.json", "sha256": PROFILE_SHA},
        "rtx4070": {
            "path": "validation/v03-prediction-profiles/rtx4070-carry-over.json",
            "sha256": RTX_PROFILE_SHA,
        },
    }
    sources = {path: sha256(path.encode("utf-8")) for path in DIAGNOSTIC_SOURCES}
    checkout = {
        "revision": REVISION,
        "tag_object": TAG_OBJECT,
        "build": build,
        "score_approval_sha256": APPROVAL_SHA,
        "score_code_commit": SCORE_COMMIT,
        "profiles": profiles,
        "gb10_profile_text": PROFILE_TEXT,
        "gb10_profile_sha256": PROFILE_SHA,
        "diagnostic_sources_sha256": sources,
    }
    official = {
        "role": "official",
        "id": "official",
        "revision": REVISION,
        "tag_object": TAG_OBJECT,
        "build": build,
        "prediction_code_commit": SCORE_COMMIT,
        "profiles": profiles,
        "inputs": release_inputs,
        "ir": {
            "gb10-gemm": {
                "gemm-case-1": {
                    cfg: {"status": "ok", "sha256": ir_digests[cfg]} for cfg in gemm_configs
                }
            },
            "gb10-attention": {
                "attn-case-1": {
                    "dup_a": {"status": "ok", "sha256": ir_digests["shared_dup"]},
                    "dup_b": {"status": "ok", "sha256": ir_digests["shared_dup"]},
                    "uncomputable": {"status": "ok", "sha256": ir_digests["uncomputable"]},
                    "core_unsupported": {"status": "ok", "sha256": ir_digests["core_unsupported"]},
                    "aot_unsupported": {"status": "unsupported", "reason": ["smem_limit"]},
                    "aot_failed": {
                        "status": "failed",
                        "stage": "capture_aot",
                        "reason": "ptxas error",
                    },
                }
            },
            "rtx4070-gemm": {
                "rtx-gemm-1": {"rtx_g0": {"status": "ok", "sha256": rtx_gemm_ir}},
            },
            "rtx4070-attention": {
                "rtx-attn-1": {"rtx_a0": {"status": "ok", "sha256": rtx_attn_ir}},
            },
        },
    }
    official_raw = canonical_ir(official)
    official_path = root / "official.json"
    official_path.write_bytes(official_raw)
    official_sha = sha256(official_raw)

    # Fake diagnose_l2_geometry mapping IR tags & cache state to exact boundary bytes or statuses.
    edge_bytes = {
        "low_m1": (LOW_BYTES - 1, LOW_BYTES - 1),
        "low_exact": (LOW_BYTES, LOW_BYTES - 1),
        "low_p1": (LOW_BYTES + 1, LOW_BYTES + 1),
        "high_m1": (HIGH_BYTES - 1, HIGH_BYTES + 1),
        "high_exact": (HIGH_BYTES, HIGH_BYTES),
        "high_p1": (HIGH_BYTES + 1, HIGH_BYTES + 1),
    }

    def fake_diagnose(ir_text: str, profile_text: str, l2_state: str = "cold"):
        assert profile_text == PROFILE_TEXT
        parsed = json.loads(ir_text)
        tag = parsed["tag"]
        if tag == "explicit":
            return {
                "l2_state": l2_state,
                "status": "unsupported",
                "reason": diag.UNCOMPUTABLE_REASON,
            }
        if tag == "smem":
            return {
                "l2_state": l2_state,
                "status": "unsupported",
                "reason": "Occupancy(TooMuchSharedMemory { bytes: 163840, max: 101376 })",
            }
        if tag == "shared":
            # Distinct warm vs cold values to verify cache states are never swapped.
            if l2_state == "warm":
                return {
                    "l2_state": "warm",
                    "status": "ok",
                    "w1_peak_bytes": LOW_BYTES,
                    "w2_total_read_bytes": HIGH_BYTES + 10,
                }
            return {
                "l2_state": "cold",
                "status": "ok",
                "w1_peak_bytes": LOW_BYTES - 10,
                "w2_total_read_bytes": HIGH_BYTES,
            }
        w1, w2 = edge_bytes[tag]
        # Shift cold slightly on low_exact/high_exact to distinguish warm/cold cleanly.
        if l2_state == "cold" and tag == "low_exact":
            return {
                "l2_state": "cold",
                "status": "ok",
                "w1_peak_bytes": LOW_BYTES - 1,
                "w2_total_read_bytes": LOW_BYTES,
            }
        return {
            "l2_state": l2_state,
            "status": "ok",
            "w1_peak_bytes": w1,
            "w2_total_read_bytes": w2,
        }

    return {
        "root": root,
        "inputs": inputs,
        "release_inputs": release_inputs,
        "checkout": checkout,
        "official": official,
        "official_sha": official_sha,
        "ir_digests": ir_digests,
        "wave": wave,
        "diagnose": fake_diagnose,
    }


def test_real_generator_output_passes_verify_geometry_and_boundary_semantics(tmp_path):
    fx = _build_fixture(tmp_path)
    artifact = diag.build_geometry_artifact(
        fx["root"],
        fx["official"],
        fx["official_sha"],
        fx["inputs"],
        fx["release_inputs"],
        fx["checkout"],
        fx["diagnose"],
    )

    # Publish to disk and verify end-to-end with verify_geometry_before_release.
    out_path = fx["root"] / "geometry.json"
    out_bytes = (json.dumps(artifact, indent=2, allow_nan=False) + "\n").encode("utf-8")
    out_path.write_bytes(out_bytes)
    freeze = {
        "revision": REVISION,
        "profiles": fx["checkout"]["profiles"],
        "predictions": {"path": "official.json", "sha256": fx["official_sha"]},
        "near_l2": {"path": "geometry.json", "sha256": sha256(out_bytes)},
    }
    verified = verify_geometry_before_release(
        fx["root"],
        freeze,
        fx["inputs"],
        fx["release_inputs"],
        fx["official"],
        fx["checkout"]["diagnostic_sources_sha256"],
    )
    assert verified == artifact

    # Exact closed-interval [18 MiB, 30 MiB] hit set (18 MiB - 1 and 30 MiB + 1 excluded).
    hit_tuples = {
        (h["family"], h["case_id"], h["config_id"], h["cache"], h["metric"])
        for h in artifact["w1_w2_hits"]
    }
    expected_hits = {
        ("gemm", "gemm-case-1", "low_exact", "warm", "w1"),
        ("gemm", "gemm-case-1", "low_exact", "cold", "w2"),
        ("gemm", "gemm-case-1", "low_p1", "warm", "w1"),
        ("gemm", "gemm-case-1", "low_p1", "warm", "w2"),
        ("gemm", "gemm-case-1", "low_p1", "cold", "w1"),
        ("gemm", "gemm-case-1", "low_p1", "cold", "w2"),
        ("gemm", "gemm-case-1", "high_m1", "warm", "w1"),
        ("gemm", "gemm-case-1", "high_m1", "cold", "w1"),
        ("gemm", "gemm-case-1", "high_exact", "warm", "w1"),
        ("gemm", "gemm-case-1", "high_exact", "warm", "w2"),
        ("gemm", "gemm-case-1", "high_exact", "cold", "w1"),
        ("gemm", "gemm-case-1", "high_exact", "cold", "w2"),
        # Duplicate IR configs both evaluated cleanly, with warm/cold kept distinct.
        ("attention", "attn-case-1", "dup_a", "warm", "w1"),
        ("attention", "attn-case-1", "dup_a", "cold", "w2"),
        ("attention", "attn-case-1", "dup_b", "warm", "w1"),
        ("attention", "attn-case-1", "dup_b", "cold", "w2"),
    }
    assert hit_tuples == expected_hits
    assert len(artifact["w1_w2_hits"]) == len(expected_hits)

    # Confirm boundary-outside configs are explicitly ok with exact byte counts and not in hits.
    gemm_rows = artifact["rows"]["gemm"]["gemm-case-1"]
    assert gemm_rows["low_m1"]["warm"]["w1"] == {"status": "ok", "bytes": LOW_BYTES - 1}
    assert gemm_rows["high_p1"]["cold"]["w2"] == {"status": "ok", "bytes": HIGH_BYTES + 1}

    # Confirm missing / unsupported / uncomputable preserve status and reason, never treated as ok.
    attn_rows = artifact["rows"]["attention"]["attn-case-1"]
    assert attn_rows["uncomputable"]["warm"]["w1"] == {
        "status": "uncomputable",
        "reason": diag.UNCOMPUTABLE_REASON,
    }
    assert attn_rows["core_unsupported"]["cold"]["w2"]["status"] == "unsupported"
    assert "TooMuchSharedMemory" in attn_rows["core_unsupported"]["cold"]["w2"]["reason"]
    assert attn_rows["aot_unsupported"]["warm"]["w1"] == {
        "status": "unsupported",
        "reason": '["smem_limit"]',
    }
    assert attn_rows["aot_failed"]["cold"]["w1"]["status"] == "missing"
    assert "capture_aot" in attn_rows["aot_failed"]["cold"]["w1"]["reason"]

    # Confirm resident-wave triplet and #29 list are kept separate and exact.
    assert artifact["resident_wave"] == fx["wave"]
    assert artifact["near_l2_issue_29"] == NEAR_L2_29
    assert artifact["configuration_counts"] == {"gemm": 6, "attention": 6}


def test_rejects_missing_or_replaced_ir_file(tmp_path):
    fx = _build_fixture(tmp_path)
    target = fx["root"] / "ir" / f"{fx['ir_digests']['low_m1']}.json"

    # Missing IR file for an ok official record.
    target.unlink()
    with pytest.raises(FileNotFoundError):
        diag.build_geometry_artifact(
            fx["root"],
            fx["official"],
            fx["official_sha"],
            fx["inputs"],
            fx["release_inputs"],
            fx["checkout"],
            fx["diagnose"],
        )

    # Replaced IR bytes (SHA mismatch).
    target.write_bytes(canonical_ir({"kind": "gemm", "tag": "tampered"}))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        diag.build_geometry_artifact(
            fx["root"],
            fx["official"],
            fx["official_sha"],
            fx["inputs"],
            fx["release_inputs"],
            fx["checkout"],
            fx["diagnose"],
        )


def test_rejects_noncanonical_ir_even_when_sha_matches(tmp_path):
    fx = _build_fixture(tmp_path)
    noncanonical = (json.dumps({"tag": "low_m1", "kind": "gemm"}, indent=2) + "\n").encode("utf-8")
    digest = sha256(noncanonical)
    (fx["root"] / "ir" / f"{digest}.json").write_bytes(noncanonical)

    official = deepcopy(fx["official"])
    official["ir"]["gb10-gemm"]["gemm-case-1"]["low_m1"] = {"status": "ok", "sha256": digest}
    official_sha = sha256(canonical_ir(official))

    with pytest.raises(ValueError, match="not canonical"):
        diag.build_geometry_artifact(
            fx["root"],
            official,
            official_sha,
            fx["inputs"],
            fx["release_inputs"],
            fx["checkout"],
            fx["diagnose"],
        )


def test_rejects_symlink_ir_file_and_symlink_ir_directory(tmp_path):
    fx = _build_fixture(tmp_path)
    digest = fx["ir_digests"]["low_m1"]
    ir_file = fx["root"] / "ir" / f"{digest}.json"
    outside = tmp_path / "outside.json"
    outside.write_bytes(ir_file.read_bytes())
    ir_file.unlink()
    os.symlink(outside, ir_file)

    with pytest.raises(OSError):
        diag.build_geometry_artifact(
            fx["root"],
            fx["official"],
            fx["official_sha"],
            fx["inputs"],
            fx["release_inputs"],
            fx["checkout"],
            fx["diagnose"],
        )

    # Replace ir/ directory itself with a symlink.
    real_ir_dir = tmp_path / "real_ir"
    ir_file.unlink()
    ir_file.write_bytes(outside.read_bytes())
    (fx["root"] / "ir").rename(real_ir_dir)
    os.symlink(real_ir_dir, fx["root"] / "ir")

    with pytest.raises(OSError):
        diag.build_geometry_artifact(
            fx["root"],
            fx["official"],
            fx["official_sha"],
            fx["inputs"],
            fx["release_inputs"],
            fx["checkout"],
            fx["diagnose"],
        )


def test_rejects_duplicate_json_keys_and_non_finite_numbers(tmp_path):
    fx = _build_fixture(tmp_path)
    dup_raw = b'{"kind":"gemm","kind":"gemm"}'
    dup_sha = sha256(dup_raw)
    (fx["root"] / "ir" / f"{dup_sha}.json").write_bytes(dup_raw)
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        diag.read_canonical_ir_file(fx["root"], dup_sha)

    nan_raw = b'{"val":NaN}'
    nan_sha = sha256(nan_raw)
    (fx["root"] / "ir" / f"{nan_sha}.json").write_bytes(nan_raw)
    with pytest.raises(ValueError, match="Non-finite JSON constant"):
        diag.read_canonical_ir_file(fx["root"], nan_sha)


def test_detects_cold_warm_swap_from_diagnostic_or_artifact(tmp_path):
    fx = _build_fixture(tmp_path)

    def swapped_diagnose(ir_text: str, profile_text: str, l2_state: str = "cold"):
        other = "warm" if l2_state == "cold" else "cold"
        res = fx["diagnose"](ir_text, profile_text, other)
        return res

    with pytest.raises(ValueError, match="cache state mismatch"):
        diag.build_geometry_artifact(
            fx["root"],
            fx["official"],
            fx["official_sha"],
            fx["inputs"],
            fx["release_inputs"],
            fx["checkout"],
            swapped_diagnose,
        )

    # Swapping warm/cold rows in an already built artifact must fail verify_geometry.
    artifact = diag.build_geometry_artifact(
        fx["root"],
        fx["official"],
        fx["official_sha"],
        fx["inputs"],
        fx["release_inputs"],
        fx["checkout"],
        fx["diagnose"],
    )
    swapped = deepcopy(artifact)
    row = swapped["rows"]["attention"]["attn-case-1"]["dup_a"]
    row["warm"], row["cold"] = row["cold"], row["warm"]
    swapped["result_sha256"] = sha256(canonical_ir(swapped["rows"]))
    freeze_view = {
        "revision": REVISION,
        "profiles": fx["checkout"]["profiles"],
        "predictions": {"sha256": fx["official_sha"]},
    }
    with pytest.raises(ValueError, match="closed band"):
        verify_geometry(
            swapped,
            freeze_view,
            fx["inputs"],
            fx["release_inputs"],
            fx["official"],
            fx["checkout"]["diagnostic_sources_sha256"],
        )


def test_rejects_missing_case_or_missing_config(tmp_path):
    fx = _build_fixture(tmp_path)

    missing_case = deepcopy(fx["official"])
    del missing_case["ir"]["gb10-attention"]["attn-case-1"]
    with pytest.raises(ValueError, match="case coverage"):
        diag.build_geometry_artifact(
            fx["root"],
            missing_case,
            sha256(canonical_ir(missing_case)),
            fx["inputs"],
            fx["release_inputs"],
            fx["checkout"],
            fx["diagnose"],
        )

    missing_config = deepcopy(fx["official"])
    del missing_config["ir"]["gb10-gemm"]["gemm-case-1"]["low_m1"]
    with pytest.raises(ValueError, match="candidate coverage"):
        diag.build_geometry_artifact(
            fx["root"],
            missing_config,
            sha256(canonical_ir(missing_config)),
            fx["inputs"],
            fx["release_inputs"],
            fx["checkout"],
            fx["diagnose"],
        )


def test_rejects_wrong_diagnostic_source_sha(tmp_path):
    repo_root = tmp_path / "repo"
    tagged_bytes = {}
    for rel in DIAGNOSTIC_SOURCES:
        path = repo_root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        content = f"tagged:{rel}\n".encode()
        path.write_bytes(content)
        tagged_bytes[rel] = content

    # Exact match passes.
    digests = diag.verify_diagnostic_sources(
        REVISION,
        lambda commit, rel: tagged_bytes[rel],
        repo_root=repo_root,
    )
    assert digests == {rel: sha256(raw) for rel, raw in tagged_bytes.items()}

    # Mutated working tree file fails.
    mutated = repo_root / DIAGNOSTIC_SOURCES[-1]
    mutated.write_bytes(b"tampered\n")
    with pytest.raises(ValueError, match="differs from tagged"):
        diag.verify_diagnostic_sources(
            REVISION,
            lambda commit, rel: tagged_bytes[rel],
            repo_root=repo_root,
        )

    # Wrong digest supplied to verify_geometry also fails.
    fx = _build_fixture(tmp_path)
    artifact = diag.build_geometry_artifact(
        fx["root"],
        fx["official"],
        fx["official_sha"],
        fx["inputs"],
        fx["release_inputs"],
        fx["checkout"],
        fx["diagnose"],
    )
    bad_sources = dict(fx["checkout"]["diagnostic_sources_sha256"])
    bad_sources[DIAGNOSTIC_SOURCES[0]] = "9" * 64
    freeze_view = {
        "revision": REVISION,
        "profiles": fx["checkout"]["profiles"],
        "predictions": {"sha256": fx["official_sha"]},
    }
    with pytest.raises(ValueError, match="frozen official inputs"):
        verify_geometry(
            artifact,
            freeze_view,
            fx["inputs"],
            fx["release_inputs"],
            fx["official"],
            bad_sources,
        )


def test_generate_geometry_artifact_publishes_once_and_refuses_existing_output(
    tmp_path, monkeypatch
):
    fx = _build_fixture(tmp_path)
    auth = {
        "status": diag.AUTHORIZATION_STATUS,
        "timestamp_utc": "2026-11-30T12:00:00+00:00",
        "revision": REVISION,
        "tag_object": TAG_OBJECT,
        "official_predictions_sha256": fx["official_sha"],
        "profile_sha256": PROFILE_SHA,
    }
    (fx["root"] / "auth.json").write_bytes(canonical_ir(auth))

    monkeypatch.setattr(
        diag,
        "verify_diagnostic_checkout",
        lambda *args, **kwargs: fx["checkout"],
    )
    fake_core = SimpleNamespace(
        build_info=lambda: fx["checkout"]["build"],
        diagnose_l2_geometry=fx["diagnose"],
    )
    output = fx["root"] / "near-l2-geometry.json"
    release = {"inputs": fx["release_inputs"]}

    artifact = diag.generate_geometry_artifact(
        fx["root"],
        "official.json",
        fx["official_sha"],
        output,
        "auth.json",
        "main-sha",
        release,
        RELEASE_SHA,
        fx["inputs"],
        fake_core,
    )
    assert output.is_file()
    marker = output.parent / f".v03-near-l2-{fx['official_sha']}.started.json"
    assert marker.is_file()

    # Published file passes verify_geometry_before_release directly.
    freeze = {
        "revision": REVISION,
        "profiles": fx["checkout"]["profiles"],
        "predictions": {"path": "official.json", "sha256": fx["official_sha"]},
        "near_l2": {"path": "near-l2-geometry.json", "sha256": sha256(output.read_bytes())},
    }
    assert (
        verify_geometry_before_release(
            fx["root"],
            freeze,
            fx["inputs"],
            fx["release_inputs"],
            fx["official"],
            fx["checkout"]["diagnostic_sources_sha256"],
        )
        == artifact
    )

    # Re-running against an existing output fails without overwriting it.
    original_bytes = output.read_bytes()
    with pytest.raises(FileExistsError):
        diag.generate_geometry_artifact(
            fx["root"],
            "official.json",
            fx["official_sha"],
            output,
            "auth.json",
            "main-sha",
            release,
            RELEASE_SHA,
            fx["inputs"],
            fake_core,
        )
    assert output.read_bytes() == original_bytes

    # Even with a fresh output path, an existing attempt marker blocks re-execution.
    other_output = fx["root"] / "near-l2-geometry-2.json"
    with pytest.raises(FileExistsError):
        diag.generate_geometry_artifact(
            fx["root"],
            "official.json",
            fx["official_sha"],
            other_output,
            "auth.json",
            "main-sha",
            release,
            RELEASE_SHA,
            fx["inputs"],
            fake_core,
        )
    assert not other_output.exists()


def test_generate_geometry_artifact_rejects_bad_authorization(tmp_path, monkeypatch):
    fx = _build_fixture(tmp_path)
    bad_auth = {
        "status": diag.AUTHORIZATION_STATUS,
        "timestamp_utc": "2026-11-30T12:00:00+00:00",
        "revision": "0" * 40,
        "tag_object": TAG_OBJECT,
        "official_predictions_sha256": fx["official_sha"],
        "profile_sha256": PROFILE_SHA,
    }
    (fx["root"] / "auth.json").write_bytes(canonical_ir(bad_auth))
    monkeypatch.setattr(
        diag,
        "verify_diagnostic_checkout",
        lambda *args, **kwargs: fx["checkout"],
    )
    fake_core = SimpleNamespace(
        build_info=lambda: fx["checkout"]["build"],
        diagnose_l2_geometry=fx["diagnose"],
    )
    output = fx["root"] / "near-l2-geometry.json"
    marker = output.parent / f".v03-near-l2-{fx['official_sha']}.started.json"
    with pytest.raises(ValueError, match="authorization revision"):
        diag.generate_geometry_artifact(
            fx["root"],
            "official.json",
            fx["official_sha"],
            output,
            "auth.json",
            "main-sha",
            {"inputs": fx["release_inputs"]},
            RELEASE_SHA,
            fx["inputs"],
            fake_core,
        )
    assert not marker.exists()
    assert not output.exists()


def test_diagnostic_module_does_not_break_scoring_or_prediction_closures():
    root = v03_plan.REPO_ROOT
    tracked = sorted(
        set(v03_plan.git("ls-files", "-z", "--", "*.py").decode().rstrip("\0").split("\0"))
        | {"validation/v03_near_l2_diagnostic.py"}
    )
    diag_closure = import_closure(
        root,
        ("validation.v03_near_l2_diagnostic",),
        tracked,
        APPROVED_SITES,
    )
    # Every imported local module outside the new diagnostic file itself is already in SCORE_CODE.
    assert diag_closure - {"validation/v03_near_l2_diagnostic.py"} <= set(v03_plan.SCORE_CODE)
    # Existing scoring and prediction closures remain bound and pass unchanged.
    v03_score.verify_scoring_dependencies()
    v03_predict.verify_prediction_dependencies()


def test_verify_diagnostic_checkout_checks_tag_build_profile_and_sources(tmp_path, monkeypatch):
    repo_root = tmp_path / "repo"
    profile_path, _ = v03_score.PREDICTION_PROFILES["gb10"]
    profile_bytes = canonical_ir({"identity": {"name": "gb10-tagged"}})
    profile_sha = sha256(profile_bytes)
    rtx_path, rtx_sha = v03_score.PREDICTION_PROFILES["rtx4070"]
    tagged_files = {profile_path: profile_bytes}
    for rel in DIAGNOSTIC_SOURCES:
        path = repo_root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = f"source:{rel}\n".encode()
        path.write_bytes(raw)
        tagged_files[rel] = raw

    profiles = {
        "gb10": {"path": profile_path, "sha256": profile_sha},
        "rtx4070": {"path": rtx_path, "sha256": rtx_sha},
    }
    monkeypatch.setattr(
        diag,
        "PREDICTION_PROFILES",
        {"gb10": (profile_path, profile_sha), "rtx4070": (rtx_path, rtx_sha)},
    )
    monkeypatch.setattr(diag, "published_tag_revision", lambda: REVISION)
    monkeypatch.setattr(
        diag,
        "read_published",
        lambda main, path, status: (
            {"score_code_commit": SCORE_COMMIT, "profiles": profiles},
            APPROVAL_SHA,
        ),
    )
    monkeypatch.setattr(diag, "verify_score_approval", lambda *args: SCORE_COMMIT)
    monkeypatch.setattr(diag, "require_reviewed_code", lambda code, capture: REVISION)
    monkeypatch.setattr(diag, "verify_prediction_profiles", lambda rev, profs: None)
    monkeypatch.setattr(diag, "require_tagged_core", lambda core, rev: None)

    def fake_git(*args):
        if args == ("rev-parse", f"refs/tags/{v03_score.TAG}"):
            return f"{TAG_OBJECT}\n".encode()
        if args[0] == "show":
            _, spec = args
            _, rel = spec.split(":", 1)
            return tagged_files[rel]
        raise AssertionError(f"unexpected git call: {args}")

    monkeypatch.setattr(diag, "git", fake_git)

    formal_core = SimpleNamespace(
        build_info=lambda: {"commit": REVISION, "dirty": False, "result_class": "formal"}
    )
    checked = diag.verify_diagnostic_checkout(
        "main",
        {"inputs": {}},
        RELEASE_SHA,
        formal_core,
        repo_root=repo_root,
    )
    assert checked["revision"] == REVISION
    assert checked["tag_object"] == TAG_OBJECT
    assert checked["gb10_profile_sha256"] == profile_sha
    assert checked["diagnostic_sources_sha256"] == {
        rel: sha256(tagged_files[rel]) for rel in DIAGNOSTIC_SOURCES
    }

    # Dirty build must be rejected.
    dirty_core = SimpleNamespace(
        build_info=lambda: {"commit": REVISION, "dirty": True, "result_class": "diagnostic"}
    )
    with pytest.raises(ValueError, match="dirty or classified as diagnostic"):
        diag.verify_diagnostic_checkout(
            "main",
            {"inputs": {}},
            RELEASE_SHA,
            dirty_core,
            repo_root=repo_root,
        )

    # Profile SHA drift at the tag must be rejected.
    tagged_files[profile_path] = canonical_ir({"identity": {"name": "drifted"}})
    with pytest.raises(ValueError, match="profile digest mismatch"):
        diag.verify_diagnostic_checkout(
            "main",
            {"inputs": {}},
            RELEASE_SHA,
            formal_core,
            repo_root=repo_root,
        )


def test_rejects_symlink_official_archive_and_symlink_authorization(tmp_path):
    fx = _build_fixture(tmp_path)
    real_official = tmp_path / "outside-official.json"
    real_official.write_bytes((fx["root"] / "official.json").read_bytes())
    (fx["root"] / "official.json").unlink()
    os.symlink(real_official, fx["root"] / "official.json")

    with pytest.raises(OSError):
        diag.read_official_archive(fx["root"], "official.json", fx["official_sha"])

    real_auth = tmp_path / "outside-auth.json"
    auth_payload = {
        "status": diag.AUTHORIZATION_STATUS,
        "timestamp_utc": "2026-11-30T12:00:00+00:00",
        "revision": REVISION,
        "tag_object": TAG_OBJECT,
        "official_predictions_sha256": fx["official_sha"],
        "profile_sha256": PROFILE_SHA,
    }
    real_auth.write_bytes(canonical_ir(auth_payload))
    os.symlink(real_auth, fx["root"] / "auth.json")
    with pytest.raises(OSError):
        diag.verify_authorization(
            fx["root"],
            "auth.json",
            {
                "revision": REVISION,
                "tag_object": TAG_OBJECT,
                "official_predictions_sha256": fx["official_sha"],
                "profile_sha256": PROFILE_SHA,
            },
        )


def test_rejects_bad_official_identity_bad_wave_and_preserves_marker_on_failure(
    tmp_path, monkeypatch
):
    fx = _build_fixture(tmp_path)

    bad_official = deepcopy(fx["official"])
    bad_official["prediction_code_commit"] = "0" * 40
    with pytest.raises(ValueError, match="prediction_code_commit"):
        diag.build_geometry_artifact(
            fx["root"],
            bad_official,
            sha256(canonical_ir(bad_official)),
            fx["inputs"],
            fx["release_inputs"],
            fx["checkout"],
            fx["diagnose"],
        )

    bad_inputs = deepcopy(fx["inputs"])
    bad_inputs["aot"]["cohorts"]["gb10-gemm"]["cases"]["v03-gb10-wave-exact"]["wave_reference"][
        "ctas"
    ] = 94
    with pytest.raises(ValueError, match="resident-wave triplet"):
        diag.build_geometry_artifact(
            fx["root"],
            fx["official"],
            fx["official_sha"],
            bad_inputs,
            fx["release_inputs"],
            fx["checkout"],
            fx["diagnose"],
        )

    # Mid-run diagnostic failure leaves the attempt marker on disk and publishes no output.
    auth = {
        "status": diag.AUTHORIZATION_STATUS,
        "timestamp_utc": "2026-11-30T12:00:00+00:00",
        "revision": REVISION,
        "tag_object": TAG_OBJECT,
        "official_predictions_sha256": fx["official_sha"],
        "profile_sha256": PROFILE_SHA,
    }
    (fx["root"] / "auth.json").write_bytes(canonical_ir(auth))
    monkeypatch.setattr(diag, "verify_diagnostic_checkout", lambda *a, **k: fx["checkout"])

    def failing_diagnose(*args):
        raise RuntimeError("injected core failure")

    fake_core = SimpleNamespace(
        build_info=lambda: fx["checkout"]["build"],
        diagnose_l2_geometry=failing_diagnose,
    )
    output = fx["root"] / "failed-geometry.json"
    marker = output.parent / f".v03-near-l2-{fx['official_sha']}.started.json"
    with pytest.raises(RuntimeError, match="injected core failure"):
        diag.generate_geometry_artifact(
            fx["root"],
            "official.json",
            fx["official_sha"],
            output,
            "auth.json",
            "main",
            {"inputs": fx["release_inputs"]},
            RELEASE_SHA,
            fx["inputs"],
            fake_core,
        )
    assert marker.is_file()
    assert not output.exists()

"""Test the G4 near-L2 geometry reader and artifact builder with synthetic inputs."""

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
    UNCOMPUTABLE_REASON,
    official_ir_unavailable,
    verify_geometry,
    verify_geometry_before_release,
)
from validation.v03_ldmatrix import canonical_ir

REVISION = "b" * 40
TAG_OBJECT = "c" * 40
SCORE_COMMIT = "d" * 40
RELEASE_SHA = "e" * 40
APPROVAL_SHA = "f" * 40
PROFILE_TEXT = canonical_ir({"identity": {"name": "gb10-fixture"}}).decode()
PROFILE_SHA = sha256(PROFILE_TEXT.encode())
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
        "artifact_mismatch",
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
    sources = {path: sha256(path.encode()) for path in DIAGNOSTIC_SOURCES}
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
                    # Failed artifact_match carries a sha256 field, but non-ok rows never read ir/.
                    "artifact_mismatch": {
                        "status": "failed",
                        "stage": "artifact_match",
                        "sha256": "9" * 64,
                        "reason": "Frozen artifact differs from capture AOT",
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


def _snapshot_tree(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): sha256(path.read_bytes())
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def test_real_generator_output_passes_verify_geometry_and_boundary_semantics(tmp_path):
    fx = _build_fixture(tmp_path)
    before_inputs = _snapshot_tree(fx["root"])

    official = diag.read_official_archive(fx["root"], "official.json", fx["official_sha"])
    artifact = diag.build_geometry_artifact(
        fx["root"],
        official,
        fx["official_sha"],
        fx["inputs"],
        fx["release_inputs"],
        fx["checkout"],
        fx["diagnose"],
    )

    # Publish once and verify end-to-end with verify_geometry_before_release.
    out_path = fx["root"] / "geometry.json"
    diag.write_geometry_artifact(out_path, artifact)

    # Upstream official archive and ir/ files remain strictly unmodified (one-way publication).
    after_tree = _snapshot_tree(fx["root"])
    assert set(after_tree) - set(before_inputs) == {"geometry.json"}
    for rel, digest in before_inputs.items():
        assert after_tree[rel] == digest

    freeze = {
        "revision": REVISION,
        "profiles": fx["checkout"]["profiles"],
        "predictions": {"path": "official.json", "sha256": fx["official_sha"]},
        "near_l2": {"path": "geometry.json", "sha256": sha256(out_path.read_bytes())},
    }
    verified = verify_geometry_before_release(
        fx["root"],
        freeze,
        fx["inputs"],
        fx["release_inputs"],
        official,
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
        ("attention", "attn-case-1", "dup_a", "warm", "w1"),
        ("attention", "attn-case-1", "dup_a", "cold", "w2"),
        ("attention", "attn-case-1", "dup_b", "warm", "w1"),
        ("attention", "attn-case-1", "dup_b", "cold", "w2"),
    }
    assert hit_tuples == expected_hits
    assert len(artifact["w1_w2_hits"]) == len(expected_hits)

    # Boundary-outside configs are ok with exact byte counts and not in hits.
    gemm_rows = artifact["rows"]["gemm"]["gemm-case-1"]
    assert gemm_rows["low_m1"]["warm"]["w1"] == {"status": "ok", "bytes": LOW_BYTES - 1}
    assert gemm_rows["high_p1"]["cold"]["w2"] == {"status": "ok", "bytes": HIGH_BYTES + 1}

    # Missing, unsupported, and uncomputable preserve status and reason; never treated as ok.
    attn_rows = artifact["rows"]["attention"]["attn-case-1"]
    assert attn_rows["uncomputable"]["warm"]["w1"] == {
        "status": "uncomputable",
        "reason": diag.UNCOMPUTABLE_REASON,
    }
    assert attn_rows["core_unsupported"]["cold"]["w2"] == {
        "status": "unsupported",
        "reason": "Occupancy(TooMuchSharedMemory { bytes: 163840, max: 101376 })",
    }
    assert attn_rows["aot_unsupported"]["warm"]["w1"] == {
        "status": "unsupported",
        "reason": '["smem_limit"]',
    }
    assert attn_rows["aot_failed"]["cold"]["w1"] == {
        "status": "missing",
        "reason": "official IR missing (capture_aot): ptxas error",
    }
    assert attn_rows["artifact_mismatch"]["warm"]["w2"] == {
        "status": "missing",
        "reason": "official IR missing (artifact_match): Frozen artifact differs from capture AOT",
    }

    # Resident-wave triplet and #29 list are kept separate and exact.
    assert artifact["resident_wave"] == fx["wave"]
    assert artifact["near_l2_issue_29"] == NEAR_L2_29
    assert artifact["configuration_counts"] == {"gemm": 6, "attention": 7}


def test_write_geometry_artifact_refuses_existing_output_without_overwrite(tmp_path):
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
    out_path = fx["root"] / "geometry.json"
    diag.write_geometry_artifact(out_path, artifact)
    original_bytes = out_path.read_bytes()

    with pytest.raises(FileExistsError):
        diag.write_geometry_artifact(out_path, artifact)
    assert out_path.read_bytes() == original_bytes


def test_rejects_missing_or_replaced_ir_file(tmp_path):
    fx = _build_fixture(tmp_path)
    target = fx["root"] / "ir" / f"{fx['ir_digests']['low_m1']}.json"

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
    noncanonical = (json.dumps({"tag": "low_m1", "kind": "gemm"}, indent=2) + "\n").encode()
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


def test_rejects_symlink_ir_file_directory_and_official_archive(tmp_path):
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

    real_official = tmp_path / "outside-official.json"
    real_official.write_bytes((fx["root"] / "official.json").read_bytes())
    (fx["root"] / "official.json").unlink()
    os.symlink(real_official, fx["root"] / "official.json")

    with pytest.raises(OSError):
        diag.read_official_archive(fx["root"], "official.json", fx["official_sha"])


@pytest.mark.parametrize(
    ("raw", "pattern"),
    [
        (b'{"kind":"gemm","kind":"gemm"}', "Duplicate JSON field"),
        (b'{"val":NaN}', "Non-finite JSON number"),
        (b'{"val":Infinity}', "Non-finite JSON number"),
        (b'{"val":-Infinity}', "Non-finite JSON number"),
        (b'{"val":1e999}', "Non-finite JSON number"),
        (b'{"val":-1e999}', "Non-finite JSON number"),
        (b'{"predictions":{"latency":1e999},"ir":{}}', "Non-finite JSON number"),
        (b'{"predictions":{"latency":-1e999},"ir":{}}', "Non-finite JSON number"),
    ],
)
def test_rejects_duplicate_fields_and_non_finite_numbers_in_ir_and_official_archive(
    tmp_path, raw, pattern
):
    fx = _build_fixture(tmp_path)
    digest = sha256(raw)

    # Reject in ir/<sha256>.json even with matching digest.
    (fx["root"] / "ir" / f"{digest}.json").write_bytes(raw)
    with pytest.raises(ValueError, match=pattern):
        diag.read_canonical_ir_file(fx["root"], digest)

    # Reject in official archive even with matching digest.
    (fx["root"] / "bad-official.json").write_bytes(raw)
    with pytest.raises(ValueError, match=pattern):
        diag.read_official_archive(fx["root"], "bad-official.json", digest)


def test_detects_cold_warm_swap_from_diagnostic_or_artifact(tmp_path):
    fx = _build_fixture(tmp_path)

    def swapped_diagnose(ir_text: str, profile_text: str, l2_state: str = "cold"):
        other = "warm" if l2_state == "cold" else "cold"
        return fx["diagnose"](ir_text, profile_text, other)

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

    digests = diag.verify_diagnostic_sources(
        REVISION,
        lambda commit, rel: tagged_bytes[rel],
        repo_root=repo_root,
    )
    assert digests == {rel: sha256(raw) for rel, raw in tagged_bytes.items()}

    mutated = repo_root / DIAGNOSTIC_SOURCES[-1]
    mutated.write_bytes(b"tampered\n")
    with pytest.raises(ValueError, match="differs from tagged"):
        diag.verify_diagnostic_sources(
            REVISION,
            lambda commit, rel: tagged_bytes[rel],
            repo_root=repo_root,
        )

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


def test_other_model_unsupported_keeps_original_reason_without_reclassification(tmp_path):
    fx = _build_fixture(tmp_path)

    def custom_unsupported(ir_text: str, profile_text: str, l2_state: str = "cold"):
        parsed = json.loads(ir_text)
        if parsed["tag"] == "smem":
            # Even if reason mentions "explicit", only the exact UNCOMPUTABLE_REASON maps to uncomputable.
            return {
                "l2_state": l2_state,
                "status": "unsupported",
                "reason": 'Unsupported("explicit custom error")',
            }
        return fx["diagnose"](ir_text, profile_text, l2_state)

    artifact = diag.build_geometry_artifact(
        fx["root"],
        fx["official"],
        fx["official_sha"],
        fx["inputs"],
        fx["release_inputs"],
        fx["checkout"],
        custom_unsupported,
    )
    row = artifact["rows"]["attention"]["attn-case-1"]["core_unsupported"]["warm"]
    assert row["w1"] == {"status": "unsupported", "reason": 'Unsupported("explicit custom error")'}
    assert row["w2"] == {"status": "unsupported", "reason": 'Unsupported("explicit custom error")'}


def test_rejects_bad_official_identity_and_bad_resident_wave(tmp_path):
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

    tagged_files[profile_path] = canonical_ir({"identity": {"name": "drifted"}})
    with pytest.raises(ValueError, match="profile digest mismatch"):
        diag.verify_diagnostic_checkout(
            "main",
            {"inputs": {}},
            RELEASE_SHA,
            formal_core,
            repo_root=repo_root,
        )


def test_diagnostic_module_closure_and_scoring_prediction_closures():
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


@pytest.mark.parametrize(
    "bad_stage",
    [None, "", "   ", 123, ["capture_aot"], " capture_aot ", "unknown_stage", "capture_aot): x"],
)
def test_failed_official_ir_requires_valid_registered_stage(tmp_path, bad_stage):
    fx = _build_fixture(tmp_path)
    official = deepcopy(fx["official"])
    record = {"status": "failed", "reason": "ptxas error"}
    if bad_stage is not None:
        record["stage"] = bad_stage
    official["ir"]["gb10-attention"]["attn-case-1"]["aot_failed"] = record
    with pytest.raises(ValueError, match="registered failure stage"):
        diag.build_geometry_artifact(
            fx["root"],
            official,
            sha256(canonical_ir(official)),
            fx["inputs"],
            fx["release_inputs"],
            fx["checkout"],
            fx["diagnose"],
        )


def test_failed_stage_and_reason_encoding_is_injective():
    stages = ("capture_aot", "frozen_frontend", "artifact_match")
    reasons = (
        "error",
        " error ",
        "a): b",
        "frozen_frontend): error",
        "official IR missing (capture_aot): nested",
    )
    encoded = [
        official_ir_unavailable({"status": "failed", "stage": stage, "reason": reason})["reason"]
        for stage in stages
        for reason in reasons
    ]
    assert len(encoded) == len(set(encoded))


@pytest.mark.parametrize(
    "mutation",
    [
        "ok_whole_case_missing",
        "failed_to_uncomputable",
        "failed_to_unsupported",
        "failed_reason_tampered",
        "unsupported_to_missing",
        "unsupported_reason_tampered",
        "ok_w1_w2_split",
        "uncomputable_to_unsupported",
        "unsupported_to_uncomputable",
    ],
)
def test_verify_geometry_rejects_status_relabeling_even_after_rehash(tmp_path, mutation):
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
    tampered = deepcopy(artifact)
    gemm_rows = tampered["rows"]["gemm"]["gemm-case-1"]
    attn_rows = tampered["rows"]["attention"]["attn-case-1"]

    if mutation == "ok_whole_case_missing":
        for cfg in gemm_rows:
            gemm_rows[cfg] = {
                cache: {
                    metric: {"status": "missing", "reason": "forged"} for metric in ("w1", "w2")
                }
                for cache in ("warm", "cold")
            }
        tampered["w1_w2_hits"] = [h for h in tampered["w1_w2_hits"] if h["family"] != "gemm"]
    elif mutation == "failed_to_uncomputable":
        attn_rows["aot_failed"]["warm"] = {
            metric: {"status": "uncomputable", "reason": UNCOMPUTABLE_REASON}
            for metric in ("w1", "w2")
        }
    elif mutation == "failed_to_unsupported":
        attn_rows["aot_failed"]["warm"] = {
            metric: {"status": "unsupported", "reason": "ptxas error"} for metric in ("w1", "w2")
        }
    elif mutation == "failed_reason_tampered":
        attn_rows["aot_failed"]["cold"] = {
            metric: {
                "status": "missing",
                "reason": "official IR missing (frozen_frontend): ptxas error",
            }
            for metric in ("w1", "w2")
        }
    elif mutation == "unsupported_to_missing":
        attn_rows["aot_unsupported"]["warm"] = {
            metric: {"status": "missing", "reason": '["smem_limit"]'} for metric in ("w1", "w2")
        }
    elif mutation == "unsupported_reason_tampered":
        attn_rows["aot_unsupported"]["warm"] = {
            metric: {"status": "unsupported", "reason": '["other_limit"]'}
            for metric in ("w1", "w2")
        }
    elif mutation == "ok_w1_w2_split":
        gemm_rows["low_m1"]["warm"]["w1"] = {
            "status": "unsupported",
            "reason": "Occupancy(TooMuchSharedMemory { bytes: 1, max: 0 })",
        }
    elif mutation == "uncomputable_to_unsupported":
        attn_rows["uncomputable"]["warm"] = {
            metric: {"status": "unsupported", "reason": UNCOMPUTABLE_REASON}
            for metric in ("w1", "w2")
        }
    elif mutation == "unsupported_to_uncomputable":
        attn_rows["core_unsupported"]["warm"] = {
            metric: {
                "status": "uncomputable",
                "reason": "Occupancy(TooMuchSharedMemory { bytes: 163840, max: 101376 })",
            }
            for metric in ("w1", "w2")
        }

    tampered["result_sha256"] = sha256(canonical_ir(tampered["rows"]))
    freeze_view = {
        "revision": REVISION,
        "profiles": fx["checkout"]["profiles"],
        "predictions": {"sha256": fx["official_sha"]},
    }
    with pytest.raises(ValueError):
        verify_geometry(
            tampered,
            freeze_view,
            fx["inputs"],
            fx["release_inputs"],
            fx["official"],
            fx["checkout"]["diagnostic_sources_sha256"],
        )


def test_uncomputable_reason_matches_rust_python_rs_source_and_guard():
    python_rs = (v03_plan.REPO_ROOT / "crates/vgpu-core/src/python.rs").read_text(encoding="utf-8")
    quoted = f'"{UNCOMPUTABLE_REASON}"'
    # Exact wording must appear once in python.rs.
    assert python_rs.count(quoted) == 1

    start = python_rs.index("fn diagnose_l2_geometry")
    end = python_rs.index("#[pyfunction]", start)
    fn_body = python_rs[start:end]
    normalized_lines = [line.strip() for line in fn_body.splitlines() if line.strip()]
    expected_guard = [
        "if !IrL2::geometry_supported(&ir) {",
        'd.set_item("status", "unsupported")?;',
        f'd.set_item("reason", {quoted})?;',
        "return Ok(d);",
        "}",
    ]
    matches = [
        i
        for i in range(len(normalized_lines) - len(expected_guard) + 1)
        if normalized_lines[i : i + len(expected_guard)] == expected_guard
    ]
    assert len(matches) == 1
    assert 'd.set_item("reason", format!("{error:?}"))?;' in normalized_lines


@pytest.mark.parametrize("exc_type", [ValueError, RuntimeError, KeyError])
def test_mid_run_diagnostic_exception_aborts_without_artifact(tmp_path, exc_type):
    fx = _build_fixture(tmp_path)
    calls = 0

    def failing_mid_run(ir_text: str, profile_text: str, l2_state: str = "cold"):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise exc_type("injected failure")
        return fx["diagnose"](ir_text, profile_text, l2_state)

    out_path = fx["root"] / "never-written.json"
    with pytest.raises(exc_type):
        artifact = diag.build_geometry_artifact(
            fx["root"],
            fx["official"],
            fx["official_sha"],
            fx["inputs"],
            fx["release_inputs"],
            fx["checkout"],
            failing_mid_run,
        )
        diag.write_geometry_artifact(out_path, artifact)
    assert calls == 3
    assert not out_path.exists()


def test_all_ok_rows_unsupported_still_builds_descriptive_artifact(tmp_path):
    fx = _build_fixture(tmp_path)

    def all_unsupported(ir_text: str, profile_text: str, l2_state: str = "cold"):
        return {
            "l2_state": l2_state,
            "status": "unsupported",
            "reason": "Occupancy(TooMuchSharedMemory { bytes: 200000, max: 101376 })",
        }

    artifact = diag.build_geometry_artifact(
        fx["root"],
        fx["official"],
        fx["official_sha"],
        fx["inputs"],
        fx["release_inputs"],
        fx["checkout"],
        all_unsupported,
    )
    assert artifact["w1_w2_hits"] == []
    assert artifact["rows"]["gemm"]["gemm-case-1"]["low_exact"]["warm"]["w1"] == {
        "status": "unsupported",
        "reason": "Occupancy(TooMuchSharedMemory { bytes: 200000, max: 101376 })",
    }


def _patch_checkout_for_profile_bytes(tmp_path, monkeypatch, profile_bytes: bytes):
    repo_root = tmp_path / "repo"
    profile_path, _ = v03_score.PREDICTION_PROFILES["gb10"]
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
    return repo_root, formal_core, profile_sha


@pytest.mark.parametrize(
    "raw",
    [
        b'\xef\xbb\xbf{"secret_token":"do_not_leak"}',
        '{"secret_token":"do_not_leak"}'.encode("utf-16"),
        '{"secret_token":"do_not_leak"}'.encode("utf-16-be"),
        '{"secret_token":"do_not_leak"}'.encode("utf-32"),
        '{"secret_token":"do_not_leak"}'.encode("utf-32-be"),
        b'{"secret_token":"\xed\xa0\x80"}',
        b'{"secret_token":"\xe4\xb8"}',
        b'{"secret_token":"\xff"}',
    ],
    ids=[
        "utf8-bom",
        "utf16-bom",
        "utf16-be",
        "utf32-bom",
        "utf32-be",
        "utf8-surrogate",
        "utf8-truncated",
        "utf8-invalid-byte",
    ],
)
def test_rejects_bom_utf16_utf32_and_invalid_utf8_across_official_ir_and_profile(
    tmp_path, monkeypatch, raw
):
    fx = _build_fixture(tmp_path)
    digest = sha256(raw)

    # 1. Official archive reading path (matching SHA, error must not leak content or path).
    official_rel = "secret-dir/official-bad.json"
    official_file = fx["root"] / official_rel
    official_file.parent.mkdir(parents=True, exist_ok=True)
    official_file.write_bytes(raw)
    with pytest.raises(ValueError) as official_exc:
        diag.read_official_archive(fx["root"], official_rel, digest)
    assert str(official_exc.value) == "Invalid JSON"
    assert "secret_token" not in str(official_exc.value)
    assert "secret-dir" not in str(official_exc.value)

    # 2. Archived IR file reading path (matching SHA, error must not leak content or path).
    (fx["root"] / "ir" / f"{digest}.json").write_bytes(raw)
    with pytest.raises(ValueError) as ir_exc:
        diag.read_canonical_ir_file(fx["root"], digest)
    assert str(ir_exc.value) == "Invalid JSON"
    assert "secret_token" not in str(ir_exc.value)
    assert digest not in str(ir_exc.value)

    # 3. Tagged GB10 profile reading path in verify_diagnostic_checkout (matching SHA).
    repo_root, formal_core, _ = _patch_checkout_for_profile_bytes(tmp_path, monkeypatch, raw)
    with pytest.raises(ValueError) as profile_exc:
        diag.verify_diagnostic_checkout(
            "main",
            {"inputs": {}},
            RELEASE_SHA,
            formal_core,
            repo_root=repo_root,
        )
    assert str(profile_exc.value) == "Invalid JSON"
    assert "secret_token" not in str(profile_exc.value)
    assert "gb10" not in str(profile_exc.value)


def test_accepts_valid_utf8_across_official_ir_and_profile(tmp_path, monkeypatch):
    fx = _build_fixture(tmp_path)

    # 1. Official archive accepts valid UTF-8 (including multi-byte UTF-8 text).
    utf8_official = b'{"ir":{},"note":"caf\xc3\xa9"}'
    utf8_official_sha = sha256(utf8_official)
    (fx["root"] / "utf8-official.json").write_bytes(utf8_official)
    parsed_official = diag.read_official_archive(
        fx["root"], "utf8-official.json", utf8_official_sha
    )
    assert parsed_official == {"ir": {}, "note": "caf\u00e9"}

    # 2. IR reader accepts canonical UTF-8 bytes (canonical_ir escapes non-ASCII).
    canonical_payload = canonical_ir({"kind": "gemm", "note": "caf\u00e9"})
    canonical_sha = sha256(canonical_payload)
    (fx["root"] / "ir" / f"{canonical_sha}.json").write_bytes(canonical_payload)
    assert diag.read_canonical_ir_file(fx["root"], canonical_sha) == canonical_payload.decode()

    # 3. Profile checkout reader accepts valid UTF-8 bytes (including multi-byte UTF-8 text).
    utf8_profile = b'{"identity":{"name":"gb10-caf\xc3\xa9"}}'
    repo_root, formal_core, profile_sha = _patch_checkout_for_profile_bytes(
        tmp_path, monkeypatch, utf8_profile
    )
    checked = diag.verify_diagnostic_checkout(
        "main",
        {"inputs": {}},
        RELEASE_SHA,
        formal_core,
        repo_root=repo_root,
    )
    assert checked["gb10_profile_sha256"] == profile_sha
    assert checked["gb10_profile_text"] == '{"identity":{"name":"gb10-caf\u00e9"}}'

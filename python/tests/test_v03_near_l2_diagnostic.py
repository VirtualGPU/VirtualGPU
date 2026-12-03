"""Test the G4 near-L2 geometry reader and artifact builder with synthetic inputs."""

import ast
import base64
import hashlib
import json
import os
import stat
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile, ZipInfo

import pytest

from validation import v03_approvals, v03_plan, v03_predict, v03_score
from validation import v03_near_l2_diagnostic as diag
from validation.holdout import sha256
from validation.v03_artifacts import canonical_json
from validation.v03_dependencies import APPROVED_SITES, import_closure
from validation.v03_geometry import (
    DIAGNOSTIC_SOURCES,
    GEOMETRY_ARTIFACT_NAME,
    HIGH_BYTES,
    LOW_BYTES,
    NEAR_L2_29,
    OFFICIAL_PREDICTIONS_NAME,
    RESIDENT_WAVE,
    UNCOMPUTABLE_REASON,
    official_ir_unavailable,
    publish_geometry_index,
    read_geometry_artifact,
    read_geometry_run,
    reserve_geometry_marker,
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

    wave = {
        key: {
            "config_id": f"wave-cfg-{count}",
            "ctas": count,
            "full_wave_capacity": 96,
            "resident_ctas_per_sm": 2,
            "resources": {
                "registers_per_thread": 64,
                "static_smem_bytes": 49152,
            },
        }
        for key, count in RESIDENT_WAVE.items()
    }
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


def _build_synthetic_core_wheel(
    base_dir: Path,
    *,
    distribution: str = "virtualgpu",
    version: str = "0.24.0",
    files: dict[str, bytes] | None = None,
    core_member: str = "virtualgpu/_core.cpython-312-x86_64-linux-gnu.so",
    modules: list[list[str]] | None = None,
    tamper_record: dict[str, tuple[str, str]] | None = None,
):
    """Create a real synthetic wheel zip with valid METADATA/RECORD and identical unpacked root."""
    if files is None:
        files = {
            "virtualgpu/__init__.py": b"__version__ = '0.24.0'\n",
            "virtualgpu/api.py": b"API = 1\n",
            core_member: b"\x7fELFsynthetic-core-binary",
        }
    dist_info = f"{distribution}-{version}.dist-info"
    metadata_name = f"{dist_info}/METADATA"
    wheel_meta_name = f"{dist_info}/WHEEL"
    record_name = f"{dist_info}/RECORD"

    all_files = dict(files)
    all_files[metadata_name] = (
        f"Metadata-Version: 2.1\nName: {distribution}\nVersion: {version}\n".encode()
    )
    all_files[wheel_meta_name] = (
        b"Wheel-Version: 1.0\nGenerator: synthetic\nRoot-Is-Purelib: false\nTag: cp312-cp312-linux_x86_64\n"
    )

    record_lines = []
    for name in sorted(all_files):
        raw = all_files[name]
        if tamper_record and name in tamper_record:
            digest_text, size_text = tamper_record[name]
        else:
            b64 = (
                base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).rstrip(b"=").decode("ascii")
            )
            digest_text = f"sha256={b64}"
            size_text = str(len(raw))
        record_lines.append(f"{name},{digest_text},{size_text}")
    record_lines.append(f"{record_name},,")
    all_files[record_name] = ("\n".join(record_lines) + "\n").encode()

    base_dir.mkdir(parents=True, exist_ok=True)
    archive = base_dir / f"{distribution}-{version}-cp312-cp312-linux_x86_64.whl"
    root = base_dir / "unpacked"
    root.mkdir(parents=True, exist_ok=True)

    with ZipFile(archive, "w") as zf:
        for name in sorted(all_files):
            raw = all_files[name]
            info = ZipInfo(name)
            mode = 0o755 if name.endswith(".so") else 0o644
            info.external_attr = (stat.S_IFREG | mode) << 16
            zf.writestr(info, raw)
            dest = root / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(raw)
            os.chmod(dest, mode)

    wheel_sha = sha256(archive.read_bytes())
    if modules is None:
        modules = [
            ["virtualgpu", "virtualgpu/__init__.py"],
            ["virtualgpu._core", core_member],
        ]
    core_wheel = {
        "distribution": distribution,
        "version": version,
        "archive": str(archive),
        "root": str(root),
        "modules": modules,
    }
    tagged_py = {
        f"python/{name}": raw
        for name, raw in files.items()
        if name.startswith("virtualgpu/") and name.endswith(".py")
    }
    formal_core = SimpleNamespace(
        __file__=str(root / core_member),
        build_info=lambda: {"commit": REVISION, "dirty": False, "result_class": "formal"},
    )
    return core_wheel, wheel_sha, formal_core, tagged_py


def test_verify_diagnostic_checkout_checks_tag_build_profile_and_sources(tmp_path, monkeypatch):
    repo_root = tmp_path / "repo"
    profile_path, _ = v03_score.PREDICTION_PROFILES["gb10"]
    profile_bytes = canonical_ir({"identity": {"name": "gb10-tagged"}})
    profile_sha = sha256(profile_bytes)
    rtx_path, rtx_sha = v03_score.PREDICTION_PROFILES["rtx4070"]
    core_wheel, wheel_sha, formal_core, tagged_py = _build_synthetic_core_wheel(tmp_path / "wheel")
    tagged_files = {profile_path: profile_bytes, **tagged_py}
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

    def fake_git(*args):
        if args == ("rev-parse", f"refs/tags/{v03_score.TAG}"):
            return f"{TAG_OBJECT}\n".encode()
        if args[0] == "show":
            _, spec = args
            _, rel = spec.split(":", 1)
            return tagged_files[rel]
        raise AssertionError(f"unexpected git call: {args}")

    monkeypatch.setattr(diag, "git", fake_git)

    checked = diag.verify_diagnostic_checkout(
        "main",
        {"inputs": {}},
        RELEASE_SHA,
        formal_core,
        core_wheel,
        wheel_sha,
        repo_root=repo_root,
    )
    assert checked["revision"] == REVISION
    assert checked["tag_object"] == TAG_OBJECT
    assert checked["wheel_sha256"] == wheel_sha
    assert checked["gb10_profile_sha256"] == profile_sha
    assert checked["diagnostic_sources_sha256"] == {
        rel: sha256(tagged_files[rel]) for rel in DIAGNOSTIC_SOURCES
    }

    dirty_core = SimpleNamespace(
        __file__=formal_core.__file__,
        build_info=lambda: {"commit": REVISION, "dirty": True, "result_class": "diagnostic"},
    )
    with pytest.raises(ValueError, match="expected the formal build"):
        diag.verify_diagnostic_checkout(
            "main",
            {"inputs": {}},
            RELEASE_SHA,
            dirty_core,
            core_wheel,
            wheel_sha,
            repo_root=repo_root,
        )

    tagged_files[profile_path] = canonical_ir({"identity": {"name": "drifted"}})
    with pytest.raises(ValueError, match="profile digest mismatch"):
        diag.verify_diagnostic_checkout(
            "main",
            {"inputs": {}},
            RELEASE_SHA,
            formal_core,
            core_wheel,
            wheel_sha,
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
    core_wheel, wheel_sha, formal_core, tagged_py = _build_synthetic_core_wheel(tmp_path / "wheel")
    tagged_files = {profile_path: profile_bytes, **tagged_py}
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

    def fake_git(*args):
        if args == ("rev-parse", f"refs/tags/{v03_score.TAG}"):
            return f"{TAG_OBJECT}\n".encode()
        if args[0] == "show":
            _, spec = args
            _, rel = spec.split(":", 1)
            return tagged_files[rel]
        raise AssertionError(f"unexpected git call: {args}")

    monkeypatch.setattr(diag, "git", fake_git)
    return repo_root, formal_core, core_wheel, wheel_sha, profile_sha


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
    repo_root, formal_core, core_wheel, wheel_sha, _ = _patch_checkout_for_profile_bytes(
        tmp_path, monkeypatch, raw
    )
    with pytest.raises(ValueError) as profile_exc:
        diag.verify_diagnostic_checkout(
            "main",
            {"inputs": {}},
            RELEASE_SHA,
            formal_core,
            core_wheel,
            wheel_sha,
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
    repo_root, formal_core, core_wheel, wheel_sha, profile_sha = _patch_checkout_for_profile_bytes(
        tmp_path, monkeypatch, utf8_profile
    )
    checked = diag.verify_diagnostic_checkout(
        "main",
        {"inputs": {}},
        RELEASE_SHA,
        formal_core,
        core_wheel,
        wheel_sha,
        repo_root=repo_root,
    )
    assert checked["gb10_profile_sha256"] == profile_sha
    assert checked["gb10_profile_text"] == '{"identity":{"name":"gb10-caf\u00e9"}}'


# --- Phase 1 tests: core wheel, 7-key & WaveReference, canonical bytes, DECISIONS-19 #4 ---


def test_geometry_never_depends_on_require_tagged_core_while_scorer_keeps_it():
    for rel in ("validation/v03_geometry.py", "validation/v03_near_l2_diagnostic.py"):
        source = (v03_plan.REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(source)
        names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                names.add(node.id)
            elif isinstance(node, ast.Attribute):
                names.add(node.attr)
            elif isinstance(node, ast.alias):
                names.add(node.name)
                if node.asname:
                    names.add(node.asname)
        assert "require_tagged_core" not in names

    scorer_source = (v03_plan.REPO_ROOT / "validation/v03_score.py").read_text(encoding="utf-8")
    scorer_tree = ast.parse(scorer_source)
    scorer_defs = {node.name for node in ast.walk(scorer_tree) if isinstance(node, ast.FunctionDef)}
    scorer_calls = {
        node.func.id
        for node in ast.walk(scorer_tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert "require_tagged_core" in scorer_defs
    assert "require_tagged_core" in scorer_calls


def test_verify_geometry_core_wheel_accepts_valid_wheel_and_imports():
    import tempfile

    with tempfile.TemporaryDirectory(prefix="v03-geom-wheel-") as temp:
        base = Path(temp) / "wheel"
        core_wheel, wheel_sha, formal_core, tagged_py = _build_synthetic_core_wheel(base)
        pkg_mod = SimpleNamespace(
            __file__=str(Path(core_wheel["root"]) / "virtualgpu/__init__.py"),
            __path__=[str(Path(core_wheel["root"]) / "virtualgpu")],
        )
        api_mod = SimpleNamespace(__file__=str(Path(core_wheel["root"]) / "virtualgpu/api.py"))
        loaded = {
            "virtualgpu": pkg_mod,
            "virtualgpu._core": formal_core,
            "virtualgpu.api": api_mod,
        }
        import_paths = [core_wheel["root"], str(Path(temp) / "checkout")]

        verified = diag.verify_geometry_core_wheel(
            core_wheel,
            wheel_sha,
            formal_core,
            REVISION,
            lambda commit, path: tagged_py[path],
            modules=loaded,
            import_paths=import_paths,
            expected_import_paths=list(import_paths),
        )
        assert verified["distribution"] == "virtualgpu"
        assert verified["version"] == "0.24.0"
        assert verified["wheel_sha256"] == wheel_sha
        assert verified["core_file"] == formal_core.__file__
        assert verified["build"] == {"commit": REVISION, "dirty": False, "result_class": "formal"}


@pytest.mark.parametrize(
    ("case", "expected_error"),
    [
        ("archive_sha_mismatch", "Wheel archive SHA-256 mismatch"),
        ("archive_symlink", "A required file is missing or is a link"),
        ("root_symlink", "A private directory is missing or reached through a link"),
        ("record_digest_mismatch", "Wheel RECORD digest or size mismatch"),
        ("unpacked_tampered", "Unpacked wheel file tree, mode or bytes differ"),
        ("extra_unpacked_file", "Unpacked wheel file tree, mode or bytes differ"),
        ("validation_package", "must not contain a validation package or module"),
        ("validation_module", "must not contain a validation package or module"),
        ("virtualgpu_py_mismatch", "Wheel Python source differs from tagged"),
        ("missing_virtualgpu_init", "must include virtualgpu/__init__.py"),
        (
            "loaded_core_wrong_file",
            "Loaded virtualgpu._core file differs from the verified core wheel",
        ),
        ("loaded_core_missing_build_info", "lacks callable build_info"),
        ("dirty_build", "expected the formal build"),
        ("diagnostic_build", "expected the formal build"),
        ("wrong_commit_build", "expected the formal build"),
        ("extra_build_key", "expected the formal build"),
        ("missing_core_binding", "must bind virtualgpu._core"),
        ("sys_modules_mismatch", "sys.modules binding"),
        ("wrong_import_paths", "Unreviewed Python import path"),
    ],
)
def test_verify_geometry_core_wheel_rejects_invalid_wheel_or_core(case, expected_error):
    import tempfile

    core_member = "virtualgpu/_core.cpython-312-x86_64-linux-gnu.so"
    with tempfile.TemporaryDirectory(prefix="v03-geom-wheel-") as temp:
        base = Path(temp) / "wheel"
        files = {
            "virtualgpu/__init__.py": b"__version__ = '0.24.0'\n",
            "virtualgpu/api.py": b"API = 1\n",
            core_member: b"\x7fELFsynthetic-core-binary",
        }
        tamper_record = None
        modules_binding = None

        if case == "record_digest_mismatch":
            tamper_record = {core_member: ("sha256=" + "A" * 43, str(len(files[core_member])))}
        elif case == "validation_package":
            files["validation/__init__.py"] = b"# shadow package\n"
        elif case == "validation_module":
            files["validation.py"] = b"# shadow module\n"
        elif case == "missing_virtualgpu_init":
            del files["virtualgpu/__init__.py"]
            modules_binding = [["virtualgpu._core", core_member]]
        elif case == "missing_core_binding":
            modules_binding = [["virtualgpu", "virtualgpu/__init__.py"]]

        core_wheel, wheel_sha, formal_core, tagged_py = _build_synthetic_core_wheel(
            base,
            files=files,
            core_member=core_member,
            modules=modules_binding,
            tamper_record=tamper_record,
        )
        root = Path(core_wheel["root"])
        pkg_mod = SimpleNamespace(
            __file__=str(root / "virtualgpu/__init__.py"),
            __path__=[str(root / "virtualgpu")],
        )
        loaded_modules = None
        import_paths = None
        expected_import_paths = None

        if case == "archive_sha_mismatch":
            wheel_sha = "0" * 64
        elif case == "archive_symlink":
            link = base / "alias.whl"
            os.symlink(core_wheel["archive"], link)
            core_wheel["archive"] = str(link)
        elif case == "root_symlink":
            link = base / "alias_root"
            os.symlink(core_wheel["root"], link)
            core_wheel["root"] = str(link)
        elif case == "unpacked_tampered":
            (root / core_member).write_bytes(b"\x7fELFtampered-core-binary")
        elif case == "extra_unpacked_file":
            (root / "virtualgpu/injected.py").write_bytes(b"EVIL = 1\n")
        elif case == "virtualgpu_py_mismatch":
            tagged_py["python/virtualgpu/api.py"] = b"API = 2\n"
        elif case == "loaded_core_wrong_file":
            checkout_so = Path(temp) / "checkout" / "virtualgpu" / "_core.so"
            checkout_so.parent.mkdir(parents=True, exist_ok=True)
            checkout_so.write_bytes(files[core_member])
            formal_core = SimpleNamespace(
                __file__=str(checkout_so),
                build_info=formal_core.build_info,
            )
        elif case == "loaded_core_missing_build_info":
            formal_core = SimpleNamespace(__file__=formal_core.__file__)
        elif case == "dirty_build":
            formal_core = SimpleNamespace(
                __file__=formal_core.__file__,
                build_info=lambda: {"commit": REVISION, "dirty": True, "result_class": "formal"},
            )
        elif case == "diagnostic_build":
            formal_core = SimpleNamespace(
                __file__=formal_core.__file__,
                build_info=lambda: {
                    "commit": REVISION,
                    "dirty": False,
                    "result_class": "diagnostic",
                },
            )
        elif case == "wrong_commit_build":
            formal_core = SimpleNamespace(
                __file__=formal_core.__file__,
                build_info=lambda: {"commit": "a" * 40, "dirty": False, "result_class": "formal"},
            )
        elif case == "extra_build_key":
            formal_core = SimpleNamespace(
                __file__=formal_core.__file__,
                build_info=lambda: {
                    "commit": REVISION,
                    "dirty": False,
                    "result_class": "formal",
                    "extra": 1,
                },
            )
        elif case == "sys_modules_mismatch":
            other_core = SimpleNamespace(
                __file__=formal_core.__file__,
                build_info=formal_core.build_info,
            )
            loaded_modules = {"virtualgpu": pkg_mod, "virtualgpu._core": other_core}
            import_paths = [core_wheel["root"]]
            expected_import_paths = [core_wheel["root"]]
        elif case == "wrong_import_paths":
            loaded_modules = {"virtualgpu": pkg_mod, "virtualgpu._core": formal_core}
            import_paths = [core_wheel["root"], "/unapproved/path"]
            expected_import_paths = [core_wheel["root"]]

        with pytest.raises(ValueError, match=expected_error):
            diag.verify_geometry_core_wheel(
                core_wheel,
                wheel_sha,
                formal_core,
                REVISION,
                lambda commit, path: tagged_py[path],
                modules=loaded_modules,
                import_paths=import_paths,
                expected_import_paths=expected_import_paths,
            )


def test_verify_geometry_requires_exact_seven_top_level_keys(tmp_path):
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
    freeze_view = {
        "revision": REVISION,
        "profiles": fx["checkout"]["profiles"],
        "predictions": {"sha256": fx["official_sha"]},
    }
    sources = fx["checkout"]["diagnostic_sources_sha256"]

    extra = deepcopy(artifact)
    extra["unexpected"] = True
    with pytest.raises(ValueError, match="exact seven registered keys"):
        verify_geometry(
            extra, freeze_view, fx["inputs"], fx["release_inputs"], fx["official"], sources
        )

    for key in list(artifact):
        missing = deepcopy(artifact)
        del missing[key]
        with pytest.raises(ValueError, match="exact seven registered keys"):
            verify_geometry(
                missing, freeze_view, fx["inputs"], fx["release_inputs"], fx["official"], sources
            )

    with pytest.raises(ValueError, match="exact seven registered keys"):
        verify_geometry(
            [], freeze_view, fx["inputs"], fx["release_inputs"], fx["official"], sources
        )


def test_verify_geometry_wave_reference_whole_object_and_no_hardcoded_resources(tmp_path):
    fx = _build_fixture(tmp_path)
    # Non-hardcoded arbitrary resource values matching public AOT must be accepted.
    custom_inputs = deepcopy(fx["inputs"])
    for idx, (key, count) in enumerate(RESIDENT_WAVE.items()):
        custom_inputs["aot"]["cohorts"]["gb10-gemm"]["cases"][key]["wave_reference"] = {
            "config_id": f"custom-wave-{idx}",
            "ctas": count,
            "full_wave_capacity": 96,
            "resident_ctas_per_sm": 3 + idx,
            "resources": {
                "registers_per_thread": 111 + idx,
                "static_smem_bytes": 12345 + idx * 100,
            },
        }
    artifact = diag.build_geometry_artifact(
        fx["root"],
        fx["official"],
        fx["official_sha"],
        custom_inputs,
        fx["release_inputs"],
        fx["checkout"],
        fx["diagnose"],
    )
    assert artifact["resident_wave"]["v03-gb10-wave-exact"]["resources"] == {
        "registers_per_thread": 112,
        "static_smem_bytes": 12445,
    }

    freeze_view = {
        "revision": REVISION,
        "profiles": fx["checkout"]["profiles"],
        "predictions": {"sha256": fx["official_sha"]},
    }
    sources = fx["checkout"]["diagnostic_sources_sha256"]

    # Mutating any single WaveReference field in artifact must be rejected.
    for mutate in (
        lambda w: w.__setitem__("config_id", "wrong-cfg"),
        lambda w: w.__setitem__("resident_ctas_per_sm", 99),
        lambda w: w["resources"].__setitem__("registers_per_thread", 1),
        lambda w: w["resources"].__setitem__("static_smem_bytes", 1),
        lambda w: w.__setitem__("extra", 0),
        lambda w: w["resources"].__setitem__("extra", 0),
        lambda w: w.__setitem__("resident_ctas_per_sm", True),
        lambda w: w.__setitem__("full_wave_capacity", 96.0),
    ):
        tampered = deepcopy(artifact)
        mutate(tampered["resident_wave"]["v03-gb10-wave-exact"])
        with pytest.raises(ValueError):
            verify_geometry(
                tampered,
                freeze_view,
                custom_inputs,
                fx["release_inputs"],
                fx["official"],
                sources,
            )

    # Legacy 2-key stub and flat 6-key WaveReference must both be rejected.
    for bad_wave in (
        {"ctas": 96, "full_wave_capacity": 96},
        {
            "config_id": "flat",
            "ctas": 96,
            "full_wave_capacity": 96,
            "resident_ctas_per_sm": 2,
            "registers_per_thread": 64,
            "static_smem_bytes": 49152,
        },
    ):
        bad_inputs = deepcopy(custom_inputs)
        bad_inputs["aot"]["cohorts"]["gb10-gemm"]["cases"]["v03-gb10-wave-exact"][
            "wave_reference"
        ] = bad_wave
        bad_artifact = deepcopy(artifact)
        bad_artifact["resident_wave"]["v03-gb10-wave-exact"] = bad_wave
        with pytest.raises(ValueError, match="exact five registered keys"):
            verify_geometry(
                bad_artifact,
                freeze_view,
                bad_inputs,
                fx["release_inputs"],
                fx["official"],
                sources,
            )


@pytest.mark.parametrize("bad_reason", ["", "   ", "\t\n", None, 123, ["err"]])
def test_official_failed_rejects_blank_or_non_string_reason(bad_reason):
    with pytest.raises(ValueError, match="non-empty string reason"):
        official_ir_unavailable({"status": "failed", "stage": "capture_aot", "reason": bad_reason})


def test_official_ok_rejects_whitespace_unsupported_reason_and_uncomputable_misclassification(
    tmp_path,
):
    fx = _build_fixture(tmp_path)

    def blank_unsupported(ir_text: str, profile_text: str, l2_state: str = "cold"):
        parsed = json.loads(ir_text)
        if parsed["tag"] == "smem":
            return {"l2_state": l2_state, "status": "unsupported", "reason": "   \t"}
        return fx["diagnose"](ir_text, profile_text, l2_state)

    with pytest.raises(ValueError, match="non-empty reason"):
        diag.build_geometry_artifact(
            fx["root"],
            fx["official"],
            fx["official_sha"],
            fx["inputs"],
            fx["release_inputs"],
            fx["checkout"],
            blank_unsupported,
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
    freeze_view = {
        "revision": REVISION,
        "profiles": fx["checkout"]["profiles"],
        "predictions": {"sha256": fx["official_sha"]},
    }
    sources = fx["checkout"]["diagnostic_sources_sha256"]

    # Whitespace-only unsupported reason rejected even after rehash.
    blank_row = deepcopy(artifact)
    blank_row["rows"]["attention"]["attn-case-1"]["core_unsupported"]["warm"] = {
        "w1": {"status": "unsupported", "reason": "   "},
        "w2": {"status": "unsupported", "reason": "   "},
    }
    blank_row["result_sha256"] = sha256(canonical_ir(blank_row["rows"]))
    with pytest.raises(ValueError, match="unavailable geometry reason"):
        verify_geometry(
            blank_row, freeze_view, fx["inputs"], fx["release_inputs"], fx["official"], sources
        )

    # Official ok with unsupported using fixed UNCOMPUTABLE_REASON rejected even after rehash.
    misclassified = deepcopy(artifact)
    misclassified["rows"]["attention"]["attn-case-1"]["core_unsupported"]["warm"] = {
        "w1": {"status": "unsupported", "reason": UNCOMPUTABLE_REASON},
        "w2": {"status": "unsupported", "reason": UNCOMPUTABLE_REASON},
    }
    misclassified["result_sha256"] = sha256(canonical_ir(misclassified["rows"]))
    with pytest.raises(ValueError, match="must be classified as uncomputable"):
        verify_geometry(
            misclassified,
            freeze_view,
            fx["inputs"],
            fx["release_inputs"],
            fx["official"],
            sources,
        )


def test_geometry_canonical_bytes_roundtrip_and_strict_rejection():
    import tempfile

    with tempfile.TemporaryDirectory(prefix="v03-geom-canon-") as temp:
        base = Path(temp)
        fx = _build_fixture(base)
        artifact = diag.build_geometry_artifact(
            fx["root"],
            fx["official"],
            fx["official_sha"],
            fx["inputs"],
            fx["release_inputs"],
            fx["checkout"],
            fx["diagnose"],
        )
        out_path = fx["root"] / GEOMETRY_ARTIFACT_NAME
        diag.write_geometry_artifact(out_path, artifact)

        raw = out_path.read_bytes()
        expected_canonical = (
            json.dumps(artifact, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
                "ascii"
            )
            + b"\n"
        )
        assert raw == expected_canonical
        assert raw.endswith(b"\n") and not raw.endswith(b"\n\n")
        assert out_path.stat().st_mode & 0o777 == 0o444

        # Canonical reader accepts exact bytes.
        assert read_geometry_artifact(fx["root"], GEOMETRY_ARTIFACT_NAME, sha256(raw)) == artifact

        # Official archive reader enforces canonical bytes when canonical=True.
        canon_official = canonical_json(fx["official"])
        (fx["root"] / "v03-predictions.json").write_bytes(canon_official)
        assert (
            diag.read_official_archive(
                fx["root"], "v03-predictions.json", sha256(canon_official), canonical=True
            )
            == fx["official"]
        )
        with pytest.raises(ValueError, match="not canonical"):
            diag.read_official_archive(
                fx["root"], "official.json", fx["official_sha"], canonical=True
            )

        # Parent symlink is rejected by write_geometry_artifact.
        symlink_dir = base / "symlink_dir"
        os.symlink(fx["root"], symlink_dir)
        with pytest.raises(ValueError, match="missing or reached through a link"):
            diag.write_geometry_artifact(symlink_dir / "other.json", artifact)

        # Dangling symlink destination is refused without overwrite.
        dangling = fx["root"] / "dangling.json"
        os.symlink(base / "nonexistent", dangling)
        with pytest.raises(FileExistsError):
            diag.write_geometry_artifact(dangling, artifact)

        # Non-canonical encodings must be rejected by both read_geometry_artifact and
        # verify_geometry_before_release even when SHA-256 matches.
        non_canonical_variants = [
            ("missing_lf", expected_canonical[:-1]),
            ("double_lf", expected_canonical + b"\n"),
            ("indented", (json.dumps(artifact, indent=2, sort_keys=True) + "\n").encode("ascii")),
            ("spaces", (json.dumps(artifact, sort_keys=True) + "\n").encode("ascii")),
            ("utf8_bom", b"\xef\xbb\xbf" + expected_canonical),
            ("utf16", expected_canonical.decode("ascii").encode("utf-16")),
            ("duplicate_key", b'{"a":1,"a":1}\n'),
            ("non_finite", b'{"a":NaN}\n'),
        ]
        for label, bad_raw in non_canonical_variants:
            name = f"bad-{label}.json"
            (fx["root"] / name).write_bytes(bad_raw)
            digest = sha256(bad_raw)
            with pytest.raises(ValueError):
                read_geometry_artifact(fx["root"], name, digest)
            freeze = {
                "revision": REVISION,
                "profiles": fx["checkout"]["profiles"],
                "predictions": {"path": "official.json", "sha256": fx["official_sha"]},
                "near_l2": {"path": name, "sha256": digest},
            }
            with pytest.raises(ValueError):
                verify_geometry_before_release(
                    fx["root"],
                    freeze,
                    fx["inputs"],
                    fx["release_inputs"],
                    fx["official"],
                    fx["checkout"]["diagnostic_sources_sha256"],
                )


def _sample_identity(wheel_sha="7" * 64):
    return {
        "revision": REVISION,
        "tag_object": TAG_OBJECT,
        "build": {
            "commit": REVISION,
            "dirty": False,
            "result_class": "formal",
            "wheel_sha256": wheel_sha,
        },
        "profiles": deepcopy(v03_approvals.PROFILES),
        "registrations": {
            name: {"commit": "a" * 40, "path": path, "sha256": "6" * 64}
            for name, path in v03_approvals.REGISTRATION_PATHS.items()
        },
    }


def _seed_forecast_run(
    root, out_dir, identity, auth_ref, forecast_deployment_sha, official_payload
):
    """Create a complete valid forecast run inside a provisioned VerifiedRoot."""
    forecast_marker = v03_approvals.reserve_marker(
        root, "forecast", identity, forecast_deployment_sha, auth_ref
    )
    official_raw = canonical_json(official_payload)
    for name, raw in (
        (OFFICIAL_PREDICTIONS_NAME, official_raw),
        ("v03-sensitivity.json", canonical_json({"role": "sensitivity"})),
        ("v03-ldmatrix-control.json", canonical_json({"role": "control"})),
        ("v03-prediction-toolchain-receipt.json", canonical_json({"status": "observed"})),
    ):
        (out_dir / name).write_bytes(raw)
    v03_approvals.publish_index(root, "forecast", forecast_marker)
    return v03_approvals.read_run(root, "forecast"), sha256(official_raw)


def _minimal_geometry_payload(identity, official_sha):
    return {
        "inputs": {
            "revision": identity["revision"],
            "profile_sha256": identity["profiles"]["gb10"]["sha256"],
            "official_predictions_sha256": official_sha,
        }
    }


def test_geometry_forecast_authorization_and_identity_binding_lifecycle():
    import tempfile

    with tempfile.TemporaryDirectory(prefix="v03-geom-bind-") as temp:
        out_dir = Path(temp) / "output"
        out_dir.mkdir()
        root_id_sha = v03_approvals.provision_root(str(out_dir), "public_output")
        root = v03_approvals.open_root(
            {"path": str(out_dir), "root_id_sha256": root_id_sha}, "public_output"
        )
        try:
            identity = _sample_identity()
            auth_ref = {
                "commit": "1" * 40,
                "path": "validation/v03-approvals/prediction.json",
                "sha256": "2" * 64,
            }
            forecast_dep = "3" * 64
            geometry_dep = "4" * 64
            prediction_auth = {"deployments": {"forecast": forecast_dep, "geometry": geometry_dep}}

            forecast_run, official_sha = _seed_forecast_run(
                root, out_dir, identity, auth_ref, forecast_dep, {"role": "official"}
            )
            artifact = _minimal_geometry_payload(identity, official_sha)

            # 1. Creation (distinct deployments, shared auth & identity) succeeds.
            marker = reserve_geometry_marker(
                root,
                identity,
                geometry_dep,
                auth_ref,
                forecast_run,
                prediction_authorization=prediction_auth,
            )
            # 2. Canonical artifact publication + completion index publication succeeds.
            diag.publish_geometry_artifact(root, artifact)
            index_ref = publish_geometry_index(
                root, marker, prediction_authorization=prediction_auth
            )
            # 3. Completed run reading succeeds and returns verified artifact.
            geom_run, read_forecast, read_artifact = read_geometry_run(
                root,
                expected_sha256=index_ref["sha256"],
                authorization=auth_ref,
                identity=identity,
                geometry_deployment_sha256=geometry_dep,
                prediction_authorization=prediction_auth,
            )
            assert (
                geom_run.index["authorization"] == read_forecast.index["authorization"] == auth_ref
            )
            assert geom_run.index["identity"] == read_forecast.index["identity"] == identity
            assert geom_run.index["deployment_sha256"] == geometry_dep
            assert read_forecast.index["deployment_sha256"] == forecast_dep
            assert read_artifact == artifact
        finally:
            root.close()


@pytest.mark.parametrize(
    ("mismatch", "expected_error"),
    [
        ("auth_commit", "share the exact prediction authorization reference"),
        ("auth_sha", "share the exact prediction authorization reference"),
        ("identity", "share the exact identity"),
        ("same_deployment", "distinct deployments"),
        ("swapped_deployments", "differs from the prediction authorization"),
    ],
)
def test_decisions_19_geometry_forecast_mismatch_rejected_at_create_publish_and_read(
    mismatch, expected_error
):
    import tempfile

    with tempfile.TemporaryDirectory(prefix="v03-geom-d19-") as temp:
        out_dir = Path(temp) / "output"
        out_dir.mkdir()
        root_id_sha = v03_approvals.provision_root(str(out_dir), "public_output")
        root = v03_approvals.open_root(
            {"path": str(out_dir), "root_id_sha256": root_id_sha}, "public_output"
        )
        try:
            forecast_identity = _sample_identity(wheel_sha="7" * 64)
            forecast_auth = {
                "commit": "1" * 40,
                "path": "validation/v03-approvals/prediction.json",
                "sha256": "2" * 64,
            }
            forecast_dep = "3" * 64
            geometry_dep = "4" * 64
            prediction_auth = {"deployments": {"forecast": forecast_dep, "geometry": geometry_dep}}
            forecast_run, official_sha = _seed_forecast_run(
                root,
                out_dir,
                forecast_identity,
                forecast_auth,
                forecast_dep,
                {"role": "official"},
            )

            geom_identity = deepcopy(forecast_identity)
            geom_auth = deepcopy(forecast_auth)
            geom_dep = geometry_dep
            if mismatch == "auth_commit":
                geom_auth["commit"] = "9" * 40
            elif mismatch == "auth_sha":
                geom_auth["sha256"] = "9" * 64
            elif mismatch == "identity":
                geom_identity["build"]["wheel_sha256"] = "8" * 64
            elif mismatch == "same_deployment":
                geom_dep = forecast_dep
            elif mismatch == "swapped_deployments":
                prediction_auth = {
                    "deployments": {"forecast": geometry_dep, "geometry": forecast_dep}
                }

            # A. Rejected at marker creation.
            with pytest.raises(v03_approvals.AuthorityError, match=expected_error):
                reserve_geometry_marker(
                    root,
                    geom_identity,
                    geom_dep,
                    geom_auth,
                    forecast_run,
                    prediction_authorization=prediction_auth,
                )

            # B. Bypass creation by writing hand-crafted valid canonical marker + geometry bytes:
            # publish_geometry_index MUST still reject before publishing v03-geometry-run.json.
            marker_name = v03_approvals.marker_name("geometry", geom_auth["sha256"])
            hand_marker = {
                "status": "started",
                "stage": "geometry",
                "timestamp_utc": "2026-12-03T10:00:00.000000+00:00",
                "identity": geom_identity,
                "deployment_sha256": geom_dep,
                "authorization": geom_auth,
                "forecast_run": forecast_run.reference,
            }
            marker_raw = canonical_json(hand_marker)
            (out_dir / marker_name).write_bytes(marker_raw)
            artifact_raw = canonical_json(_minimal_geometry_payload(geom_identity, official_sha))
            (out_dir / GEOMETRY_ARTIFACT_NAME).write_bytes(artifact_raw)
            marker_ref = {"path": marker_name, "sha256": sha256(marker_raw)}

            with pytest.raises(v03_approvals.AuthorityError, match=expected_error):
                publish_geometry_index(root, marker_ref, prediction_authorization=prediction_auth)
            assert not (out_dir / "v03-geometry-run.json").exists()

            # C. Bypass publication too by writing a hand-crafted valid canonical completion index:
            # read_geometry_run MUST still reject!
            artifacts = sorted(
                [
                    {"path": marker_name, "sha256": sha256(marker_raw)},
                    {"path": GEOMETRY_ARTIFACT_NAME, "sha256": sha256(artifact_raw)},
                ],
                key=lambda item: item["path"],
            )
            hand_index = {
                "status": "complete",
                "stage": "geometry",
                "timestamp_utc": "2026-12-03T10:05:00.000000+00:00",
                "identity": geom_identity,
                "authorization": geom_auth,
                "deployment_sha256": geom_dep,
                "artifacts": artifacts,
            }
            (out_dir / "v03-geometry-run.json").write_bytes(canonical_json(hand_index))

            with pytest.raises(v03_approvals.AuthorityError, match=expected_error):
                read_geometry_run(root, prediction_authorization=prediction_auth)
        finally:
            root.close()


def test_publish_and_read_geometry_reject_noncanonical_or_mismatched_official_sha():
    import tempfile

    with tempfile.TemporaryDirectory(prefix="v03-geom-art-") as temp:
        out_dir = Path(temp) / "output"
        out_dir.mkdir()
        root_id_sha = v03_approvals.provision_root(str(out_dir), "public_output")
        root = v03_approvals.open_root(
            {"path": str(out_dir), "root_id_sha256": root_id_sha}, "public_output"
        )
        try:
            identity = _sample_identity()
            auth_ref = {
                "commit": "1" * 40,
                "path": "validation/v03-approvals/prediction.json",
                "sha256": "2" * 64,
            }
            forecast_dep = "3" * 64
            geometry_dep = "4" * 64
            forecast_run, official_sha = _seed_forecast_run(
                root, out_dir, identity, auth_ref, forecast_dep, {"role": "official"}
            )
            marker = reserve_geometry_marker(root, identity, geometry_dep, auth_ref, forecast_run)

            # 1. Non-canonical geometry artifact rejected at publish.
            artifact = _minimal_geometry_payload(identity, official_sha)
            non_canon = (json.dumps(artifact, indent=2, sort_keys=True) + "\n").encode("ascii")
            (out_dir / GEOMETRY_ARTIFACT_NAME).write_bytes(non_canon)
            with pytest.raises(v03_approvals.AuthorityError, match="not canonical"):
                publish_geometry_index(root, marker)

            # 2. Mismatched official_predictions_sha256 rejected at publish and read.
            wrong_art = _minimal_geometry_payload(identity, "0" * 64)
            wrong_raw = canonical_json(wrong_art)
            (out_dir / GEOMETRY_ARTIFACT_NAME).write_bytes(wrong_raw)
            with pytest.raises(ValueError, match="official_predictions_sha256 differs"):
                publish_geometry_index(root, marker)

            # Bypass publish and write valid index pointing to wrong_raw -> read_geometry_run rejects.
            marker_raw = (out_dir / marker["path"]).read_bytes()
            hand_index = {
                "status": "complete",
                "stage": "geometry",
                "timestamp_utc": "2026-12-03T10:05:00.000000+00:00",
                "identity": identity,
                "authorization": auth_ref,
                "deployment_sha256": geometry_dep,
                "artifacts": sorted(
                    [
                        {"path": marker["path"], "sha256": sha256(marker_raw)},
                        {"path": GEOMETRY_ARTIFACT_NAME, "sha256": sha256(wrong_raw)},
                    ],
                    key=lambda item: item["path"],
                ),
            }
            (out_dir / "v03-geometry-run.json").write_bytes(canonical_json(hand_index))
            with pytest.raises(ValueError, match="official_predictions_sha256 differs"):
                read_geometry_run(root)
        finally:
            root.close()

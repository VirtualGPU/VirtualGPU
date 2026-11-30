"""Repository unit tests for the independent v0.3 fit checker file entry point."""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

from tests.test_v03_fit_checker import make_rows, official_numpy_fit
from validation import v03_check_fit as entry
from validation import v03_fit_checker as checker


def _write_canonical(path: Path, obj: dict) -> str:
    raw = checker.canonical_json_bytes(obj)
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _make_stage_fixtures(tmp_path: Path):
    gemm_s1 = make_rows(24, "gemm", 601, with_target=False)
    attn_s1 = make_rows(24, "attention", 602, with_target=False)
    ref_matrices = {"gemm": copy.deepcopy(gemm_s1), "attention": copy.deepcopy(attn_s1)}

    matrix_obj = {"families": {"gemm": gemm_s1, "attention": attn_s1}}
    inv_obj = {
        "families": {
            fam: [
                {
                    "source": r["source"],
                    "case_id": r["case_id"],
                    "config_id": r["config_id"],
                    "cache": r["cache"],
                    "report_sha256": hashlib.sha256(f"{fam}:{idx}".encode()).hexdigest(),
                }
                for idx, r in enumerate(rows)
            ]
            for fam, rows in (("gemm", gemm_s1), ("attention", attn_s1))
        }
    }

    matrix_path = tmp_path / "matrix.json"
    inv_path = tmp_path / "inventory.json"
    matrix_sha = _write_canonical(matrix_path, matrix_obj)
    inv_sha = _write_canonical(inv_path, inv_obj)

    regs = {
        "scope": {"path": "validation/v03-training-profile-amendment.md", "sha256": "a" * 64},
        "execution": {"path": "validation/v03-training-execution-amendment.md", "sha256": "b" * 64},
    }
    auth1_path = tmp_path / "auth-stage1.json"
    auth1_sha = _write_canonical(
        auth1_path,
        {
            "stage": "stage1",
            "matrix_sha256": matrix_sha,
            "inventory_sha256": inv_sha,
            "registrations": regs,
        },
    )
    auth2_path = tmp_path / "auth-stage2.json"
    auth2_sha = _write_canonical(
        auth2_path,
        {
            "stage": "stage2",
            "matrix_sha256": matrix_sha,
            "inventory_sha256": inv_sha,
            "registrations": regs,
        },
    )

    fits_payload = {}
    for fam, s1_rows in (("gemm", gemm_s1), ("attention", attn_s1)):
        targets = [checker.compute_target(r["measured_ns"], r["tile"]) for r in s1_rows]
        s2_rows = entry.attach_stage2_targets(s1_rows, targets)
        fits_payload[fam] = {"target": targets, "parameters": official_numpy_fit(s2_rows)}

    bundle_path = tmp_path / "fit-bundle.json"
    bundle_sha = _write_canonical(
        bundle_path,
        {
            "matrix_sha256": matrix_sha,
            "inventory_sha256": inv_sha,
            "fits": fits_payload,
        },
    )

    return {
        "ref_matrices": ref_matrices,
        "matrix_path": matrix_path,
        "matrix_sha": matrix_sha,
        "inv_path": inv_path,
        "inv_sha": inv_sha,
        "auth1_path": auth1_path,
        "auth1_sha": auth1_sha,
        "auth2_path": auth2_path,
        "auth2_sha": auth2_sha,
        "bundle_path": bundle_path,
        "bundle_sha": bundle_sha,
    }


def test_entry_point_stdlib_only_no_solver_or_numpy_imports():
    tree = ast.parse(Path(entry.__file__).read_text(encoding="utf-8"))
    forbidden = {"numpy", "neusight", "v03_historical_fit", "v03_fit_historical", "v03_historical_features", "attention_baseline"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                assert root in sys.stdlib_module_names
        elif isinstance(node, ast.ImportFrom) and node.module:
            parts = set(node.module.split("."))
            assert not (parts & forbidden)
            for alias in node.names:
                assert alias.name not in forbidden
            if node.module != "validation":
                assert node.module.split(".")[0] in sys.stdlib_module_names


def test_strict_json_reader_canonical_duplicates_nan_sha_and_symlinks(tmp_path: Path):
    good = tmp_path / "good.json"
    good_sha = _write_canonical(good, {"a": 1, "b": [0.0, -0.0]})
    obj, sha, _ = entry.read_strict_json_file(good, expected_sha256=good_sha)
    assert obj == {"a": 1, "b": [0.0, -0.0]} and sha == good_sha

    # Non-canonical formatting (extra spaces / unsorted keys / missing LF)
    noncanon = tmp_path / "noncanon.json"
    noncanon.write_text('{"b": 1, "a": 2}\n', encoding="utf-8")
    with pytest.raises(entry.CheckError, match="Non-canonical"):
        entry.read_strict_json_file(noncanon)

    no_lf = tmp_path / "nolf.json"
    no_lf.write_text('{"a":1}', encoding="utf-8")
    with pytest.raises(entry.CheckError, match="Non-canonical"):
        entry.read_strict_json_file(no_lf)

    # Duplicate keys
    dup = tmp_path / "dup.json"
    dup.write_text('{"a":1,"a":2}\n', encoding="utf-8")
    with pytest.raises(entry.CheckError, match="Duplicate JSON key"):
        entry.read_strict_json_file(dup)

    # Non-standard NaN / Infinity
    for token in ("NaN", "Infinity", "-Infinity"):
        bad_nf = tmp_path / f"bad_{token}.json"
        bad_nf.write_text(f'{{"x":{token}}}\n', encoding="utf-8")
        with pytest.raises(entry.CheckError, match="Non-standard JSON constant"):
            entry.read_strict_json_file(bad_nf)

    # SHA mismatch
    with pytest.raises(entry.CheckError, match="SHA-256 mismatch"):
        entry.read_strict_json_file(good, expected_sha256="0" * 64)

    # Symlink to file and symlinked parent directory
    sym = tmp_path / "link.json"
    sym.symlink_to(good)
    with pytest.raises(entry.CheckError, match="symlink"):
        entry.read_strict_json_file(sym)

    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    inner = real_dir / "inner.json"
    _write_canonical(inner, {"ok": True})
    sym_dir = tmp_path / "sym_dir"
    sym_dir.symlink_to(real_dir)
    with pytest.raises(entry.CheckError, match="Rejected directory component"):
        entry.read_strict_json_file(sym_dir / "inner.json")

    # Directory instead of regular file
    with pytest.raises(entry.CheckError, match="not a regular file"):
        entry.read_strict_json_file(real_dir)


def test_stage1_and_stage2_end_to_end_and_receipt_binding(tmp_path: Path):
    fx = _make_stage_fixtures(tmp_path)
    out1 = tmp_path / "receipt-stage1.json"
    res1 = entry.verify_stage1(
        matrix_path=fx["matrix_path"],
        matrix_sha256=fx["matrix_sha"],
        inventory_path=fx["inv_path"],
        inventory_sha256=fx["inv_sha"],
        authorization_path=fx["auth1_path"],
        authorization_sha256=fx["auth1_sha"],
        reference_matrices=fx["ref_matrices"],
        output_path=out1,
    )
    assert out1.exists()
    r1 = json.loads(out1.read_text(encoding="utf-8"))
    assert r1["status"] == "PASS"
    assert r1["owner_approved"] is False
    assert r1["stage"] == "stage1"
    assert r1["epsilon"] == "0.000001" and r1["penalty"] == "1.0"
    assert r1["inputs"]["matrix_sha256"] == fx["matrix_sha"]
    assert entry.is_sha256_hex(r1["checker_sha256"]) and entry.is_sha256_hex(r1["entry_sha256"])
    assert res1["receipt_sha256"] == hashlib.sha256(out1.read_bytes()).hexdigest()

    out2 = tmp_path / "receipt-stage2.json"
    res2 = entry.verify_stage2(
        matrix_path=fx["matrix_path"],
        matrix_sha256=fx["matrix_sha"],
        inventory_path=fx["inv_path"],
        inventory_sha256=fx["inv_sha"],
        fit_bundle_path=fx["bundle_path"],
        fit_bundle_sha256=fx["bundle_sha"],
        authorization_path=fx["auth2_path"],
        authorization_sha256=fx["auth2_sha"],
        reference_matrices=fx["ref_matrices"],
        output_path=out2,
    )
    assert out2.exists()
    r2 = json.loads(out2.read_text(encoding="utf-8"))
    assert r2["status"] == "PASS"
    assert r2["owner_approved"] is False
    assert r2["inputs"]["fit_bundle_sha256"] == fx["bundle_sha"]
    assert r2["families"]["gemm"]["class_b"]["pass"] is True
    assert r2["families"]["attention"]["class_b"]["pass"] is True
    assert res2["receipt_sha256"] == hashlib.sha256(out2.read_bytes()).hexdigest()


def test_failures_never_write_pass_receipt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    fx = _make_stage_fixtures(tmp_path)

    # 1. Misaligned row inventory
    inv_bad = json.loads(fx["inv_path"].read_text(encoding="utf-8"))
    inv_bad["families"]["gemm"][0], inv_bad["families"]["gemm"][1] = (
        inv_bad["families"]["gemm"][1],
        inv_bad["families"]["gemm"][0],
    )
    inv_bad_path = tmp_path / "inv-bad.json"
    inv_bad_sha = _write_canonical(inv_bad_path, inv_bad)
    auth_bad_inv = json.loads(fx["auth1_path"].read_text(encoding="utf-8"))
    auth_bad_inv["inventory_sha256"] = inv_bad_sha
    auth_bad_inv_path = tmp_path / "auth-bad-inv.json"
    auth_bad_inv_sha = _write_canonical(auth_bad_inv_path, auth_bad_inv)
    out_inv = tmp_path / "out-inv.json"
    with pytest.raises(entry.CheckError):
        entry.verify_stage1(
            matrix_path=fx["matrix_path"],
            matrix_sha256=fx["matrix_sha"],
            inventory_path=inv_bad_path,
            inventory_sha256=inv_bad_sha,
            authorization_path=auth_bad_inv_path,
            authorization_sha256=auth_bad_inv_sha,
            reference_matrices=fx["ref_matrices"],
            output_path=out_inv,
        )
    assert not out_inv.exists()

    # 2. Unexpected target in Stage 1
    m_ext = json.loads(fx["matrix_path"].read_text(encoding="utf-8"))
    m_ext["families"]["gemm"][0]["target"] = 0.0
    m_ext_path = tmp_path / "m-ext-t.json"
    m_ext_sha = _write_canonical(m_ext_path, m_ext)
    auth_ext = json.loads(fx["auth1_path"].read_text(encoding="utf-8"))
    auth_ext["matrix_sha256"] = m_ext_sha
    auth_ext_path = tmp_path / "auth-ext.json"
    auth_ext_sha = _write_canonical(auth_ext_path, auth_ext)
    out_ext = tmp_path / "out-ext.json"
    with pytest.raises(entry.CheckError):
        entry.verify_stage1(
            matrix_path=m_ext_path,
            matrix_sha256=m_ext_sha,
            inventory_path=fx["inv_path"],
            inventory_sha256=fx["inv_sha"],
            authorization_path=auth_ext_path,
            authorization_sha256=auth_ext_sha,
            reference_matrices=fx["ref_matrices"],
            output_path=out_ext,
        )
    assert not out_ext.exists()

    # 3. Missing target in Stage 2
    b_miss = json.loads(fx["bundle_path"].read_text(encoding="utf-8"))
    b_miss["fits"]["gemm"]["target"] = b_miss["fits"]["gemm"]["target"][:-1]
    b_miss_path = tmp_path / "b-miss.json"
    b_miss_sha = _write_canonical(b_miss_path, b_miss)
    out_miss = tmp_path / "out-miss.json"
    with pytest.raises(entry.CheckError, match="target length"):
        entry.verify_stage2(
            matrix_path=fx["matrix_path"],
            matrix_sha256=fx["matrix_sha"],
            inventory_path=fx["inv_path"],
            inventory_sha256=fx["inv_sha"],
            fit_bundle_path=b_miss_path,
            fit_bundle_sha256=b_miss_sha,
            authorization_path=fx["auth2_path"],
            authorization_sha256=fx["auth2_sha"],
            reference_matrices=fx["ref_matrices"],
            output_path=out_miss,
        )
    assert not out_miss.exists()

    # 4. Negative launch_ns rejected at entry point (even if both cand and ref have it)
    ref_neg = copy.deepcopy(fx["ref_matrices"])
    ref_neg["gemm"][0]["tile"]["launch_ns"] = -1.0
    m_neg = {"families": ref_neg}
    m_neg_path = tmp_path / "m-neg.json"
    m_neg_sha = _write_canonical(m_neg_path, m_neg)
    auth_neg = json.loads(fx["auth1_path"].read_text(encoding="utf-8"))
    auth_neg["matrix_sha256"] = m_neg_sha
    auth_neg_path = tmp_path / "auth-neg.json"
    auth_neg_sha = _write_canonical(auth_neg_path, auth_neg)
    out_neg = tmp_path / "out-neg.json"
    with pytest.raises(entry.CheckError, match="launch_ns"):
        entry.verify_stage1(
            matrix_path=m_neg_path,
            matrix_sha256=m_neg_sha,
            inventory_path=fx["inv_path"],
            inventory_sha256=fx["inv_sha"],
            authorization_path=auth_neg_path,
            authorization_sha256=auth_neg_sha,
            reference_matrices=copy.deepcopy(ref_neg),
            output_path=out_neg,
        )
    assert not out_neg.exists()

    # 5. Wrong stage authorization
    out_stage = tmp_path / "out-stage.json"
    with pytest.raises(entry.CheckError, match="authorization.stage"):
        entry.verify_stage1(
            matrix_path=fx["matrix_path"],
            matrix_sha256=fx["matrix_sha"],
            inventory_path=fx["inv_path"],
            inventory_sha256=fx["inv_sha"],
            authorization_path=fx["auth2_path"],
            authorization_sha256=fx["auth2_sha"],
            reference_matrices=fx["ref_matrices"],
            output_path=out_stage,
        )
    assert not out_stage.exists()

    # 6. Existing output rejected
    existing = tmp_path / "existing.json"
    existing.write_text("occupied\n", encoding="utf-8")
    with pytest.raises(entry.CheckError, match="already exists"):
        entry.publish_receipt_once(existing, {"status": "PASS"})
    assert existing.read_text(encoding="utf-8") == "occupied\n"

    # 7. Write failure (os.link error) leaves no destination and cleans partial temp file
    out_fail = tmp_path / "out-fail.json"
    def broken_link(_src, _dst):
        raise OSError("simulated link failure")
    monkeypatch.setattr(os, "link", broken_link)
    with pytest.raises(entry.CheckError, match="Failed to publish receipt"):
        entry.publish_receipt_once(out_fail, {"status": "PASS"})
    assert not out_fail.exists()
    assert not list(tmp_path.glob(".out-fail.json.*.partial"))

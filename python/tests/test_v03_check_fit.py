"""Repository unit tests for v0.3 fit checker strict file I/O and receipt primitives."""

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


def test_entry_point_stdlib_only_no_solver_or_numpy_imports():
    tree = ast.parse(Path(entry.__file__).read_text(encoding="utf-8"))
    forbidden = {
        "numpy",
        "neusight",
        "v03_historical_fit",
        "v03_fit_historical",
        "v03_historical_features",
        "attention_baseline",
        "v03_artifacts",
        "v03_plan",
        "v03_approvals",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in sys.stdlib_module_names
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not (set(node.module.split(".")) & forbidden)
            for alias in node.names:
                assert alias.name not in forbidden
            if node.module != "validation":
                assert node.module.split(".")[0] in sys.stdlib_module_names
        elif isinstance(node, ast.ExceptHandler):
            assert node.type is not None
            exc_text = ast.unparse(node.type)
            assert "Exception" not in exc_text and "BaseException" not in exc_text


def test_strict_json_reader_canonical_duplicates_nan_sha_symlinks_dotdot_and_bool_flag(tmp_path: Path):
    good = tmp_path / "good.json"
    good_sha = _write_canonical(good, {"a": 1, "b": [0.0, -0.0]})
    obj, sha, _ = entry.read_strict_json_file(good, role="matrix", expected_sha256=good_sha)
    assert obj == {"a": 1, "b": [0.0, -0.0]} and sha == good_sha

    # B3: require_canonical must be strict bool
    for bad_flag in (1, 0, None, "true", []):
        with pytest.raises(entry.CheckError, match="require_canonical must be bool"):
            entry.read_strict_json_file(good, role="matrix", require_canonical=bad_flag)  # type: ignore[arg-type]

    # B3: reject '..', '.', empty segments, trailing slash, NUL
    sub = tmp_path / "sub"
    sub.mkdir()
    with pytest.raises(entry.CheckError, match="Non-canonical path"):
        entry.read_strict_json_file(sub / ".." / "good.json", role="matrix")
    with pytest.raises(entry.CheckError, match="Invalid file path"):
        entry.read_strict_json_file(Path(f"{tmp_path}/bad\0.json"), role="matrix")

    class _RawPath(Path):
        def __fspath__(self) -> str:
            return f"{tmp_path}//good.json"

    with pytest.raises(entry.CheckError, match="Non-canonical path"):
        entry.read_strict_json_file(_RawPath(str(good)), role="matrix")

    noncanon = tmp_path / "noncanon.json"
    noncanon.write_text('{"b": 1, "a": 2}\n', encoding="utf-8")
    with pytest.raises(entry.CheckError, match="non-canonical") as ei:
        entry.read_strict_json_file(noncanon, role="matrix")
    assert str(tmp_path) not in str(ei.value)

    no_lf = tmp_path / "nolf.json"
    no_lf.write_text('{"a":1}', encoding="utf-8")
    with pytest.raises(entry.CheckError, match="non-canonical"):
        entry.read_strict_json_file(no_lf, role="matrix")

    dup = tmp_path / "dup.json"
    dup.write_text('{"a":1,"a":2}\n', encoding="utf-8")
    with pytest.raises(entry.CheckError, match="Duplicate JSON key"):
        entry.read_strict_json_file(dup, role="matrix")

    for token in ("NaN", "Infinity", "-Infinity"):
        bad_nf = tmp_path / f"bad_{token}.json"
        bad_nf.write_text(f'{{"x":{token}}}\n', encoding="utf-8")
        with pytest.raises(entry.CheckError, match="Non-standard JSON constant"):
            entry.read_strict_json_file(bad_nf, role="matrix")

    with pytest.raises(entry.CheckError, match="SHA-256 mismatch") as ei_sha:
        entry.read_strict_json_file(good, role="matrix", expected_sha256="0" * 64)
    assert str(tmp_path) not in str(ei_sha.value)

    sym = tmp_path / "link.json"
    sym.symlink_to(good)
    with pytest.raises(entry.CheckError, match="symlink"):
        entry.read_strict_json_file(sym, role="matrix")

    real_dir = tmp_path / "real_dir"
    (real_dir / "nested").mkdir(parents=True)
    inner = real_dir / "nested" / "inner.json"
    _write_canonical(inner, {"ok": True})
    sym_dir = tmp_path / "sym_dir"
    sym_dir.symlink_to(real_dir)
    with pytest.raises(entry.CheckError, match="symlink"):
        entry.read_strict_json_file(sym_dir / "nested" / "inner.json", role="matrix")

    with pytest.raises(entry.CheckError, match="not a regular file"):
        entry.read_strict_json_file(real_dir, role="matrix")


@pytest.mark.parametrize("require_canonical", [True, False])
def test_strict_json_rejects_overflow_floats_huge_ints_constants_and_duplicates_both_modes(
    tmp_path: Path, require_canonical: bool
):
    bad_cases = [
        ("pos_overflow", '{"secret_val":1e999}\n', "Non-finite JSON float", "1e999"),
        ("neg_overflow", '{"secret_val":-1e999}\n', "Non-finite JSON float", "1e999"),
        ("nested_pos_overflow", '{"a":[{"secret_val":1e999}]}\n', "Non-finite JSON float", "secret_val"),
        ("nested_neg_overflow", '{"a":[{"secret_val":-1e999}]}\n', "Non-finite JSON float", "secret_val"),
        ("nan_const", '{"secret_val":NaN}\n', "Non-standard JSON constant", "secret_val"),
        ("pos_inf_const", '{"secret_val":Infinity}\n', "Non-standard JSON constant", "secret_val"),
        ("neg_inf_const", '{"secret_val":-Infinity}\n', "Non-standard JSON constant", "secret_val"),
        ("duplicate_key", '{"secret_key_token":1,"secret_key_token":2}\n', "Duplicate JSON key", "secret_key_token"),
        ("huge_int_5000_digits", '{"secret_big":' + ("9" * 5000) + "}\n", "invalid JSON numeric value", "99999999"),
    ]
    for name, payload, pattern, secret_fragment in bad_cases:
        p = tmp_path / f"{name}_{require_canonical}.json"
        p.write_text(payload, encoding="utf-8")
        with pytest.raises(entry.CheckError, match=pattern) as ei:
            entry.read_strict_json_file(p, role="matrix", require_canonical=require_canonical)
        msg = str(ei.value)
        assert str(tmp_path) not in msg
        assert secret_fragment not in msg

    normal_obj = {
        "ints": [0, -42, 30, 2**62],
        "floats": [0.0, -0.0, 3.141592653589793, -1e308, 1e308, 5e-324, -5e-324],
    }
    p_ok = tmp_path / f"normal_{require_canonical}.json"
    if require_canonical:
        sha_ok = _write_canonical(p_ok, normal_obj)
    else:
        raw_pretty = (json.dumps(normal_obj, indent=2, allow_nan=False) + "\n").encode("utf-8")
        p_ok.write_bytes(raw_pretty)
        sha_ok = hashlib.sha256(raw_pretty).hexdigest()

    loaded, actual_sha, _ = entry.read_strict_json_file(
        p_ok, role="matrix", expected_sha256=sha_ok, require_canonical=require_canonical
    )
    assert actual_sha == sha_ok
    assert loaded["ints"] == normal_obj["ints"]
    assert [type(v) for v in loaded["ints"]] == [int, int, int, int]
    assert [checker.float_bits(v) for v in loaded["floats"]] == [
        checker.float_bits(v) for v in normal_obj["floats"]
    ]


@pytest.mark.parametrize("require_canonical", [True, False])
def test_strict_json_rejects_deep_nesting_lists_and_objects(
    tmp_path: Path, require_canonical: bool
):
    deep_cases = [
        ("open_list_100k", b"[" * 100000, None),
        ("open_dict_100k", b'{"secret_k":' * 100000, "secret_k"),
        ("closed_list_10k", b"[" * 10000 + b"0" + b"]" * 10000 + b"\n", None),
        ("closed_dict_10k", b'{"secret_k":' * 10000 + b"0" + b"}" * 10000 + b"\n", "secret_k"),
    ]
    for name, payload, secret in deep_cases:
        p = tmp_path / f"{name}_{require_canonical}.json"
        p.write_bytes(payload)
        with pytest.raises(entry.CheckError, match="JSON nesting depth exceeded") as ei:
            entry.read_strict_json_file(p, role="matrix", require_canonical=require_canonical)
        msg = str(ei.value)
        assert str(tmp_path) not in msg
        if secret is not None:
            assert secret not in msg


def test_strict_json_rejects_parseable_deep_nesting_during_canonical_verification(tmp_path: Path):
    p_list = tmp_path / "deep_list_1200.json"
    p_list.write_bytes(b"[" * 1200 + b"0" + b"]" * 1200 + b"\n")
    loaded, _, _ = entry.read_strict_json_file(p_list, role="matrix", require_canonical=False)
    assert isinstance(loaded, list)
    with pytest.raises(entry.CheckError, match="JSON nesting depth exceeded") as ei:
        entry.read_strict_json_file(p_list, role="matrix", require_canonical=True)
    assert str(tmp_path) not in str(ei.value)

    p_dict = tmp_path / "deep_dict_1200.json"
    p_dict.write_bytes(b'{"secret_k":' * 1200 + b"0" + b"}" * 1200 + b"\n")
    with pytest.raises(entry.CheckError, match="JSON nesting depth exceeded") as ei_d:
        entry.read_strict_json_file(p_dict, role="matrix", require_canonical=True)
    assert str(tmp_path) not in str(ei_d.value)
    assert "secret_k" not in str(ei_d.value)


def test_b4_standalone_validate_entry_rows_and_signed_zero_launch_ns(tmp_path: Path):
    # Standalone validate_entry_rows must reject unknown family/source, missing tile/launch_ns, bad types
    assert entry.validate_entry_rows([], family="unknown", label="x")
    assert entry.validate_entry_rows([{"source": "bogus", "device": "gb10", "original_split": "holdout", "sample_count": 30, "tile": {}}], family="gemm", label="x")
    assert entry.validate_entry_rows([{"source": 123, "device": "gb10", "original_split": "holdout", "sample_count": 30, "tile": {"launch_ns": 0.0}}], family="gemm", label="x")
    assert entry.validate_entry_rows([{"source": "gb10-v02-gemm", "device": "rtx4070", "original_split": "holdout", "sample_count": 30, "tile": {"launch_ns": 0.0}}], family="gemm", label="x")
    assert entry.validate_entry_rows([{"source": "gb10-v02-gemm", "device": "gb10", "original_split": "development", "sample_count": 30, "tile": {"launch_ns": 0.0}}], family="gemm", label="x")
    assert entry.validate_entry_rows([{"source": "gb10-v02-gemm", "device": "gb10", "original_split": "holdout", "sample_count": True, "tile": {"launch_ns": 0.0}}], family="gemm", label="x")
    assert entry.validate_entry_rows([{"source": "gb10-v02-gemm", "device": "gb10", "original_split": "holdout", "sample_count": 30}], family="gemm", label="x")
    assert entry.validate_entry_rows([{"source": "gb10-v02-gemm", "device": "gb10", "original_split": "holdout", "sample_count": 30, "tile": {}}], family="gemm", label="x")
    assert entry.validate_entry_rows([{"source": "gb10-v02-gemm", "device": "gb10", "original_split": "holdout", "sample_count": 30, "tile": {"launch_ns": -1e-9}}], family="gemm", label="x")

    # Both +0.0 and -0.0 satisfy launch_ns >= 0.0 in validate_entry_rows
    for zero_val in (0.0, -0.0):
        row = {
            "source": "gb10-v02-gemm",
            "device": "gb10",
            "original_split": "holdout",
            "sample_count": 30,
            "tile": {"launch_ns": zero_val},
        }
        assert entry.validate_entry_rows([row], family="gemm", label="x") == []

    # Class A still distinguishes -0.0 vs +0.0 bitwise (valid comparison -> FAIL receipt)
    gemm_pos = make_rows(16, "gemm", 615, with_target=False)
    attn_pos = make_rows(16, "attention", 616, with_target=False)
    gemm_pos[0]["tile"]["launch_ns"] = 0.0
    gemm_neg = copy.deepcopy(gemm_pos)
    gemm_neg[0]["tile"]["launch_ns"] = -0.0
    out_sz = tmp_path / "signed-zero-launch.json"
    ok, _, rec = entry.evaluate_and_publish_stage1(
        cand_matrices={"gemm": gemm_neg, "attention": attn_pos},
        ref_matrices={"gemm": gemm_pos, "attention": copy.deepcopy(attn_pos)},
        bound_inputs={"matrix_sha256": "a" * 64, "inventory_sha256": "b" * 64},
        output_path=out_sz,
    )
    assert ok is False and rec["status"] == "FAIL" and out_sz.exists()
    assert rec["families"]["gemm"]["class_a"]["pass"] is False


def test_b1_invalid_inputs_never_write_receipt(tmp_path: Path):
    gemm_s1 = make_rows(24, "gemm", 611, with_target=False)
    attn_s1 = make_rows(24, "attention", 612, with_target=False)
    ref_s1 = {"gemm": copy.deepcopy(gemm_s1), "attention": copy.deepcopy(attn_s1)}
    bound1 = {"matrix_sha256": "a" * 64, "inventory_sha256": "b" * 64}
    bound2 = {"matrix_sha256": "a" * 64, "inventory_sha256": "b" * 64, "fit_bundle_sha256": "c" * 64}

    t_g = [checker.compute_target(r["measured_ns"], r["tile"]) for r in gemm_s1]
    t_a = [checker.compute_target(r["measured_ns"], r["tile"]) for r in attn_s1]
    p_g = official_numpy_fit(entry.attach_stage2_targets(gemm_s1, t_g))
    p_a = official_numpy_fit(entry.attach_stage2_targets(attn_s1, t_a))

    # Non-dict / None arguments -> CheckError, no AttributeError/KeyError/TypeError, no receipt
    out_none = tmp_path / "out-none.json"
    with pytest.raises(entry.CheckError):
        entry.evaluate_and_publish_stage1(
            cand_matrices=None, ref_matrices=ref_s1, bound_inputs=bound1, output_path=out_none
        )
    assert not out_none.exists()

    # Invalid bound_inputs (extra key, private path string, non-hex) -> CheckError, no receipt
    for bad_bound in (
        {"matrix_sha256": "not-a-sha", "inventory_sha256": "b" * 64},
        {"matrix_sha256": "a" * 64, "inventory_sha256": "b" * 64, "extra": "/secret/path"},
        {"matrix_sha256": "A" * 64, "inventory_sha256": "b" * 64},
        None,
    ):
        out_b = tmp_path / "out-bad-bound.json"
        with pytest.raises(entry.CheckError):
            entry.evaluate_and_publish_stage1(
                cand_matrices={"gemm": gemm_s1, "attention": attn_s1},
                ref_matrices=ref_s1,
                bound_inputs=bad_bound,
                output_path=out_b,
            )
        assert not out_b.exists()

    # Invalid cand_parameters structure (non-dict, missing key, scale<=0, 10**400) -> CheckError, NO receipt
    bad_param_variants = [
        {"gemm": "NOT_A_DICT", "attention": p_a},
        {"gemm": {}, "attention": p_a},
        {"gemm": {**copy.deepcopy(p_g), "scale": [0.0] + p_g["scale"][1:]}, "attention": p_a},
        {"gemm": {**copy.deepcopy(p_g), "intercept": 10**400}, "attention": p_a},
    ]
    for idx, bad_params in enumerate(bad_param_variants):
        out_p = tmp_path / f"out-bad-param-{idx}.json"
        with pytest.raises(entry.CheckError):
            entry.evaluate_and_publish_stage2(
                cand_stage1_matrices={"gemm": gemm_s1, "attention": attn_s1},
                ref_stage1_matrices=ref_s1,
                cand_targets={"gemm": t_g, "attention": t_a},
                cand_parameters=bad_params,
                bound_inputs=bound2,
                output_path=out_p,
            )
        assert not out_p.exists()

    # Constant feature column in reference rows -> solve_reference_decimal ValueError converted to CheckError, NO receipt
    const_gemm = copy.deepcopy(gemm_s1)
    for r in const_gemm:
        r["tile"]["values"][11] = 4.0
    t_gc = [checker.compute_target(r["measured_ns"], r["tile"]) for r in const_gemm]
    out_const = tmp_path / "out-const.json"
    with pytest.raises(entry.CheckError, match="reference solver"):
        entry.evaluate_and_publish_stage2(
            cand_stage1_matrices={"gemm": const_gemm, "attention": attn_s1},
            ref_stage1_matrices={"gemm": copy.deepcopy(const_gemm), "attention": copy.deepcopy(attn_s1)},
            cand_targets={"gemm": t_gc, "attention": t_a},
            cand_parameters={"gemm": p_g, "attention": p_a},
            bound_inputs=bound2,
            output_path=out_const,
        )
    assert not out_const.exists()

    # Negative launch_ns & sample_count != 30 -> CheckError, NO receipt
    bad_launch = copy.deepcopy(gemm_s1)
    bad_launch[0]["tile"]["launch_ns"] = -0.5
    out_neg = tmp_path / "out-neg.json"
    with pytest.raises(entry.CheckError, match="launch_ns"):
        entry.evaluate_and_publish_stage1(
            cand_matrices={"gemm": bad_launch, "attention": attn_s1},
            ref_matrices={"gemm": copy.deepcopy(bad_launch), "attention": copy.deepcopy(attn_s1)},
            bound_inputs=bound1,
            output_path=out_neg,
        )
    assert not out_neg.exists()

    bad_sc = copy.deepcopy(gemm_s1)
    bad_sc[0]["sample_count"] = 29
    out_sc = tmp_path / "out-sc.json"
    with pytest.raises(entry.CheckError, match="sample_count"):
        entry.evaluate_and_publish_stage1(
            cand_matrices={"gemm": bad_sc, "attention": attn_s1},
            ref_matrices={"gemm": copy.deepcopy(bad_sc), "attention": copy.deepcopy(attn_s1)},
            bound_inputs=bound1,
            output_path=out_sc,
        )
    assert not out_sc.exists()


def test_stage1_and_stage2_pass_and_fail_receipts(tmp_path: Path):
    gemm_s1 = make_rows(24, "gemm", 621, with_target=False)
    attn_s1 = make_rows(24, "attention", 622, with_target=False)
    ref_s1 = {"gemm": copy.deepcopy(gemm_s1), "attention": copy.deepcopy(attn_s1)}
    bound1 = {"matrix_sha256": "a" * 64, "inventory_sha256": "b" * 64}

    out1_pass = tmp_path / "s1-pass.json"
    ok1, sha1, rec1 = entry.evaluate_and_publish_stage1(
        cand_matrices={"gemm": gemm_s1, "attention": attn_s1},
        ref_matrices=ref_s1,
        bound_inputs=bound1,
        output_path=out1_pass,
    )
    assert ok1 is True and rec1["status"] == "PASS"
    assert "owner_approved" not in rec1
    assert sha1 == hashlib.sha256(out1_pass.read_bytes()).hexdigest()

    cand_diff = copy.deepcopy(gemm_s1)
    cand_diff[0]["tile"]["values"][0] += 1.0
    out1_fail = tmp_path / "s1-fail.json"
    ok1_f, _, rec1_f = entry.evaluate_and_publish_stage1(
        cand_matrices={"gemm": cand_diff, "attention": attn_s1},
        ref_matrices=ref_s1,
        bound_inputs=bound1,
        output_path=out1_fail,
    )
    assert ok1_f is False and rec1_f["status"] == "FAIL"
    assert out1_fail.exists() and "owner_approved" not in rec1_f
    assert rec1_f["families"]["gemm"]["class_a"]["pass"] is False

    cand_targets = {}
    cand_params = {}
    for fam, s1_rows in (("gemm", gemm_s1), ("attention", attn_s1)):
        t_arr = [checker.compute_target(r["measured_ns"], r["tile"]) for r in s1_rows]
        cand_targets[fam] = t_arr
        s2_rows = entry.attach_stage2_targets(s1_rows, t_arr)
        cand_params[fam] = official_numpy_fit(s2_rows)
    assert "target" not in gemm_s1[0]

    bound2 = {"matrix_sha256": "a" * 64, "inventory_sha256": "b" * 64, "fit_bundle_sha256": "c" * 64}
    out2_pass = tmp_path / "s2-pass.json"
    ok2, sha2, rec2 = entry.evaluate_and_publish_stage2(
        cand_stage1_matrices={"gemm": gemm_s1, "attention": attn_s1},
        ref_stage1_matrices=ref_s1,
        cand_targets=cand_targets,
        cand_parameters=cand_params,
        bound_inputs=bound2,
        output_path=out2_pass,
    )
    assert ok2 is True and rec2["status"] == "PASS" and "owner_approved" not in rec2
    assert sha2 == hashlib.sha256(out2_pass.read_bytes()).hexdigest()

    # Valid structure + numerical mismatch -> writes FAIL receipt with computable metrics
    bad_params = copy.deepcopy(cand_params)
    bad_params["gemm"]["intercept"] += 1e-3
    out2_fail = tmp_path / "s2-fail.json"
    ok2_f, _, rec2_f = entry.evaluate_and_publish_stage2(
        cand_stage1_matrices={"gemm": gemm_s1, "attention": attn_s1},
        ref_stage1_matrices=ref_s1,
        cand_targets=cand_targets,
        cand_parameters=bad_params,
        bound_inputs=bound2,
        output_path=out2_fail,
    )
    assert ok2_f is False and rec2_f["status"] == "FAIL" and out2_fail.exists()
    assert "B_c_intercept" in rec2_f["families"]["gemm"]["class_b"]["failed_checks"]
    assert rec2_f["families"]["gemm"]["class_b"]["metrics_a_to_e"] is not None
    assert "owner_approved" not in json.loads(out2_fail.read_text(encoding="utf-8"))


def test_b2_publish_receipt_safe_dir_fd_symlinks_replacement_and_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # Normal nested ancestor directory succeeds
    real_parent = tmp_path / "real_parent"
    sub = real_parent / "sub"
    sub.mkdir(parents=True)
    ok_dest = sub / "ok-receipt.json"
    digest, _ = entry.publish_receipt_once(ok_dest, {"status": "PASS"})
    assert ok_dest.exists() and digest == hashlib.sha256(ok_dest.read_bytes()).hexdigest()

    # Ancestor symlink rejected (no file created inside real_parent/sub)
    sym_anc = tmp_path / "sym_anc"
    sym_anc.symlink_to(real_parent)
    with pytest.raises(entry.CheckError, match="symlink") as ei_sym:
        entry.publish_receipt_once(sym_anc / "sub" / "via-symlink.json", {"status": "PASS"})
    assert not (sub / "via-symlink.json").exists()
    assert str(tmp_path) not in str(ei_sym.value)

    # '..' and NUL rejected
    with pytest.raises(entry.CheckError, match="Non-canonical path"):
        entry.publish_receipt_once(sub / ".." / "escape.json", {"status": "PASS"})
    assert not (real_parent / "escape.json").exists()
    with pytest.raises(entry.CheckError, match="Invalid file path"):
        entry.publish_receipt_once(Path(f"{sub}/bad\0.json"), {"status": "PASS"})

    # Existing destination rejected without overwrite
    existing = sub / "existing.json"
    existing.write_text("occupied\n", encoding="utf-8")
    with pytest.raises(entry.CheckError, match="already exists"):
        entry.publish_receipt_once(existing, {"status": "PASS"})
    assert existing.read_text(encoding="utf-8") == "occupied\n"

    # owner_approved forbidden
    with pytest.raises(entry.CheckError, match="owner_approved"):
        entry.publish_receipt_once(sub / "no-owner.json", {"status": "PASS", "owner_approved": False})

    # os.link failure does not leak raw exception text/path and leaves no destination
    out_link_fail = sub / "link-fail.json"

    def broken_link(*_args, **_kwargs):
        raise OSError(f"secret_internal_error_at_{tmp_path}")

    with monkeypatch.context() as mp:
        mp.setattr(os, "link", broken_link)
        with pytest.raises(entry.CheckError, match="failed during link") as ei_link:
            entry.publish_receipt_once(out_link_fail, {"status": "PASS"})
    assert not out_link_fail.exists()
    assert str(tmp_path) not in str(ei_link.value)
    assert "secret_internal_error" not in str(ei_link.value)

    # os.fsync failure on temp file does not leak path and leaves no destination
    out_fsync_fail = sub / "fsync-fail.json"

    def broken_fsync(_fd):
        raise OSError(f"secret_fsync_error_at_{tmp_path}")

    with monkeypatch.context() as mp:
        mp.setattr(os, "fsync", broken_fsync)
        with pytest.raises(entry.CheckError, match="failed during temporary file sync") as ei_fs:
            entry.publish_receipt_once(out_fsync_fail, {"status": "PASS"})
    assert not out_fsync_fail.exists()
    assert str(tmp_path) not in str(ei_fs.value)
    assert "secret_fsync_error" not in str(ei_fs.value)

    # Parent directory replaced during publication is detected by post-publish dir identity recheck
    swap_dir = tmp_path / "swap_dir"
    swap_dir.mkdir()
    backup_dir = tmp_path / "swap_dir_old"
    orig_fsync = os.fsync
    fsync_calls = {"n": 0}

    def replacing_fsync(fd):
        orig_fsync(fd)
        fsync_calls["n"] += 1
        if fsync_calls["n"] == 2:  # right after dir fsync, swap parent directory
            os.rename(swap_dir, backup_dir)
            os.mkdir(swap_dir)

    with monkeypatch.context() as mp:
        mp.setattr(os, "fsync", replacing_fsync)
        with pytest.raises(entry.CheckError, match="replaced during publication"):
            entry.publish_receipt_once(swap_dir / "replaced.json", {"status": "PASS"})
    assert not (swap_dir / "replaced.json").exists()

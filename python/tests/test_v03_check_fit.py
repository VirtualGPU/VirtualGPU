"""Parametrized synthetic and temporary-repository tests for SCHEMAS-v10 checker Part 1 (r4).

Covers all SCHEMAS-v10 §§1, 2, 4, 5, 6, 8, 10, 12, DECISIONS-11/11A, and DECISIONS-16
A1/A2/B1-B9/N1-N6 requirements, including all 22 counterexamples from review 16.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import inspect
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import textwrap

import pytest

from validation import v03_check_fit as entry
from validation import v03_fit_checker as checker


REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_GIT = "/usr/bin/git"
REAL_GIT_SHA256 = hashlib.sha256(Path(REAL_GIT).read_bytes()).hexdigest()
NO_SYMLINK_PYTHON = os.path.realpath(sys.executable)
NO_SYMLINK_PYTHON_SHA256 = hashlib.sha256(Path(NO_SYMLINK_PYTHON).read_bytes()).hexdigest()


def _probe_no_symlink_python() -> dict[str, object]:
    code = (
        "import json, math, os, platform, sys, sysconfig; "
        "s=sysconfig.get_path('stdlib'); p=sysconfig.get_path('platstdlib'); "
        "r=[]; [r.append(x) for x in (s, p, p+'/lib-dynload') if x not in r]; "
        "maps=sorted({l.split(None, 5)[5].strip() for l in open('/proc/self/maps') "
        "if len(l.split(None, 5))>=6 and l.split(None, 5)[5].strip().startswith('/') "
        "and os.path.basename(l.split(None, 5)[5].strip().split(' ', 1)[0]).startswith('libm.so')}); "
        "print(json.dumps({'roots': r, 'sys_path': list(sys.path), "
        "'version': platform.python_version(), 'libm': maps[0]}))"
    )
    out = subprocess.run(
        [NO_SYMLINK_PYTHON, "-I", "-S", "-B", "-c", code],
        check=True,
        capture_output=True,
        text=True,
        timeout=5.0,
    ).stdout
    data = json.loads(out)
    data["libm_sha256"] = hashlib.sha256(Path(data["libm"]).read_bytes()).hexdigest()
    return data


NO_SYMLINK_PROBE = _probe_no_symlink_python()


def _git(repo: Path, *args: str) -> str:
    env = {
        "PATH": "/usr/bin:/bin",
        "LC_ALL": "C",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
        "GIT_AUTHOR_DATE": "2026-11-30T00:00:00+00:00",
        "GIT_COMMITTER_DATE": "2026-11-30T00:00:00+00:00",
    }
    proc = subprocess.run(
        [REAL_GIT, "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
        env=env,
        timeout=10.0,
    )
    return proc.stdout.strip()


def _write_canonical(path: Path, obj: dict) -> str:
    raw = entry.canonical_json_bytes(obj)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _make_root_dir(path: Path, purpose: str, nonce: str = "a" * 32) -> dict[str, str]:
    path.mkdir(parents=True, exist_ok=True)
    sha = _write_canonical(
        path / entry.ROOT_ID_FILENAME,
        {"schema": entry.ROOT_ID_SCHEMA, "purpose": purpose, "nonce": nonce},
    )
    return {"path": str(path), "root_id_sha256": sha}


def _init_formal_temp_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-b", "main")
    (repo / ".git" / "config").write_bytes(entry.FORMAL_GIT_CONFIG_BYTES)


def _commit_file(repo: Path, rel: str, content: bytes, msg: str, mode: int | None = None) -> str:
    p = repo / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(content)
    if mode is not None:
        os.chmod(p, mode)
    _git(repo, "add", rel)
    _git(repo, "commit", "-m", msg)
    return _git(repo, "rev-parse", "HEAD")


def _pin_local_main(repo: Path, commit: str | None = None) -> str:
    target = commit or _git(repo, "rev-parse", "HEAD")
    _git(repo, "update-ref", entry.LOCAL_MAIN_PIN_REF, target)
    return target


def _make_fake_git(root: Path, name: str, body: str) -> Path:
    p = root / name
    p.write_text(f"#!{NO_SYMLINK_PYTHON}\n{body}\n", encoding="utf-8")
    os.chmod(p, 0o755)
    return p


# ---------------------------------------------------------------------------
# 1. Static isolation & absence of bypass hooks or fake formal entries
# ---------------------------------------------------------------------------

def test_static_isolation_and_no_bypass_hooks():
    src = Path(entry.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden = {
        "numpy",
        "torch",
        "triton",
        "virtualgpu",
        "neusight",
        "baseline",
        "attention_baseline",
        "score",
        "v03_historical_fit",
        "v03_fit_historical",
        "v03_historical_features",
        "v03_historical_inputs",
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
            if node.module == "validation":
                assert [a.name for a in node.names] == ["v03_fit_checker"]
            else:
                assert node.module.split(".")[0] in sys.stdlib_module_names
        elif isinstance(node, ast.ExceptHandler):
            assert node.type is not None
            exc_text = ast.unparse(node.type)
            assert "Exception" not in exc_text and "BaseException" not in exc_text

    assert not hasattr(entry, "evaluate_and_publish_stage1")
    assert not hasattr(entry, "evaluate_and_publish_stage2")
    sig = inspect.signature(entry.bootstrap_checker_context)
    assert set(sig.parameters.keys()) == {"stage", "deployment_path", "default_sys_path"}


# ---------------------------------------------------------------------------
# 2. §1 & §12 Strict UTF-8 / JSON / canonical bytes & raw str path rule (N-4)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("require_canonical", [True, False])
@pytest.mark.parametrize(
    ("case_id", "payload", "pattern"),
    [
        ("utf8_bom", b"\xef\xbb\xbf{\"a\":1}\n", "UTF-8 BOM rejected"),
        ("utf16le_bom", '{"a":1}\n'.encode("utf-16"), "invalid UTF-8"),
        ("utf16be_bom", b"\xfe\xff" + '{"a":1}\n'.encode("utf-16-be"), "invalid UTF-8"),
        ("utf16le_nobom", b'{\x00"\x00a\x00"\x00:\x001\x00}\x00', "invalid JSON syntax"),
        ("utf16be_nobom", '{"a":1}\n'.encode("utf-16-be"), "invalid JSON syntax"),
        ("utf32le_bom", '{"a":1}\n'.encode("utf-32"), "invalid UTF-8"),
        ("utf32be_bom", b"\x00\x00\xfe\xff" + '{"a":1}\n'.encode("utf-32-be"), "invalid UTF-8"),
        ("utf32be_nobom", '{"a":1}\n'.encode("utf-32-be"), "invalid JSON syntax"),
        ("raw_surrogate", b'{"a":"\xed\xa0\x80"}\n', "invalid UTF-8"),
        ("overlong_utf8", b'{"a":"\xc0\xaf"}\n', "invalid UTF-8"),
        ("truncated_utf8", b'{"a":"\xe2\x82"}\n', "invalid UTF-8"),
        ("invalid_utf8", b'{"a":"\xff"}\n', "invalid UTF-8"),
        ("dup_key", b'{"secret_k":1,"secret_k":2}\n', "Duplicate JSON key rejected"),
        ("nan", b'{"secret_k":NaN}\n', "Non-standard JSON constant rejected"),
        ("pos_inf", b'{"secret_k":Infinity}\n', "Non-standard JSON constant rejected"),
        ("neg_inf", b'{"secret_k":-Infinity}\n', "Non-standard JSON constant rejected"),
        ("pos_overflow", b'{"secret_k":1e999}\n', "Non-finite JSON float rejected"),
        ("neg_overflow", b'{"secret_k":-1e999}\n', "Non-finite JSON float rejected"),
        ("huge_int", b'{"secret_k":' + (b"9" * 5000) + b"}\n", "invalid JSON numeric value"),
        ("deep_list", b"[" * 10000 + b"0" + b"]" * 10000 + b"\n", "JSON nesting depth exceeded"),
        ("deep_obj", b'{"secret_k":' * 10000 + b"0" + b"}" * 10000 + b"\n", "JSON nesting depth exceeded"),
    ],
)
def test_strict_json_counterexamples(
    tmp_path: Path, require_canonical: bool, case_id: str, payload: bytes, pattern: str
):
    p = tmp_path / f"{case_id}_{require_canonical}.json"
    p.write_bytes(payload)
    with pytest.raises(entry.CheckError, match=pattern) as ei:
        entry.read_strict_json_file(str(p), role="matrix", require_canonical=require_canonical)
    msg = str(ei.value)
    assert str(tmp_path) not in msg
    assert "secret_k" not in msg


def test_strict_json_valid_and_raw_str_path_only(tmp_path: Path):
    obj_in = {
        "emoji": "\U0001f600",
        "accent": "\u00e9",
        "ints": [0, -7, 30, 2**62],
        "floats": [0.0, -0.0, 1.5, -1e308, 5e-324],
    }
    p_ok = tmp_path / "ok.json"
    sha_ok = _write_canonical(p_ok, obj_in)
    assert b"\\u00e9" in p_ok.read_bytes()

    loaded, actual_sha, _ = entry.read_strict_json_file(
        str(p_ok), role="matrix", expected_sha256=sha_ok, require_canonical=True
    )
    assert actual_sha == sha_ok
    assert [type(v) for v in loaded["ints"]] == [int, int, int, int]
    assert [checker.float_bits(v) for v in loaded["floats"]] == [
        checker.float_bits(v) for v in obj_in["floats"]
    ]

    # N-4: pathlib.Path pre-normalization rejected (raw str required)
    with pytest.raises(entry.CheckError, match="must be a raw str"):
        entry.read_strict_json_file(p_ok, role="matrix")  # type: ignore[arg-type]
    with pytest.raises(entry.CheckError, match="must be a raw str"):
        entry.read_regular_bytes(p_ok, role="matrix")  # type: ignore[arg-type]

    # Parseable deep nesting rejected during canonical verification
    p_1200 = tmp_path / "deep_1200.json"
    p_1200.write_bytes(b"[" * 1200 + b"0" + b"]" * 1200 + b"\n")
    entry.read_strict_json_file(str(p_1200), role="matrix", require_canonical=False)
    with pytest.raises(entry.CheckError, match="JSON nesting depth exceeded"):
        entry.read_strict_json_file(str(p_1200), role="matrix", require_canonical=True)

    # Non-canonical formatting rejected
    p_noncanon = tmp_path / "noncanon.json"
    p_noncanon.write_text('{"b": 1, "a": 2}\n', encoding="utf-8")
    with pytest.raises(entry.CheckError, match="non-canonical JSON bytes"):
        entry.read_strict_json_file(str(p_noncanon), role="matrix", require_canonical=True)

    # require_canonical strict bool
    with pytest.raises(entry.CheckError, match="require_canonical must be bool"):
        entry.read_strict_json_file(str(p_ok), role="matrix", require_canonical=1)  # type: ignore[arg-type]

    # N-5 (DECISIONS-16): valid JSON escaped lone surrogate NOT rejected; raw UTF-8 surrogate IS rejected
    obj_s, _ = entry.parse_strict_json_bytes(b'{"a":"\\ud800"}\n', role="surr", require_canonical=True)
    assert obj_s == {"a": "\ud800"}


def test_utc_decimal_and_ref_path_validators():
    assert entry.is_valid_utc("2026-11-30T12:34:56.000123+00:00")
    for bad_utc in (
        "2026-11-30T12:34:56Z",
        "2026-11-30T23:59:60.000000+00:00",
        "2026-02-30T00:00:00.000000+00:00",
        "2026-11-30T12:34:56.000000+08:00",
    ):
        assert not entry.is_valid_utc(bad_utc)

    for good_dec in ("0", "-0", "0.000001", "1.0", "-1.25E-10"):
        assert entry.is_valid_decimal_str(good_dec)
    for bad_dec in ("+1.0", "1e-5", "NaN", "Infinity", ".5", "1.", 1.0):
        assert not entry.is_valid_decimal_str(bad_dec)

    # B-9 / R3: validate_ref & validate_authorization_ref reject abs and '..' even when expected_path=None
    with pytest.raises(entry.CheckError, match="must not start or end with '/'"):
        entry.validate_ref({"path": "/etc/passwd", "sha256": "a" * 64})
    with pytest.raises(entry.CheckError, match="invalid path component"):
        entry.validate_authorization_ref({"path": "../../secret", "commit": "b" * 40, "sha256": "a" * 64})


# ---------------------------------------------------------------------------
# 3. §1 & §5 & A2 Path grammar, StandardLibrary, checker sys.path
# ---------------------------------------------------------------------------

def test_private_path_valid_dot_and_internal_plus_minus():
    assert entry.validate_private_abs_path("/tmp/.v03-root-id.json") == ("tmp", ".v03-root-id.json")
    assert entry.validate_private_abs_path("/opt/a+b-c/v1.0_x") == ("opt", "a+b-c", "v1.0_x")


@pytest.mark.parametrize(
    ("bad_path", "pattern"),
    [
        ("", "non-empty path string"),
        ("/", "non-canonical absolute path"),
        ("relative/path", "non-canonical absolute path"),
        ("//double/lead", "non-canonical absolute path"),
        ("/trailing/slash/", "non-canonical absolute path"),
        ("/a//b", "invalid path component"),
        ("/a/./b", "invalid path component"),
        ("/a/../b", "invalid path component"),
        ("/a/+leadplus", "must not start with '\\+' or '-'"),
        ("/a/-leadminus", "must not start with '\\+' or '-'"),
        ("/a/has space", "disallowed characters"),
        ("/a/non_ascii_\u00e9", "disallowed characters"),
        ("/a/nul\x00byte", "disallowed characters"),
        ("/a/back\\slash", "disallowed characters"),
    ],
)
def test_private_path_counterexamples(bad_path: str, pattern: str):
    with pytest.raises(entry.CheckError, match=pattern):
        entry.validate_private_abs_path(bad_path)


def test_stdlib_symlink_directory_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    real_base = tmp_path / "real_uv_python"
    (real_base / "lib" / "python3.12" / "lib-dynload").mkdir(parents=True)
    sym_parent = tmp_path / "symlink_uv_dir"
    sym_parent.symlink_to(real_base)

    sym_stdlib = str(sym_parent / "lib" / "python3.12")
    sym_dynload = f"{sym_stdlib}/lib-dynload"
    monkeypatch.setattr(entry, "derive_actual_stdlib_roots", lambda: [sym_stdlib, sym_dynload])

    with pytest.raises(
        entry.CheckError, match="Rejected missing, non-directory, or symlink path component"
    ):
        entry.verify_standard_library({"roots": [sym_stdlib, sym_dynload]})


@pytest.mark.parametrize(
    ("case_id", "pattern"),
    [
        ("duplicate", "duplicate entry rejected"),
        ("reordered", "mismatch with observed interpreter stdlib roots"),
        ("count_mismatch", "mismatch with observed interpreter stdlib roots"),
        ("missing_dir", "Rejected missing, non-directory, or symlink path component"),
        ("leaf_symlink", "Rejected missing, non-directory, or symlink path component"),
        ("site_packages", "site-packages/dist-packages rejected"),
        ("site_packages_child", "site-packages/dist-packages rejected"),
        ("dist_packages", "site-packages/dist-packages rejected"),
        ("dist_packages_child", "site-packages/dist-packages rejected"),
    ],
)
def test_standard_library_counterexamples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case_id: str, pattern: str
):
    d1, d2 = tmp_path / "lib1", tmp_path / "lib2"
    d1.mkdir()
    d2.mkdir()
    sym_leaf = tmp_path / "sym_leaf"
    sym_leaf.symlink_to(d1)
    sp = tmp_path / "site-packages"
    (sp / "child").mkdir(parents=True)
    dp = tmp_path / "dist-packages"
    (dp / "child").mkdir(parents=True)
    cases = {
        "duplicate": ([str(d1), str(d1)], [str(d1), str(d1)]),
        "reordered": ([str(d2), str(d1)], [str(d1), str(d2)]),
        "count_mismatch": ([str(d1)], [str(d1), str(d2)]),
        "missing_dir": ([str(tmp_path / "missing")], [str(tmp_path / "missing")]),
        "leaf_symlink": ([str(sym_leaf)], [str(sym_leaf)]),
        "site_packages": ([str(sp)], [str(sp)]),
        "site_packages_child": ([str(sp / "child")], [str(sp / "child")]),
        "dist_packages": ([str(dp)], [str(dp)]),
        "dist_packages_child": ([str(dp / "child")], [str(dp / "child")]),
    }
    declared, observed = cases[case_id]
    monkeypatch.setattr(entry, "derive_actual_stdlib_roots", lambda: list(observed))
    with pytest.raises(entry.CheckError, match=pattern):
        entry.verify_standard_library({"roots": declared})


def test_checker_import_paths_a2_rule_and_counterexamples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """DECISIONS-16 A2, DECISIONS-17A & DECISIONS-17B-1 full import_paths and checker sys.path."""
    d_repo = tmp_path / "repo"
    d_std = tmp_path / "std"
    d_np = tmp_path / "numpy_root"
    d_fw = tmp_path / "fw_root"
    for d in (d_repo, d_std, d_np, d_fw):
        d.mkdir()
    absent_zip = tmp_path / "python312.zip"

    default_sp = [str(absent_zip), str(d_std)]
    # Both relative orders of the two wheel roots are accepted (checkout MUST be last)
    full_np_fw = [*default_sp, str(d_np), str(d_fw), str(d_repo)]
    full_fw_np = [*default_sp, str(d_fw), str(d_np), str(d_repo)]
    expected_checker = [*default_sp, str(d_repo)]

    monkeypatch.setattr(sys, "path", list(expected_checker))
    assert (
        entry.verify_checker_import_paths(
            full_np_fw,
            checkout=str(d_repo),
            default_sys_path=default_sp,
            numpy_root=str(d_np),
            formal_wheel_root=str(d_fw),
        )
        == expected_checker
    )
    assert (
        entry.verify_checker_import_paths(
            full_fw_np,
            checkout=str(d_repo),
            default_sys_path=default_sp,
            numpy_root=str(d_np),
            formal_wheel_root=str(d_fw),
        )
        == expected_checker
    )

    # DECISIONS-17B-1 counterexample 1: wheel root inserted BETWEEN default items
    # (even though removing both wheel roots would equal actual sys.path!)
    bad_between_defaults = [str(absent_zip), str(d_np), str(d_std), str(d_fw), str(d_repo)]
    with pytest.raises(entry.CheckError, match="default interpreter sys.path items must appear contiguously first"):
        entry.verify_checker_import_paths(
            bad_between_defaults,
            checkout=str(d_repo),
            default_sys_path=default_sp,
            numpy_root=str(d_np),
            formal_wheel_root=str(d_fw),
        )

    # DECISIONS-17B-1 counterexample 2: checkout placed BEFORE wheel roots
    # (even though removing both wheel roots would equal actual sys.path!)
    bad_checkout_before_wheels = [*default_sp, str(d_repo), str(d_np), str(d_fw)]
    with pytest.raises(entry.CheckError, match="must appear immediately after default sys.path and before checkout"):
        entry.verify_checker_import_paths(
            bad_checkout_before_wheels,
            checkout=str(d_repo),
            default_sys_path=default_sp,
            numpy_root=str(d_np),
            formal_wheel_root=str(d_fw),
        )

    # DECISIONS-17A: checkout prepended to front of actual sys.path -> rejected
    monkeypatch.setattr(sys, "path", [str(d_repo), *default_sp])
    with pytest.raises(entry.CheckError, match="actual sys.path disagrees"):
        entry.verify_checker_import_paths(
            full_np_fw,
            checkout=str(d_repo),
            default_sys_path=default_sp,
            numpy_root=str(d_np),
            formal_wheel_root=str(d_fw),
        )

    # DECISIONS-17A: duplicate checkout in actual sys.path -> rejected
    monkeypatch.setattr(sys, "path", [*default_sp, str(d_repo), str(d_repo)])
    with pytest.raises(entry.CheckError, match="actual sys.path disagrees"):
        entry.verify_checker_import_paths(
            full_np_fw,
            checkout=str(d_repo),
            default_sys_path=default_sp,
            numpy_root=str(d_np),
            formal_wheel_root=str(d_fw),
        )

    monkeypatch.setattr(sys, "path", list(expected_checker))
    # Duplicates in declared import_paths rejected
    with pytest.raises(entry.CheckError, match="duplicate entry rejected"):
        entry.verify_checker_import_paths(
            full_np_fw + [str(d_std)],
            checkout=str(d_repo),
            default_sys_path=default_sp,
            numpy_root=str(d_np),
            formal_wheel_root=str(d_fw),
        )

    # site-packages rejected (B5)
    sp = tmp_path / "site-packages"
    sp.mkdir()
    with pytest.raises(entry.CheckError, match="site-packages/dist-packages rejected"):
        entry.verify_checker_import_paths(
            [*default_sp, str(sp), str(d_np), str(d_fw), str(d_repo)],
            checkout=str(d_repo),
            default_sys_path=default_sp,
            numpy_root=str(d_np),
            formal_wheel_root=str(d_fw),
        )

    # Existing pythonXY.zip rejected
    absent_zip.write_bytes(b"zip")
    with pytest.raises(entry.CheckError, match="pythonXY.zip entry must not exist"):
        entry.verify_checker_import_paths(
            full_np_fw,
            checkout=str(d_repo),
            default_sys_path=default_sp,
            numpy_root=str(d_np),
            formal_wheel_root=str(d_fw),
        )


# ---------------------------------------------------------------------------
# 4. §5 & §12 VerifiedDirectory, RootId, publish residues, FIFO & FD leaks
# ---------------------------------------------------------------------------

def test_verified_directory_root_id_validation(tmp_path: Path):
    pub_path = tmp_path / "pub_root_check"
    pub_id = _make_root_dir(pub_path, "public_output", nonce="0" * 32)
    with entry.VerifiedDirectory(
        pub_id["path"], expected_purpose="public_output", expected_root_id_sha256=pub_id["root_id_sha256"]
    ) as vdir:
        sha, raw = entry.publish_canonical_json_once(vdir, "ok.json", {"a": 1})
        assert (pub_path / "ok.json").read_bytes() == raw and sha == hashlib.sha256(raw).hexdigest()
        with pytest.raises(entry.CheckError, match="destination already exists"):
            entry.publish_canonical_json_once(vdir, "ok.json", {"a": 2})

    with pytest.raises(entry.CheckError, match="purpose mismatch"):
        entry.VerifiedDirectory(
            pub_id["path"], expected_purpose="private_evidence", expected_root_id_sha256=pub_id["root_id_sha256"]
        )
    with pytest.raises(entry.CheckError, match="SHA-256 mismatch"):
        entry.VerifiedDirectory(
            pub_id["path"], expected_purpose="public_output", expected_root_id_sha256="f" * 64
        )


def test_publish_prelink_failure_cleans_temp_without_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pub_path = tmp_path / "pub_prelink"
    pub_id = _make_root_dir(pub_path, "public_output", nonce="1" * 32)
    with entry.VerifiedDirectory(
        pub_id["path"], expected_purpose="public_output", expected_root_id_sha256=pub_id["root_id_sha256"]
    ) as vdir:
        monkeypatch.setattr(os, "fsync", lambda _fd: (_ for _ in ()).throw(OSError("prelink_fsync_err")))
        with pytest.raises(entry.CheckError, match="publication failed during temporary file sync"):
            entry.publish_canonical_json_once(vdir, "prelink.json", {"x": 1})
    assert not (pub_path / "prelink.json").exists()
    assert not list(pub_path.glob(".prelink.json.*.partial"))


def test_publish_postlink_unlink_failure_preserves_target_and_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pub_path = tmp_path / "pub_post_unlink"
    pub_id = _make_root_dir(pub_path, "public_output", nonce="2" * 32)
    with entry.VerifiedDirectory(
        pub_id["path"], expected_purpose="public_output", expected_root_id_sha256=pub_id["root_id_sha256"]
    ) as vdir:
        monkeypatch.setattr(os, "unlink", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("unlink_err")))
        with pytest.raises(entry.CheckError, match="temporary file cleanup; target may exist"):
            entry.publish_canonical_json_once(vdir, "post-unlink.json", {"x": 2})
    assert (pub_path / "post-unlink.json").exists()
    assert list(pub_path.glob(".post-unlink.json.*.partial"))


def test_publish_postlink_dir_fsync_failure_preserves_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pub_path = tmp_path / "pub_post_dirfsync"
    pub_id = _make_root_dir(pub_path, "public_output", nonce="3" * 32)
    orig_fsync = os.fsync
    calls = {"n": 0}

    def fail_on_second(fd):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("dir_fsync_err")
        orig_fsync(fd)

    with entry.VerifiedDirectory(
        pub_id["path"], expected_purpose="public_output", expected_root_id_sha256=pub_id["root_id_sha256"]
    ) as vdir:
        monkeypatch.setattr(os, "fsync", fail_on_second)
        with pytest.raises(entry.CheckError, match="directory fsync; target may exist"):
            entry.publish_canonical_json_once(vdir, "post-dirfsync.json", {"x": 3})
    assert (pub_path / "post-dirfsync.json").exists()
    assert not list(pub_path.glob(".post-dirfsync.json.*.partial"))


def test_publish_dir_swap_leaves_target_in_former_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    swap_path, swap_old = tmp_path / "swap_pub", tmp_path / "swap_old"
    swap_id = _make_root_dir(swap_path, "public_output", nonce="4" * 32)
    orig_fsync = os.fsync
    calls = {"n": 0}

    def swap_on_second(fd):
        orig_fsync(fd)
        calls["n"] += 1
        if calls["n"] == 2:
            os.rename(swap_path, swap_old)
            os.mkdir(swap_path)

    with entry.VerifiedDirectory(
        swap_id["path"], expected_purpose="public_output", expected_root_id_sha256=swap_id["root_id_sha256"]
    ) as sdir:
        with monkeypatch.context() as mp:
            mp.setattr(os, "fsync", swap_on_second)
            with pytest.raises(entry.CheckError, match="former directory"):
                entry.publish_canonical_json_once(sdir, "swapped.json", {"x": 4})
    assert not (swap_path / "swapped.json").exists() and (swap_old / "swapped.json").exists()


def test_fifo_root_id_tamper_and_no_fd_leak(tmp_path: Path):
    # FIFO rejected without hang (P1)
    fifo = tmp_path / "p.fifo"
    os.mkfifo(fifo)
    with pytest.raises(entry.CheckError, match="not a regular file"):
        entry.read_regular_bytes(str(fifo), role="fifo")

    # Root-ID tamper before publish (P2)
    pub_path = tmp_path / "pub_tamper"
    pub_id = _make_root_dir(pub_path, "public_output", nonce="5" * 32)
    with entry.VerifiedDirectory(
        pub_id["path"], expected_purpose="public_output", expected_root_id_sha256=pub_id["root_id_sha256"]
    ) as vdir:
        (pub_path / entry.ROOT_ID_FILENAME).write_bytes(b'{"tampered":true}\n')
        with pytest.raises(entry.CheckError, match="SHA-256 mismatch"):
            entry.publish_canonical_json_once(vdir, "after_tamper.json", {"x": 5})
        assert not (pub_path / "after_tamper.json").exists()

    # FD leak check across repeated failures (P3)
    fds_before = len(os.listdir("/proc/self/fd"))
    for _ in range(30):
        with pytest.raises(entry.CheckError, match="not a regular file"):
            entry.read_regular_bytes(str(fifo), role="fifo")
        with pytest.raises(entry.CheckError, match="cannot open regular file without following symlinks"):
            entry.read_strict_json_file(str(tmp_path / "missing.json"), role="m")
        with pytest.raises(entry.CheckError, match="SHA-256 mismatch"):
            entry.VerifiedDirectory(
                pub_id["path"], expected_purpose="public_output", expected_root_id_sha256="0" * 64
            )
    assert len(os.listdir("/proc/self/fd")) == fds_before


# ---------------------------------------------------------------------------
# 5. §8 & B-6 Environment expectation schema, /proc/self/maps '(deleted)', /proc/self/exe
# ---------------------------------------------------------------------------

def test_checker_environment_verification_positive_and_counterexamples(
    monkeypatch: pytest.MonkeyPatch,
):
    good_env = {
        "git": {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256},
        "python": {
            "implementation": "cpython",
            "version": NO_SYMLINK_PROBE["version"],
            "executable_sha256": NO_SYMLINK_PYTHON_SHA256,
        },
        "numpy": {"version": "2.5.5", "wheel_sha256": "2" * 64},
        "libraries": {"libm": NO_SYMLINK_PROBE["libm_sha256"]},
        "openblas_version": "0.3.34.237.2",
        "threads": {"openblas": 1, "omp_num_threads_env": "1"},
    }
    entry.validate_fit_environment_expectation(good_env)

    # Extra key rejected (B7)
    bad_extra = {**good_env, "rogue": 1}
    with pytest.raises(entry.CheckError, match="exact schema"):
        entry.validate_fit_environment_expectation(bad_extra)

    # Missing required top-level key rejected (B7)
    bad_missing = {k: v for k, v in good_env.items() if k != "threads"}
    with pytest.raises(entry.CheckError, match="exact schema"):
        entry.validate_fit_environment_expectation(bad_missing)

    # Positive checker environment check succeeds even when producer thread env vars are unset
    cur_exe = os.path.realpath(sys.executable)
    cur_libm_path = NO_SYMLINK_PROBE["libm"]
    cur_libm_sha = NO_SYMLINK_PROBE["libm_sha256"]
    cur_py_sha = hashlib.sha256(Path(cur_exe).read_bytes()).hexdigest()
    cur_env = copy.deepcopy(good_env)
    cur_env["python"]["version"] = platform.python_version()
    cur_env["python"]["executable_sha256"] = cur_py_sha
    cur_env["libraries"]["libm"] = cur_libm_sha
    cur_dep = {
        "runtime": {
            "interpreter": cur_exe,
            "libraries": {"libm": cur_libm_path},
        }
    }
    monkeypatch.setattr(sys, "executable", cur_exe)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
    res = entry.observe_and_verify_checker_environment(cur_env, cur_dep)
    assert res["architecture"] == "x86_64"
    assert res["libm"]["sha256"] == cur_libm_sha
    assert res["python"]["sha256"] == cur_py_sha

    # Library role mismatch rejected
    bad_dep_role = copy.deepcopy(cur_dep)
    bad_dep_role["runtime"]["libraries"]["libz"] = cur_libm_path
    with pytest.raises(entry.CheckError, match="deployment library role set disagrees"):
        entry.observe_and_verify_checker_environment(cur_env, bad_dep_role)

    # Interpreter path, version, SHA-256, libm SHA-256, and arch mismatches rejected
    bad_dep_exe = copy.deepcopy(cur_dep)
    bad_dep_exe["runtime"]["interpreter"] = "/usr/bin/nonexistent_python_bin"
    with pytest.raises(entry.CheckError, match="running interpreter disagrees with deployment"):
        entry.observe_and_verify_checker_environment(cur_env, bad_dep_exe)

    bad_ver = copy.deepcopy(cur_env)
    bad_ver["python"]["version"] = "3.99.99"
    with pytest.raises(entry.CheckError, match="running version disagrees with expectation"):
        entry.observe_and_verify_checker_environment(bad_ver, cur_dep)

    bad_py_sha = copy.deepcopy(cur_env)
    bad_py_sha["python"]["executable_sha256"] = "0" * 64
    with pytest.raises(entry.CheckError, match="running interpreter SHA-256 mismatch"):
        entry.observe_and_verify_checker_environment(bad_py_sha, cur_dep)

    bad_libm_sha = copy.deepcopy(cur_env)
    bad_libm_sha["libraries"]["libm"] = "0" * 64
    with pytest.raises(entry.CheckError, match="libm SHA-256 mismatch"):
        entry.observe_and_verify_checker_environment(bad_libm_sha, cur_dep)

    with monkeypatch.context() as mp:
        mp.setattr(platform, "machine", lambda: "aarch64")
        with pytest.raises(entry.CheckError, match="architecture must be x86_64"):
            entry.observe_and_verify_checker_environment(cur_env, cur_dep)

    # /proc/self/maps '(deleted)' preserved and NOT stripped (B6)
    deleted_line = (
        "7f0000000000-7f0000001000 r-xp 00000000 08:20 12345 "
        "/usr/lib/x86_64-linux-gnu/libm.so.6 (deleted)\n"
    )
    parsed = entry._parse_proc_maps_libm(deleted_line)
    assert parsed == [("/usr/lib/x86_64-linux-gnu/libm.so.6 (deleted)", 8, 32, 12345)]


# ---------------------------------------------------------------------------
# 6. §10, A1, B-1..B-4, N-1..N-2 GitPin, admission, _CatFileBatch, reader
# ---------------------------------------------------------------------------

def test_git_pin_and_shadow_symlink_rejection(tmp_path: Path):
    assert entry.verify_git_pin({"executable": REAL_GIT, "sha256": REAL_GIT_SHA256}) == REAL_GIT_SHA256
    with pytest.raises(entry.CheckError, match="SHA-256 mismatch"):
        entry.verify_git_pin({"executable": REAL_GIT, "sha256": "0" * 64})
    with pytest.raises(entry.CheckError, match="executable must be /usr/bin/git"):
        entry.verify_git_pin({"executable": "/bin/git", "sha256": REAL_GIT_SHA256})
    with pytest.raises(entry.CheckError, match="empty entry in fixed PATH rejected"):
        entry._resolve_git_in_path(":/usr/bin:/bin")

    # N-1 / B8: earlier shadowing symlink git in PATH is rejected rather than skipped
    shadow_dir = tmp_path / "shadow_bin"
    shadow_dir.mkdir()
    real_evil = tmp_path / "evil_git"
    real_evil.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    os.chmod(real_evil, 0o755)
    (shadow_dir / "git").symlink_to(real_evil)
    with pytest.raises(entry.CheckError, match="symlink git entry in PATH rejected"):
        entry._resolve_git_in_path(f"{shadow_dir}:/usr/bin:/bin")


@pytest.mark.parametrize(
    ("case_id", "pattern"),
    [
        ("extra_lf", "exact required bytes"),
        ("spaces_not_tab", "exact required bytes"),
        ("extensions_section", "exact required bytes"),
        ("legacy_dotted_section", "exact required bytes"),
        ("format0_config_worktree", "config.worktree: forbidden repository feature"),
        ("commondir", "commondir: forbidden repository feature"),
        ("gitdir", "gitdir: forbidden repository feature"),
        ("shallow", "shallow: forbidden repository feature"),
        ("grafts", "grafts: forbidden repository feature"),
        ("alternates", "alternates: forbidden repository feature"),
        ("http_alternates", "http-alternates: forbidden repository feature"),
        ("promisor", "promisor file rejected"),
        ("loose_replace", "refs.replace: forbidden repository feature"),
        ("packed_replace", "refs/replace found in packed-refs"),
        ("head_symlink", "HEAD: cannot open regular file without following symlinks"),
        ("fixed_ref_symlink", "symlink along fixed ref path rejected"),
    ],
)
def test_repository_admission_a1_counterexamples(tmp_path: Path, case_id: str, pattern: str):
    repo = tmp_path / f"admit_{case_id}"
    _init_formal_temp_repo(repo)
    _commit_file(repo, "x.txt", b"x\n", "c1")
    entry.admit_repository(str(repo))

    if case_id == "extra_lf":
        (repo / ".git" / "config").write_bytes(entry.FORMAL_GIT_CONFIG_BYTES + b"\n")
    elif case_id == "spaces_not_tab":
        (repo / ".git" / "config").write_bytes(entry.FORMAL_GIT_CONFIG_BYTES.replace(b"\t", b"    "))
    elif case_id == "extensions_section":
        (repo / ".git" / "config").write_bytes(
            entry.FORMAL_GIT_CONFIG_BYTES + b"[extensions]\n\tworktreeConfig = true\n"
        )
    elif case_id == "legacy_dotted_section":
        (repo / ".git" / "config").write_bytes(
            entry.FORMAL_GIT_CONFIG_BYTES + b"[core.extra]\n\tfoo = bar\n"
        )
    elif case_id == "format0_config_worktree":
        (repo / ".git" / "config.worktree").write_text("[core]\n\tbare = false\n", encoding="utf-8")
    elif case_id == "commondir":
        # Real Git 2.43.0 redirection counterexample (G9)
        alt = tmp_path / "alt_common"
        shutil.copytree(repo / ".git", alt)
        (repo / ".git" / "commondir").write_text(str(alt) + "\n", encoding="utf-8")
    elif case_id == "gitdir":
        (repo / ".git" / "gitdir").write_text(str(tmp_path) + "\n", encoding="utf-8")
    elif case_id == "shallow":
        (repo / ".git" / "shallow").write_bytes(b"0" * 40 + b"\n")
    elif case_id == "grafts":
        (repo / ".git" / "info" / "grafts").write_bytes(b"0" * 40 + b"\n")
    elif case_id == "alternates":
        (repo / ".git" / "objects" / "info" / "alternates").write_bytes(b"/tmp/other\n")
    elif case_id == "http_alternates":
        (repo / ".git" / "objects" / "info" / "http-alternates").write_bytes(b"https://example.com\n")
    elif case_id == "promisor":
        (repo / ".git" / "objects" / "pack" / "pack-test.promisor").write_bytes(b"")
    elif case_id == "loose_replace":
        p = repo / ".git" / "refs" / "replace" / ("a" * 40)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"b" * 40 + b"\n")
    elif case_id == "packed_replace":
        (repo / ".git" / "packed-refs").write_bytes(f"{'a' * 40} refs/replace/{'b' * 40}\n".encode("ascii"))
    elif case_id == "head_symlink":
        target = tmp_path / "fake_head"
        target.write_text("ref: refs/heads/main\n", encoding="utf-8")
        (repo / ".git" / "HEAD").unlink()
        (repo / ".git" / "HEAD").symlink_to(target)
    elif case_id == "fixed_ref_symlink":
        target = tmp_path / "fake_ref"
        target.write_text("0" * 40 + "\n", encoding="utf-8")
        p = repo / ".git" / "refs" / "remotes" / "origin"
        p.mkdir(parents=True, exist_ok=True)
        (p / "main").symlink_to(target)

    with pytest.raises(entry.CheckError, match=pattern):
        entry.admit_repository(str(repo))


def test_catfile_batch_multiplex_trailing_stdout_deadlocks_and_exception_masking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Covers B-1 (G1/G2/G3), B-2 (G4), B-3 (G5/G6), and N-2 (G7c) with strict timeouts."""
    tiny = tmp_path / "tiny"
    _init_formal_temp_repo(tiny)
    c1 = _commit_file(tiny, "a.txt", b"hello\n", "c1")
    c2 = _commit_file(tiny, "b.txt", b"world\n", "c2")
    _pin_local_main(tiny, c2)
    hello_oid = hashlib.sha1(b"blob 6\0hello\n").hexdigest()

    # G1: trailing stdout after final object rejected in close()
    fake_extra = _make_fake_git(
        tmp_path,
        "fake_extra.py",
        textwrap.dedent(
            """
            import sys
            for line in sys.stdin.buffer:
                req = line.strip().decode("ascii")
                sys.stdout.buffer.write(f"{req} blob 6\\nhello\\n\\n".encode("ascii"))
                sys.stdout.buffer.flush()
            sys.stdout.buffer.write(b"EXTRA_TRAILING\\n")
            sys.stdout.buffer.flush()
            """
        ),
    )
    with monkeypatch.context() as mp:
        mp.setattr(entry, "FORMAL_GIT_EXECUTABLE", str(fake_extra))
        b = entry._CatFileBatch(str(tiny))
        assert b.read_object(hello_oid, expected_type="blob") == ("blob", b"hello\n")
        with pytest.raises(entry.CheckError, match="Unexpected trailing stdout"):
            b.close()

    # G2: 256 KiB trailing stdout on close() does NOT deadlock (completes immediately)
    fake_dl_close = _make_fake_git(
        tmp_path,
        "fake_dl_close.py",
        textwrap.dedent(
            """
            import sys
            for line in sys.stdin.buffer:
                req = line.strip().decode("ascii")
                sys.stdout.buffer.write(f"{req} blob 6\\nhello\\n\\n".encode("ascii"))
                sys.stdout.buffer.flush()
            sys.stdout.buffer.write(b"X" * (256 * 1024))
            sys.stdout.buffer.flush()
            """
        ),
    )
    with monkeypatch.context() as mp:
        mp.setattr(entry, "FORMAL_GIT_EXECUTABLE", str(fake_dl_close))
        b = entry._CatFileBatch(str(tiny))
        b.read_object(hello_oid, expected_type="blob")
        with pytest.raises(entry.CheckError, match="Unexpected trailing stdout"):
            b.close()

    # G3: 128 KiB stderr before stdout does NOT deadlock and triggers real 64 KiB cap
    fake_dl_stderr = _make_fake_git(
        tmp_path,
        "fake_dl_stderr.py",
        textwrap.dedent(
            """
            import sys
            for line in sys.stdin.buffer:
                sys.stderr.buffer.write(b"E" * (128 * 1024))
                sys.stderr.buffer.flush()
                req = line.strip().decode("ascii")
                sys.stdout.buffer.write(f"{req} blob 6\\nhello\\n\\n".encode("ascii"))
                sys.stdout.buffer.flush()
            """
        ),
    )
    with monkeypatch.context() as mp:
        mp.setattr(entry, "FORMAL_GIT_EXECUTABLE", str(fake_dl_stderr))
        b = entry._CatFileBatch(str(tiny))
        with pytest.raises(entry.CheckError, match="stderr exceeded 64 KiB limit"):
            b.read_object(hello_oid, expected_type="blob")
        # B-2: failed batch cannot be reused
        with pytest.raises(entry.CheckError, match="closed or failed"):
            b.read_object(hello_oid, expected_type="blob")

    # G5: non-ASCII header raises CheckError and aborts child/closes pipes
    fake_nonascii = _make_fake_git(
        tmp_path,
        "fake_nonascii.py",
        textwrap.dedent(
            """
            import sys
            sys.stdin.buffer.readline()
            sys.stdout.buffer.write(b"\\xff blob 1\\n")
            sys.stdout.buffer.flush()
            sys.stdin.buffer.read()
            """
        ),
    )
    fds_before = len(os.listdir("/proc/self/fd"))
    with monkeypatch.context() as mp:
        mp.setattr(entry, "FORMAL_GIT_EXECUTABLE", str(fake_nonascii))
        b_na = entry._CatFileBatch(str(tiny))
        with pytest.raises(entry.CheckError, match="Non-ASCII header"):
            b_na.read_object(hello_oid)
        assert b_na._closed and b_na._failed and b_na._proc.poll() is not None
    assert len(os.listdir("/proc/self/fd")) == fds_before

    # G6: __exit__ does NOT mask primary exception when child exits nonzero
    fake_exit1 = _make_fake_git(
        tmp_path,
        "fake_exit1.py",
        "import sys\nsys.stdin.buffer.read()\nsys.exit(1)\n",
    )
    with monkeypatch.context() as mp:
        mp.setattr(entry, "FORMAL_GIT_EXECUTABLE", str(fake_exit1))
        with pytest.raises(RuntimeError, match="PRIMARY_MUST_SURVIVE"):
            with entry._CatFileBatch(str(tiny)):
                raise RuntimeError("PRIMARY_MUST_SURVIVE")

    # G4: failed StrictOfflineGitReader is permanently unusable even for cached items
    git_pin = {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256}
    reader = entry.StrictOfflineGitReader(str(tiny), git_pin=git_pin)
    assert reader.read_blob_at_commit(c2, "a.txt")[0] == b"hello\n"
    with pytest.raises(entry.CheckError, match="Missing or malformed Git object"):
        reader._batch.read_object("0" * 40)
    with pytest.raises(entry.CheckError, match="closed or failed"):
        reader.is_ancestor(c1, c2, strict=True)
    with pytest.raises(entry.CheckError, match="closed or failed"):
        reader.read_blob_at_commit(c2, "a.txt")
    with pytest.raises(entry.CheckError, match="closed or failed"):
        reader._batch.read_object(c2)

    # G7c: duplicate tag header rejected
    dup_tag = f"object {'1'*40}\nobject {'2'*40}\ntype commit\ntag v0.3-final\n\nmsg\n".encode("ascii")
    with pytest.raises(entry.CheckError, match="Duplicate object header"):
        entry._parse_tag_object(dup_tag)


def test_offline_git_reader_ancestry_immutability_missing_parent_and_caps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Restored full Git history checks: second-parent tag, merge, revert, missing parent & cumulative cap."""
    repo = tmp_path / "hist_repo"
    _init_formal_temp_repo(repo)
    git_pin = {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256}

    c_a = _commit_file(repo, "base.txt", b"root\n", "root A")
    _git(repo, "checkout", "-b", "side")
    c_t = _commit_file(repo, "side.txt", b"side\n", "tag T on side")
    _git(repo, "checkout", "main")
    _git(repo, "merge", "--no-ff", "side", "-m", "merge M")
    c_m = _git(repo, "rev-parse", "HEAD")
    c_f = _commit_file(repo, "auth/ok.json", b'{"ok":true}\n', "add auth F")

    _commit_file(repo, "bad/mode.txt", b"m\n", "add mode")
    _commit_file(repo, "bad/mode.txt", b"m\n", "chmod mode", mode=0o755)
    _commit_file(repo, "bad/revert.txt", b"v1\n", "add revert")
    _commit_file(repo, "bad/revert.txt", b"v2\n", "edit revert")
    _commit_file(repo, "bad/revert.txt", b"v1\n", "revert back to v1")
    _commit_file(repo, "bad/readd.txt", b"r\n", "add readd")
    _git(repo, "rm", "bad/readd.txt")
    _git(repo, "commit", "-m", "rm readd")
    _commit_file(repo, "bad/readd.txt", b"r\n", "readd")
    _commit_file(repo, "bad/oldname.txt", b"x\n", "add oldname")
    _git(repo, "mv", "bad/oldname.txt", "bad/newname.txt")
    _git(repo, "commit", "-m", "rename")
    main_tip = _pin_local_main(repo)

    # Ignored file rejects clean-tree gate
    (repo / ".gitignore").write_text("ignored.tmp\n", encoding="utf-8")
    (repo / "ignored.tmp").write_text("secret\n", encoding="utf-8")
    with pytest.raises(entry.CheckError, match="Working tree is not clean"):
        entry.StrictOfflineGitReader(str(repo), git_pin=git_pin)
    (repo / "ignored.tmp").unlink()
    (repo / ".gitignore").unlink()

    with entry.StrictOfflineGitReader(str(repo), git_pin=git_pin) as reader:
        assert reader.main_pin == main_tip
        assert reader.is_ancestor(c_t, c_f, strict=True)
        assert not reader.is_ancestor(c_f, c_t, strict=True)
        assert not reader.is_ancestor(c_t, c_t, strict=True)
        assert reader.is_ancestor(c_t, c_t, strict=False)
        with pytest.raises(entry.CheckError, match="not on the first-parent"):
            reader.first_parent_position(c_t)
        assert reader.verify_immutable_first_parent_addition("side.txt")[0] == c_m
        assert reader.verify_immutable_first_parent_addition("auth/ok.json")[0] == c_f
        assert reader.verify_immutable_first_parent_addition("base.txt", allow_root_introduction=True)[0] == c_a
        with pytest.raises(entry.CheckError, match="cannot be introduced in root commit"):
            reader.verify_immutable_first_parent_addition("base.txt", allow_root_introduction=False)
        for bad_path in ("bad/mode.txt", "bad/revert.txt", "bad/readd.txt", "bad/oldname.txt"):
            with pytest.raises(entry.CheckError, match="modified, mode-changed, or deleted"):
                reader.verify_immutable_first_parent_addition(bad_path)

    # Absent K15 tag fails and marks reader failed (B-2)
    r_k15 = entry.StrictOfflineGitReader(str(repo), git_pin=git_pin)
    with pytest.raises(entry.CheckError, match="Git command failed"):
        r_k15.verify_k15_v02_tag_ref()
    with pytest.raises(entry.CheckError, match="previously failed"):
        r_k15.close()

    # Missing non-first-parent reachable commit fails full-graph check
    obj_path = repo / ".git" / "objects" / c_t[:2] / c_t[2:]
    os.chmod(obj_path, 0o644)
    obj_path.unlink()
    with pytest.raises(entry.CheckError, match="Missing or malformed Git object"):
        entry.StrictOfflineGitReader(str(repo), git_pin=git_pin)


def test_cat_file_batch_cumulative_stdout_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Cumulative stdout cap across multiple objects in _CatFileBatch."""
    git_pin = {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256}
    cum_repo = tmp_path / "cum_cap_repo"
    _init_formal_temp_repo(cum_repo)
    _commit_file(cum_repo, "f1.bin", b"A" * 500, "f1")
    c_cum2 = _commit_file(cum_repo, "f2.bin", b"B" * 500, "f2")
    _pin_local_main(cum_repo, c_cum2)
    r_cum = entry.StrictOfflineGitReader(str(cum_repo), git_pin=git_pin)
    with monkeypatch.context() as mp:
        mp.setattr(entry, "GIT_STDOUT_LIMIT", r_cum._batch._stdout_total + 700)
        r_cum.read_blob_at_commit(c_cum2, "f1.bin")
        with pytest.raises(entry.CheckError, match="cumulative stdout exceeded 64 MiB limit"):
            r_cum.read_blob_at_commit(c_cum2, "f2.bin")
    with pytest.raises(entry.CheckError, match="previously failed"):
        r_cum.close()


def test_reader_failed_state_blocks_cached_reads(tmp_path: Path):
    """After a non-batch reader failure sets _failed=True, even cached reads must be rejected (B-2)."""
    git_pin = {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256}
    repo = tmp_path / "fail_cache_repo"
    _init_formal_temp_repo(repo)
    c1 = _commit_file(repo, "cached.txt", b"hello\n", "c1")
    _pin_local_main(repo, c1)
    r = entry.StrictOfflineGitReader(str(repo), git_pin=git_pin)
    # Prime blob cache while healthy
    assert r.read_blob_at_commit(c1, "cached.txt")[0] == b"hello\n"
    # Trigger a reader-level failure
    with pytest.raises(entry.CheckError, match="Git command failed"):
        r.verify_k15_v02_tag_ref()
    assert r._failed
    # Subsequent cached read must still fail because reader is failed/closed
    with pytest.raises(entry.CheckError, match="closed or failed"):
        r.read_blob_at_commit(c1, "cached.txt")
    with pytest.raises(entry.CheckError, match="previously failed"):
        r.close()


def test_decisions_11a_rename_into_path_modes_and_symlink_rejection(tmp_path: Path):
    """Test DECISIONS-11 §4 & DECISIONS-11A N5 (pending owner approval) and root commit."""
    repo = tmp_path / "d11a_repo"
    _init_formal_temp_repo(repo)
    git_pin = {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256}

    c_root = _commit_file(repo, "root.txt", b"root\n", "root")
    _commit_file(repo, "staging/draft.json", b'{"a":1}\n', "stage draft")
    (repo / "auth").mkdir(exist_ok=True)
    _git(repo, "mv", "staging/draft.json", "auth/renamed_in.json")
    _git(repo, "commit", "-m", "rename into fixed path")
    c_renamed_in = _git(repo, "rev-parse", "HEAD")

    _commit_file(repo, "staging/draft2.json", b'{"b":2}\n', "stage draft2")
    _git(repo, "mv", "staging/draft2.json", "auth/move_cycle.json")
    _git(repo, "commit", "-m", "rename into move_cycle")
    _git(repo, "mv", "auth/move_cycle.json", "staging/away.json")
    _git(repo, "commit", "-m", "move away")
    _git(repo, "mv", "staging/away.json", "auth/move_cycle.json")
    _git(repo, "commit", "-m", "move back")

    c_exec_ok = _commit_file(repo, "auth/exec_ok.json", b'{"e":1}\n', "add 755 ok", mode=0o755)
    _commit_file(repo, "auth/exec_changed.json", b'{"e":2}\n', "add 755", mode=0o755)
    _commit_file(repo, "auth/exec_changed.json", b'{"e":2}\n', "chmod 644", mode=0o644)

    (repo / "auth" / "sym_entry.json").symlink_to("../root.txt")
    _git(repo, "add", "auth/sym_entry.json")
    _git(repo, "commit", "-m", "add symlink")
    _pin_local_main(repo)

    with entry.StrictOfflineGitReader(str(repo), git_pin=git_pin) as reader:
        assert reader.verify_immutable_first_parent_addition("auth/renamed_in.json")[0] == c_renamed_in
        assert reader.verify_immutable_first_parent_addition("auth/exec_ok.json")[0] == c_exec_ok
        assert reader.verify_immutable_first_parent_addition("root.txt", allow_root_introduction=True)[0] == c_root
        with pytest.raises(entry.CheckError, match="cannot be introduced in root commit"):
            reader.verify_immutable_first_parent_addition("root.txt", allow_root_introduction=False)
        with pytest.raises(entry.CheckError, match="modified, mode-changed, or deleted"):
            reader.verify_immutable_first_parent_addition("auth/move_cycle.json")
        with pytest.raises(entry.CheckError, match="modified, mode-changed, or deleted"):
            reader.verify_immutable_first_parent_addition("auth/exec_changed.json")
        with pytest.raises(entry.CheckError, match="not a regular file"):
            reader.verify_immutable_first_parent_addition("auth/sym_entry.json")


# ---------------------------------------------------------------------------
# 7. End-to-end offline authorization chain, K15, deployment (B-7, B-8),
#    and real `-I -S -B` file-entry bootstrap (B-5, B-6, A2)
# ---------------------------------------------------------------------------

def _build_end_to_end_temp_repo(tmp_path: Path) -> dict[str, object]:
    repo = tmp_path / "e2e_checkout"
    subprocess.run(
        [REAL_GIT, "clone", "--local", "--no-hardlinks", str(REPO_ROOT), str(repo)],
        check=True,
        capture_output=True,
        env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"},
        timeout=15.0,
    )
    (repo / ".git" / "config").write_bytes(entry.FORMAL_GIT_CONFIG_BYTES)
    _git(repo, "checkout", "-B", "main")

    shutil.copy2(Path(entry.__file__), repo / "validation" / "v03_check_fit.py")
    shutil.copy2(Path(checker.__file__), repo / "validation" / "v03_fit_checker.py")

    # Ensure all 3 fitting roots exist in this synthetic checkout (v03_fit_environment.py may be unmerged)
    for fit_root in sorted(entry.FIT_REQUIRED_CODE_PATHS):
        fp = repo / fit_root
        if not fp.exists():
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text("# Synthetic fitting root placeholder for Part 1 test\n", encoding="utf-8")

    # Approved real-file bootstrap test entry inside the temporary tag checkout (DECISIONS-17A):
    # import stdlib first, record default sys.path, THEN append checkout at the end!
    boot_entry_rel = "validation/_synth_boot_entry.py"
    boot_entry_code = textwrap.dedent(
        """
        import json
        import os
        import sys

        default_sys_path = list(sys.path)
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        sys.path.append(repo_root)
        from validation import v03_check_fit as entry

        res = entry.bootstrap_checker_context(
            stage="matrix",
            deployment_path=sys.argv[1],
            default_sys_path=default_sys_path,
        )
        out = {
            "checkout": res["checkout"],
            "verified": sorted(res["verified_modules"].keys()),
            "loaded": sorted(sys.modules.keys()),
            "arch": res["checker_environment"]["architecture"],
            "checker_sys_path": res["checker_sys_path"],
            "json_file": json.__file__,
        }
        res["private_dir"].close()
        res["public_dir"].close()
        print(json.dumps(out))
        """
    ).lstrip()
    (repo / boot_entry_rel).write_text(boot_entry_code, encoding="utf-8")

    exec_bytes = b"# Synthetic execution registration\n"
    exec_sha = hashlib.sha256(exec_bytes).hexdigest()
    exec_commit = _commit_file(repo, entry.EXECUTION_REGISTRATION_PATH, exec_bytes, "add execution reg")

    env_obj = {
        "git": {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256},
        "python": {
            "implementation": "cpython",
            "version": NO_SYMLINK_PROBE["version"],
            "executable_sha256": NO_SYMLINK_PYTHON_SHA256,
        },
        "numpy": {"version": "2.5.5", "wheel_sha256": "2" * 64},
        "libraries": {"libm": NO_SYMLINK_PROBE["libm_sha256"]},
        "openblas_version": "0.3.34.237.2",
        "threads": {"openblas": 1, "omp_num_threads_env": "1"},
    }
    env_raw = entry.canonical_json_bytes(env_obj)
    env_sha = hashlib.sha256(env_raw).hexdigest()
    _commit_file(repo, "validation/v03-fit-environment.json", env_raw, "add fit env expectation")

    if _git(repo, "status", "--porcelain"):
        _git(repo, "add", "validation")
        _git(repo, "commit", "-m", "pin checker part 1 and synthetic roots")

    tag_commit = _git(repo, "rev-parse", "HEAD")
    _git(repo, "tag", "-a", "v0.3-final", "-m", "synthetic v0.3-final", tag_commit)
    tag_obj = _git(repo, "rev-parse", "--verify", entry.V03_TAG_REF)

    cmp_map = {
        p: hashlib.sha256((repo / p).read_bytes()).hexdigest()
        for p in ("validation/v03_check_fit.py", "validation/v03_fit_checker.py", boot_entry_rel)
    }
    fit_map = {
        p: hashlib.sha256((repo / p).read_bytes()).hexdigest()
        for p in sorted(entry.FIT_REQUIRED_CODE_PATHS)
    }

    pub_id = _make_root_dir(tmp_path / "public_root", "public_output", nonce="a" * 32)
    priv_id = _make_root_dir(tmp_path / "private_root", "private_evidence", nonce="b" * 32)
    ext_in = tmp_path / "ext_inputs"
    for sub in ("hist", "ir", "build", "numpy_root", "fw_root"):
        (ext_in / sub).mkdir(parents=True)

    # DECISIONS-17A & 17B-1: default_sys_path first, then both wheel roots, then checkout LAST
    file_sys_path = [*NO_SYMLINK_PROBE["sys_path"], str(repo)]
    producer_import_paths = [
        *NO_SYMLINK_PROBE["sys_path"],
        str(ext_in / "numpy_root"),
        str(ext_in / "fw_root"),
        str(repo),
    ]

    def _make_deployment(stage_name: str, nonce: str) -> tuple[Path, str, dict]:
        dep_obj = {
            "stage": stage_name,
            "nonce": nonce,
            "output_root": pub_id,
            "private_evidence_root": priv_id,
            "checkout": str(repo),
            "input_roots": {
                "historical_inputs": {"path": str(ext_in / "hist")},
                "historical_ir": {"path": str(ext_in / "ir")},
                "build": {"path": str(ext_in / "build")},
            },
            "runtime": {
                "interpreter": NO_SYMLINK_PYTHON,
                "numpy_wheel": str(ext_in / "build" / "numpy.whl"),
                "numpy_root": str(ext_in / "numpy_root"),
                "formal_wheel": {
                    "distribution": "virtualgpu",
                    "version": "0.3.0",
                    "archive": str(ext_in / "build" / "virtualgpu-0.3.0.whl"),
                    "root": str(ext_in / "fw_root"),
                    "modules": [["virtualgpu", "virtualgpu/__init__.py"]],
                },
                "libraries": {"libm": NO_SYMLINK_PROBE["libm"]},
                "standard_library": {"roots": NO_SYMLINK_PROBE["roots"]},
                "import_paths": producer_import_paths,
                "expectation": str(tmp_path / entry.PRIVATE_RUNTIME_FILENAME),
                "runtime_expectation_sha256": "4" * 64,
            },
        }
        dep_path = tmp_path / "deployments" / f"v03-{stage_name}-deployment.json"
        dep_sha = _write_canonical(dep_path, dep_obj)
        return dep_path, dep_sha, dep_obj

    mat_dep_path, mat_dep_sha, mat_dep_obj = _make_deployment("matrix", "c" * 32)
    fit_dep_path, fit_dep_sha, _ = _make_deployment("fit", "d" * 32)

    common_ident = {
        "revision": tag_commit,
        "tag_object": tag_obj,
        "build": {
            "commit": tag_commit,
            "dirty": False,
            "result_class": "formal",
            "wheel_sha256": "5" * 64,
        },
        "profiles": {
            dev: {"path": p_path, "sha256": p_sha}
            for dev, (p_path, p_sha) in entry.APPROVED_PROFILES.items()
        },
        "registrations": {
            "scope": {
                "commit": entry.SCOPE_REGISTRATION_COMMIT,
                "path": entry.SCOPE_REGISTRATION_PATH,
                "sha256": entry.SCOPE_REGISTRATION_SHA256,
            },
            "execution": {
                "commit": exec_commit,
                "path": entry.EXECUTION_REGISTRATION_PATH,
                "sha256": exec_sha,
            },
        },
    }

    matrix_auth = {
        **common_ident,
        "status": "matrix_approved",
        "timestamp_utc": "2026-11-30T10:00:00.000000+00:00",
        "output_names": entry.STAGE_OUTPUT_NAMES["matrix"],
        "historical_inputs_sha256": entry.HISTORICAL_INPUTS_SHA256,
        "fit_code_sha256": fit_map,
        "comparison_code_sha256": cmp_map,
        "environment_expectation": {
            "path": "validation/v03-fit-environment.json",
            "sha256": env_sha,
        },
        "build_receipt": {"path": "v03-fit-build-receipt.json", "sha256": "6" * 64},
        "deployment_sha256": mat_dep_sha,
    }
    _commit_file(repo, entry.AUTH_PATHS["matrix"], entry.canonical_json_bytes(matrix_auth), "auth matrix")

    fit_auth = {
        **common_ident,
        "status": "fit_approved",
        "timestamp_utc": "2026-11-30T11:00:00.000000+00:00",
        "output_names": entry.STAGE_OUTPUT_NAMES["fit"],
        "matrix_run": {"path": "v03-matrix-run.json", "sha256": "7" * 64},
        "matrix": {"path": "v03-fit-matrix.json", "sha256": "8" * 64},
        "row_inventory": {"path": "v03-fit-row-inventory.json", "sha256": "9" * 64},
        "stage1_receipt": {"path": "v03-fit-stage1-receipt.json", "sha256": "a" * 64},
        "deployment_sha256": fit_dep_sha,
    }
    _commit_file(repo, entry.AUTH_PATHS["fit"], entry.canonical_json_bytes(fit_auth), "auth fit")

    _pin_local_main(repo)
    _git(repo, "checkout", "--detach", tag_commit)

    return {
        "repo": repo,
        "tag_commit": tag_commit,
        "boot_entry": repo / boot_entry_rel,
        "mat_dep_path": mat_dep_path,
        "mat_dep_sha": mat_dep_sha,
        "mat_dep_obj": mat_dep_obj,
        "matrix_auth": matrix_auth,
        "file_sys_path": file_sys_path,
    }


def test_e2e_bootstrap_k15_auths_and_b5_b7_b8_counterexamples(tmp_path: Path):
    ctx = _build_end_to_end_temp_repo(tmp_path)
    repo: Path = ctx["repo"]  # type: ignore[assignment]
    git_pin = {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256}

    # 1. Offline authorization chain (matrix & fit only; prediction rejected per B-7) + K15
    with entry.StrictOfflineGitReader(str(repo), git_pin=git_pin) as reader:
        assert reader.verify_k15_v02_tag_ref() == (entry.K15_V02_TAG_OBJECT, entry.K15_V02_TAG_COMMIT)
        auths = entry.load_verified_authorizations(reader, up_to_stage="fit")
        assert set(auths.keys()) == {"matrix", "fit"}
        with pytest.raises(entry.CheckError, match="only 'matrix' or 'fit'"):
            entry.load_verified_authorizations(reader, up_to_stage="prediction")

    # 2. Real `-I -S -B` file-entry bootstrap succeeds (with full A2 import_paths & B-6 maps/exe)
    proc_ok = subprocess.run(
        [NO_SYMLINK_PYTHON, "-I", "-S", "-B", str(ctx["boot_entry"]), str(ctx["mat_dep_path"])],
        check=True,
        capture_output=True,
        text=True,
        timeout=10.0,
    )
    boot = json.loads(proc_ok.stdout)
    assert boot["checkout"] == str(repo)
    assert boot["arch"] == "x86_64"
    assert boot["checker_sys_path"] == ctx["file_sys_path"]
    assert set(boot["verified"]) == {
        "validation/v03_check_fit.py",
        "validation/v03_fit_checker.py",
        "validation/_synth_boot_entry.py",
    }

    # 3. B-5 (B2): `-c` invocation MUST be rejected (__main__ has no __file__)
    proc_c = subprocess.run(
        [
            NO_SYMLINK_PYTHON,
            "-I",
            "-S",
            "-B",
            "-c",
            "import sys; d=list(sys.path); sys.path.append(sys.argv[1]); from validation import v03_check_fit as e; e.bootstrap_checker_context(stage='matrix', deployment_path=sys.argv[2], default_sys_path=d)",
            str(repo),
            str(ctx["mat_dep_path"]),
        ],
        capture_output=True,
        text=True,
        timeout=10.0,
    )
    assert proc_c.returncode != 0 and "__main__ must be a real file" in proc_c.stderr

    # 3b. DECISIONS-17A: real file entry with shadowing json.py in checkout loads stdlib json
    shadow_dir = tmp_path / "shadow_checkout"
    shadow_dir.mkdir()
    (shadow_dir / "json.py").write_text("raise RuntimeError('SHADOW_JSON_LOADED')\n", encoding="utf-8")
    shadow_entry = shadow_dir / "entry_append.py"
    shadow_entry.write_text(
        "import os, sys; sys.path.append(os.path.dirname(os.path.abspath(__file__))); import json; print(json.__file__)\n",
        encoding="utf-8",
    )
    p_append = subprocess.run(
        [NO_SYMLINK_PYTHON, "-I", "-S", "-B", str(shadow_entry)],
        check=True,
        capture_output=True,
        text=True,
        timeout=5.0,
    )
    assert str(shadow_dir) not in p_append.stdout
    shadow_prepend = shadow_dir / "entry_prepend.py"
    shadow_prepend.write_text(
        "import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import json\n",
        encoding="utf-8",
    )
    p_prepend = subprocess.run(
        [NO_SYMLINK_PYTHON, "-I", "-S", "-B", str(shadow_prepend)],
        capture_output=True,
        text=True,
        timeout=5.0,
    )
    assert p_prepend.returncode != 0 and "SHADOW_JSON_LOADED" in p_prepend.stderr

    # 4. B-5 (B1): unlisted external module loaded before bootstrap MUST be rejected
    evil_mod = tmp_path / "evil_helper.py"
    evil_mod.write_text("X = 1\n", encoding="utf-8")
    evil_runner = tmp_path / "evil_runner.py"
    evil_runner.write_text(
        textwrap.dedent(
            """
            import importlib.util, sys
            d = list(sys.path)
            spec = importlib.util.spec_from_file_location("evil_helper", sys.argv[3])
            m = importlib.util.module_from_spec(spec)
            sys.modules["evil_helper"] = m
            spec.loader.exec_module(m)
            sys.path.append(sys.argv[1])
            from validation import v03_check_fit as e
            e.bootstrap_checker_context(stage="matrix", deployment_path=sys.argv[2], default_sys_path=d)
            """
        ),
        encoding="utf-8",
    )
    proc_evil = subprocess.run(
        [NO_SYMLINK_PYTHON, "-I", "-S", "-B", str(evil_runner), str(repo), str(ctx["mat_dep_path"]), str(evil_mod)],
        capture_output=True,
        text=True,
        timeout=10.0,
    )
    assert proc_evil.returncode != 0 and "outside approved checkout and stdlib" in proc_evil.stderr

    # 5. B-5 (B3): producer module validation.v03_historical_fit rejected pre-auth
    fake_prod = type(sys)("validation.v03_historical_fit")
    sys.modules["validation.v03_historical_fit"] = fake_prod
    try:
        with pytest.raises(entry.CheckError, match="Forbidden pre-authorization module"):
            entry.verify_no_forbidden_preauth_modules()
    finally:
        sys.modules.pop("validation.v03_historical_fit", None)

    # 5b. B-5 (B4): polluted namespace package validation.__path__ rejected
    ext_ns = tmp_path / "ext_validation_ns"
    ext_ns.mkdir()
    ns_runner = repo / "validation" / "_synth_boot_entry.py"
    orig_boot_text = ns_runner.read_text(encoding="utf-8")
    ns_runner.write_text(
        orig_boot_text.replace(
            "from validation import v03_check_fit as entry",
            f"from validation import v03_check_fit as entry\nsys.modules['validation'].__path__.append({str(ext_ns)!r})",
        ),
        encoding="utf-8",
    )
    try:
        proc_ns = subprocess.run(
            [NO_SYMLINK_PYTHON, "-I", "-S", "-B", str(ns_runner), str(ctx["mat_dep_path"])],
            capture_output=True,
            text=True,
            timeout=10.0,
        )
        assert proc_ns.returncode != 0 and "Namespace package __path__ outside allowed directories" in proc_ns.stderr
    finally:
        ns_runner.write_text(orig_boot_text, encoding="utf-8")

    # 5c. B-7 (G8): fit_code_sha256 missing required root rejected in schema & tag blob mismatch rejected
    bad_mat_missing_fit = copy.deepcopy(ctx["matrix_auth"])
    bad_mat_missing_fit["fit_code_sha256"] = {"nonexistent/bogus_fitter.py": "0" * 64}
    with pytest.raises(entry.CheckError, match="missing required code root"):
        entry._validate_auth_schema("matrix", bad_mat_missing_fit)

    # 6. B-8 (R1, R2): malformed PrivateCoreWheel & overlapping input_roots / bad expectation basename
    dep_bad_fw = copy.deepcopy(ctx["mat_dep_obj"])
    dep_bad_fw["runtime"]["formal_wheel"] = {"archive": "../evil.whl", "bogus": 1}
    p_bad_fw = tmp_path / "bad_fw" / "v03-matrix-deployment.json"
    sha_bad_fw = _write_canonical(p_bad_fw, dep_bad_fw)
    with pytest.raises(entry.CheckError, match="exact schema"):
        entry.load_verified_checker_deployment(
            str(p_bad_fw),
            expected_stage="matrix",
            expected_deployment_sha256=sha_bad_fw,
            expected_checkout=str(repo),
        )

    dep_bad_exp = copy.deepcopy(ctx["mat_dep_obj"])
    dep_bad_exp["runtime"]["expectation"] = str(tmp_path / "private_root" / "wrong-name.json")
    p_bad_exp = tmp_path / "bad_exp" / "v03-matrix-deployment.json"
    sha_bad_exp = _write_canonical(p_bad_exp, dep_bad_exp)
    with pytest.raises(entry.CheckError, match="basename must be v03-fit-private-runtime.json"):
        entry.load_verified_checker_deployment(
            str(p_bad_exp),
            expected_stage="matrix",
            expected_deployment_sha256=sha_bad_exp,
            expected_checkout=str(repo),
        )

    dep_bad_in = copy.deepcopy(ctx["mat_dep_obj"])
    dep_bad_in["input_roots"]["historical_inputs"]["path"] = str(repo / "inside_checkout")
    p_bad_in = tmp_path / "bad_in" / "v03-matrix-deployment.json"
    sha_bad_in = _write_canonical(p_bad_in, dep_bad_in)
    with pytest.raises(entry.CheckError, match="must be outside checkout"):
        entry.load_verified_checker_deployment(
            str(p_bad_in),
            expected_stage="matrix",
            expected_deployment_sha256=sha_bad_in,
            expected_checkout=str(repo),
        )


# ---------------------------------------------------------------------------
# 8. §6 & B-9 Strict v10 Stage 1 & Stage 2 receipt validation
# ---------------------------------------------------------------------------

def _sample_identity() -> dict:
    return {
        "revision": "1" * 40,
        "tag_object": "2" * 40,
        "build": {"commit": "1" * 40, "dirty": False, "result_class": "formal", "wheel_sha256": "3" * 64},
        "profiles": {
            dev: {"path": p_path, "sha256": p_sha}
            for dev, (p_path, p_sha) in entry.APPROVED_PROFILES.items()
        },
        "registrations": {
            "scope": {
                "commit": entry.SCOPE_REGISTRATION_COMMIT,
                "path": entry.SCOPE_REGISTRATION_PATH,
                "sha256": entry.SCOPE_REGISTRATION_SHA256,
            },
            "execution": {
                "commit": "4" * 40,
                "path": entry.EXECUTION_REGISTRATION_PATH,
                "sha256": "5" * 64,
            },
        },
    }


def _sample_diff() -> dict:
    return {"official": "1.0", "reference": "1.0", "absolute": "0", "relative": "0", "normalized": "0"}


def _sample_b_result(family: str) -> dict:
    w = entry.FAMILY_FEATURE_WIDTH[family]
    return {
        "pass": True,
        "checked_rows": entry.FAMILY_ROW_COUNTS[family],
        "failures": [],
        "maxima": {"a": "0", "b": "0", "c": "0", "d": "0", "e": "0"},
        "e_worst_row": None,
        "diagnostics": {
            "center": [_sample_diff() for _ in range(w)],
            "scale": [_sample_diff() for _ in range(w)],
            "intercept": _sample_diff(),
            "weights": [_sample_diff() for _ in range(w)],
            "kappa_inf": "12.5",
            "residual_l2_approx": "0.0001",
        },
    }


def _base_stage1_receipt() -> dict:
    return {
        "identity": _sample_identity(),
        "timestamp_utc": "2026-11-30T12:00:00.000000+00:00",
        "status": "PASS",
        "authorization": {"path": entry.AUTH_PATHS["matrix"], "commit": "a" * 40, "sha256": "b" * 64},
        "deployment_sha256": "c" * 64,
        "comparison_code_sha256": {
            "validation/v03_check_fit.py": "d" * 64,
            "validation/v03_fit_checker.py": "e" * 64,
        },
        "private_environment_sha256": "f" * 64,
        "stage": 1,
        "matrix_run": {"path": "v03-matrix-run.json", "sha256": "1" * 64},
        "matrix": {"path": "v03-fit-matrix.json", "sha256": "2" * 64},
        "row_inventory": {"path": "v03-fit-row-inventory.json", "sha256": "3" * 64},
        "environment_receipt": {"path": "v03-matrix-environment-receipt.json", "sha256": "4" * 64},
        "families": {
            "gemm": {"pass": True, "checked_rows": 3612, "failures": []},
            "attention": {"pass": True, "checked_rows": 1128, "failures": []},
        },
    }


def _base_stage2_receipt() -> dict:
    return {
        "identity": _sample_identity(),
        "timestamp_utc": "2026-11-30T13:00:00.000000+00:00",
        "status": "PASS",
        "authorization": {"path": entry.AUTH_PATHS["fit"], "commit": "a" * 40, "sha256": "b" * 64},
        "deployment_sha256": "c" * 64,
        "comparison_code_sha256": {
            "validation/v03_check_fit.py": "d" * 64,
            "validation/v03_fit_checker.py": "e" * 64,
        },
        "private_environment_sha256": "f" * 64,
        "stage": 2,
        "matrix_run": {"path": "v03-matrix-run.json", "sha256": "1" * 64},
        "fit_run": {"path": "v03-fit-run.json", "sha256": "2" * 64},
        "matrix": {"path": "v03-fit-matrix.json", "sha256": "3" * 64},
        "row_inventory": {"path": "v03-fit-row-inventory.json", "sha256": "4" * 64},
        "fits": {"path": "v03-fit-bundle.json", "sha256": "5" * 64},
        "stage1_receipt": {"path": "v03-fit-stage1-receipt.json", "sha256": "6" * 64},
        "environment_receipt": {"path": "v03-fit-environment-receipt.json", "sha256": "7" * 64},
        "epsilon": "0.000001",
        "penalty": "1.0",
        "families": {
            "gemm": {"class_a": {"pass": True, "checked_rows": 3612, "failures": []}, "class_b": _sample_b_result("gemm")},
            "attention": {"class_a": {"pass": True, "checked_rows": 1128, "failures": []}, "class_b": _sample_b_result("attention")},
        },
    }


def test_v10_receipts_valid_pass_fail_and_b9_semantics():
    entry.validate_stage1_receipt(_base_stage1_receipt())
    entry.validate_stage2_receipt(_base_stage2_receipt())

    # Valid FAIL with arithmetic + B_e on DIFFERENT rows and maxima.e = None
    s2_ok_mixed = _base_stage2_receipt()
    s2_ok_mixed["status"] = "FAIL"
    s2_ok_mixed["families"]["gemm"]["class_b"]["pass"] = False
    s2_ok_mixed["families"]["gemm"]["class_b"]["maxima"]["e"] = None
    s2_ok_mixed["families"]["gemm"]["class_b"]["failures"] = [
        {"rule": "B_e", "row_index": 1, "field": None},
        {"rule": "arithmetic", "row_index": 2, "field": None},
    ]
    entry.validate_stage2_receipt(s2_ok_mixed)

    # -0 accepted as nonnegative Decimal
    s2_negzero = _base_stage2_receipt()
    s2_negzero["families"]["gemm"]["class_b"]["maxima"]["a"] = "-0"
    entry.validate_stage2_receipt(s2_negzero)


@pytest.mark.parametrize(
    ("case_id", "pattern"),
    [
        ("s1_missing_checker_roots", "missing required code root"),
        ("s1_test_path_in_code_map", "test path excluded"),
        ("s1_coverage_plus_value", "sole record"),
        ("s1_leading_zero_index", "invalid value field"),
        ("s1_owner_approved", "exact schema"),
        ("s1_wrong_checked_rows", "must equal 3612"),
        ("s1_status_mismatch", "disagrees with family pass flags"),
        ("s2_missing_checker_roots", "missing required code root"),
        ("s2_negative_maxima_a", "must be nonnegative"),
        ("s2_maxima_e_gt_eps_without_failure", "B_e failures must match"),
        ("s2_wrong_family_worst_row", "unregistered source or family mismatch"),
        ("s2_same_row_be_and_arith", "same row cannot have both B_e and arithmetic"),
        ("s2_arith_nonnull_e", "null maxima.e"),
        ("s2_zero_e_with_worst_row", "must be null when maxima.e is zero"),
        ("s2_disallowed_rule", "disallowed failure rule"),
        ("s2_unsorted_failures", "strictly sorted"),
    ],
)
def test_v10_receipt_b9_counterexamples(case_id: str, pattern: str):
    if case_id.startswith("s1_"):
        rec = _base_stage1_receipt()
        if case_id == "s1_missing_checker_roots":
            rec["comparison_code_sha256"] = {"README.md": "d" * 64}
        elif case_id == "s1_test_path_in_code_map":
            rec["comparison_code_sha256"]["python/tests/test_v03_check_fit.py"] = "a" * 64
        elif case_id == "s1_coverage_plus_value":
            rec["status"] = "FAIL"
            rec["families"]["gemm"]["pass"] = False
            rec["families"]["gemm"]["failures"] = [
                {"rule": "coverage", "row_index": None, "field": None},
                {"rule": "value", "row_index": 0, "field": "measured_ns"},
            ]
        elif case_id == "s1_leading_zero_index":
            rec["status"] = "FAIL"
            rec["families"]["gemm"]["pass"] = False
            rec["families"]["gemm"]["failures"] = [{"rule": "value", "row_index": 0, "field": "tile.values[01]"}]
        elif case_id == "s1_owner_approved":
            rec["owner_approved"] = False
        elif case_id == "s1_wrong_checked_rows":
            rec["families"]["gemm"]["checked_rows"] = 100
        elif case_id == "s1_status_mismatch":
            rec["status"] = "FAIL"
        with pytest.raises(entry.CheckError, match=pattern):
            entry.validate_stage1_receipt(rec)
    else:
        rec = _base_stage2_receipt()
        if case_id == "s2_missing_checker_roots":
            rec["comparison_code_sha256"] = {"README.md": "d" * 64}
        elif case_id == "s2_negative_maxima_a":
            rec["families"]["gemm"]["class_b"]["maxima"]["a"] = "-0.1"
        elif case_id == "s2_maxima_e_gt_eps_without_failure":
            rec["families"]["gemm"]["class_b"]["maxima"]["e"] = "0.5"
            rec["families"]["gemm"]["class_b"]["e_worst_row"] = {
                "source": "gb10-v02-gemm",
                "case_id": "c1",
                "config_id": "cfg1",
                "cache": "warm",
            }
        elif case_id == "s2_wrong_family_worst_row":
            rec["families"]["gemm"]["class_b"]["maxima"]["e"] = "0.0000005"
            rec["families"]["gemm"]["class_b"]["e_worst_row"] = {
                "source": "gb10-v02-attention",
                "case_id": "c1",
                "config_id": "cfg1",
                "cache": "warm",
            }
        elif case_id == "s2_same_row_be_and_arith":
            rec["status"] = "FAIL"
            rec["families"]["gemm"]["class_b"]["pass"] = False
            rec["families"]["gemm"]["class_b"]["maxima"]["e"] = None
            rec["families"]["gemm"]["class_b"]["failures"] = [
                {"rule": "B_e", "row_index": 3, "field": None},
                {"rule": "arithmetic", "row_index": 3, "field": None},
            ]
        elif case_id == "s2_arith_nonnull_e":
            rec["status"] = "FAIL"
            rec["families"]["gemm"]["class_b"]["pass"] = False
            rec["families"]["gemm"]["class_b"]["failures"] = [{"rule": "arithmetic", "row_index": 5, "field": None}]
        elif case_id == "s2_zero_e_with_worst_row":
            rec["families"]["gemm"]["class_b"]["e_worst_row"] = {
                "source": "gb10-v02-gemm",
                "case_id": "c1",
                "config_id": "cfg1",
                "cache": "warm",
            }
        elif case_id == "s2_disallowed_rule":
            rec["status"] = "FAIL"
            rec["families"]["gemm"]["class_b"]["pass"] = False
            rec["families"]["gemm"]["class_b"]["failures"] = [{"rule": "parameters", "row_index": None, "field": None}]
        elif case_id == "s2_unsorted_failures":
            rec["status"] = "FAIL"
            rec["families"]["gemm"]["class_b"]["pass"] = False
            rec["families"]["gemm"]["class_b"]["maxima"]["a"] = "0.1"
            rec["families"]["gemm"]["class_b"]["maxima"]["c"] = "0.1"
            rec["families"]["gemm"]["class_b"]["failures"] = [
                {"rule": "B_c", "row_index": None, "field": "coefficients.intercept"},
                {"rule": "B_a", "row_index": None, "field": "coefficients.center[0]"},
            ]
        with pytest.raises(entry.CheckError, match=pattern):
            entry.validate_stage2_receipt(rec)


def test_attach_stage2_targets_rejects_negative_target():
    with pytest.raises(entry.CheckError, match="nonnegative float"):
        entry.attach_stage2_targets([{"a": 1}], [-0.1])

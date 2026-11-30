"""Parametrized synthetic and temporary-repository tests for SCHEMAS-v10 checker Part 1."""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import sysconfig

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
        "maps=sorted({l.split()[5] for l in open('/proc/self/maps') "
        "if len(l.split())>=6 and l.split()[5].startswith('/') and os.path.basename(l.split()[5]).startswith('libm.so')}); "
        "print(json.dumps({'roots': r, 'sys_path': list(sys.path), "
        "'version': platform.python_version(), 'libm': maps[0]}))"
    )
    out = subprocess.run(
        [NO_SYMLINK_PYTHON, "-I", "-S", "-B", "-c", code],
        check=True,
        capture_output=True,
        text=True,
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

    # Verify bootstrap_checker_context accepts only stage and deployment_path (no checkout/PATH override)
    import inspect

    sig = inspect.signature(entry.bootstrap_checker_context)
    assert set(sig.parameters.keys()) == {"stage", "deployment_path"}


# ---------------------------------------------------------------------------
# 2. §1 & §12 Strict UTF-8 / JSON / canonical bytes (parametrized counterexamples)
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
        entry.read_strict_json_file(p, role="matrix", require_canonical=require_canonical)
    msg = str(ei.value)
    assert str(tmp_path) not in msg
    assert "secret_k" not in msg


def test_strict_json_valid_unicode_escapes_signed_zero_and_canonical_depth(tmp_path: Path):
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
        p_ok, role="matrix", expected_sha256=sha_ok, require_canonical=True
    )
    assert actual_sha == sha_ok
    assert loaded["emoji"] == "\U0001f600" and loaded["accent"] == "\u00e9"
    assert [type(v) for v in loaded["ints"]] == [int, int, int, int]
    assert [checker.float_bits(v) for v in loaded["floats"]] == [
        checker.float_bits(v) for v in obj_in["floats"]
    ]

    # Parseable deep nesting passes non-canonical parse, rejected during canonical verification
    p_1200 = tmp_path / "deep_1200.json"
    p_1200.write_bytes(b"[" * 1200 + b"0" + b"]" * 1200 + b"\n")
    entry.read_strict_json_file(p_1200, role="matrix", require_canonical=False)
    with pytest.raises(entry.CheckError, match="JSON nesting depth exceeded"):
        entry.read_strict_json_file(p_1200, role="matrix", require_canonical=True)

    # Non-canonical formatting rejected when require_canonical=True
    p_noncanon = tmp_path / "noncanon.json"
    p_noncanon.write_text('{"b": 1, "a": 2}\n', encoding="utf-8")
    with pytest.raises(entry.CheckError, match="non-canonical JSON bytes"):
        entry.read_strict_json_file(p_noncanon, role="matrix", require_canonical=True)

    # require_canonical strict bool
    with pytest.raises(entry.CheckError, match="require_canonical must be bool"):
        entry.read_strict_json_file(p_ok, role="matrix", require_canonical=1)  # type: ignore[arg-type]


def test_utc_and_decimal_validators():
    assert entry.is_valid_utc("2026-11-30T12:34:56.000123+00:00")
    for bad_utc in (
        "2026-11-30T12:34:56Z",
        "2026-11-30T12:34:56+00:00",
        "2026-11-30T23:59:60.000000+00:00",
        "2026-02-30T00:00:00.000000+00:00",
        "2026-11-30T12:34:56.000000+08:00",
    ):
        assert not entry.is_valid_utc(bad_utc)

    for good_dec in ("0", "-0", "0.000001", "1.0", "-1.25E-10", "3.500E+4"):
        assert entry.is_valid_decimal_str(good_dec)
    for bad_dec in ("+1.0", "1e-5", "NaN", "Infinity", ".5", "1.", 1.0):
        assert not entry.is_valid_decimal_str(bad_dec)


# ---------------------------------------------------------------------------
# 3. §1 & §5 Path grammar, StandardLibrary (incl. symlink counterexample) & import_paths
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
    """Explicit counterexample: stdlib traversing a symlink directory must be rejected."""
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
    d1 = tmp_path / "lib1"
    d2 = tmp_path / "lib2"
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


def test_import_paths_python_zip_and_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    d1 = tmp_path / "dir1"
    d1.mkdir()
    absent_zip = tmp_path / "python312.zip"

    # Absent pythonXY.zip passes when sys.path matches
    monkeypatch.setattr(sys, "path", [str(d1), str(absent_zip)])
    assert entry.verify_import_paths([str(d1), str(absent_zip)]) == [str(d1), str(absent_zip)]

    # Order mismatch rejected
    with pytest.raises(entry.CheckError, match="actual sys.path disagrees"):
        entry.verify_import_paths([str(absent_zip), str(d1)])

    # Existing pythonXY.zip file or symlink rejected
    absent_zip.write_bytes(b"zip")
    with pytest.raises(entry.CheckError, match="pythonXY.zip entry must not exist"):
        entry.verify_import_paths([str(d1), str(absent_zip)])
    absent_zip.unlink()
    absent_zip.symlink_to(d1)
    with pytest.raises(entry.CheckError, match="pythonXY.zip entry must not exist"):
        entry.verify_import_paths([str(d1), str(absent_zip)])


# ---------------------------------------------------------------------------
# 4. §5 & §12 VerifiedDirectory, RootId & publish failure residues
# ---------------------------------------------------------------------------

def test_verified_directory_root_id_validation(tmp_path: Path):
    pub_path = tmp_path / "public_out"
    pub_id = _make_root_dir(pub_path, "public_output", nonce="1" * 32)

    with pytest.raises(entry.CheckError, match="purpose mismatch"):
        entry.VerifiedDirectory(
            pub_id["path"],
            expected_purpose="private_evidence",
            expected_root_id_sha256=pub_id["root_id_sha256"],
        )
    with pytest.raises(entry.CheckError, match="SHA-256 mismatch"):
        entry.VerifiedDirectory(
            pub_id["path"],
            expected_purpose="public_output",
            expected_root_id_sha256="0" * 64,
        )

    with entry.VerifiedDirectory(
        pub_id["path"],
        expected_purpose="public_output",
        expected_root_id_sha256=pub_id["root_id_sha256"],
    ) as vdir:
        sha, raw = entry.publish_canonical_json_once(vdir, "ok.json", {"a": 1})
        assert (pub_path / "ok.json").read_bytes() == raw
        assert sha == hashlib.sha256(raw).hexdigest()
        with pytest.raises(entry.CheckError, match="destination already exists"):
            entry.publish_canonical_json_once(vdir, "ok.json", {"a": 2})
        with pytest.raises(entry.CheckError, match="must not contain owner_approved"):
            entry.publish_canonical_json_once(vdir, "no-owner.json", {"owner_approved": False})


def test_publish_prelink_failure_cleans_temp_without_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pub_path = tmp_path / "pub_pre"
    pub_id = _make_root_dir(pub_path, "public_output", nonce="1" * 32)
    with entry.VerifiedDirectory(
        pub_id["path"],
        expected_purpose="public_output",
        expected_root_id_sha256=pub_id["root_id_sha256"],
    ) as vdir:
        def fail_link(*_a, **_kw):
            raise OSError(f"secret_link_err_{tmp_path}")

        monkeypatch.setattr(os, "link", fail_link)
        with pytest.raises(entry.CheckError, match="failed during link") as ei:
            entry.publish_canonical_json_once(vdir, "prelink.json", {"x": 1})
    assert str(tmp_path) not in str(ei.value)
    assert not (pub_path / "prelink.json").exists()
    assert not list(pub_path.glob(".prelink.json.*.partial"))


def test_publish_postlink_unlink_failure_preserves_target_and_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pub_path = tmp_path / "pub_unlink"
    pub_id = _make_root_dir(pub_path, "public_output", nonce="2" * 32)
    with entry.VerifiedDirectory(
        pub_id["path"],
        expected_purpose="public_output",
        expected_root_id_sha256=pub_id["root_id_sha256"],
    ) as vdir:
        monkeypatch.setattr(os, "unlink", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("boom")))
        with pytest.raises(entry.CheckError, match="temporary file cleanup; target may exist"):
            entry.publish_canonical_json_once(vdir, "post-unlink.json", {"x": 2})
    assert (pub_path / "post-unlink.json").exists()
    assert list(pub_path.glob(".post-unlink.json.*.partial"))


def test_publish_postlink_dir_fsync_failure_preserves_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pub_path = tmp_path / "pub_fsync"
    pub_id = _make_root_dir(pub_path, "public_output", nonce="3" * 32)
    orig_fsync = os.fsync
    calls = {"n": 0}

    def fail_second_fsync(fd):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("dir_fsync_boom")
        orig_fsync(fd)

    with entry.VerifiedDirectory(
        pub_id["path"],
        expected_purpose="public_output",
        expected_root_id_sha256=pub_id["root_id_sha256"],
    ) as vdir:
        monkeypatch.setattr(os, "fsync", fail_second_fsync)
        with pytest.raises(entry.CheckError, match="directory fsync; target may exist"):
            entry.publish_canonical_json_once(vdir, "post-fsync.json", {"x": 3})
    assert (pub_path / "post-fsync.json").exists()


def test_publish_dir_swap_leaves_target_in_former_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    swap_path = tmp_path / "swap_pub"
    swap_old = tmp_path / "swap_pub_old"
    swap_id = _make_root_dir(swap_path, "public_output", nonce="4" * 32)
    orig_fsync = os.fsync
    calls = {"n": 0}

    def swap_after_dir_fsync(fd):
        orig_fsync(fd)
        calls["n"] += 1
        if calls["n"] == 2:
            os.rename(swap_path, swap_old)
            os.mkdir(swap_path)

    with entry.VerifiedDirectory(
        swap_id["path"],
        expected_purpose="public_output",
        expected_root_id_sha256=swap_id["root_id_sha256"],
    ) as sdir:
        monkeypatch.setattr(os, "fsync", swap_after_dir_fsync)
        with pytest.raises(entry.CheckError, match="former directory"):
            entry.publish_canonical_json_once(sdir, "swapped.json", {"x": 4})
    assert not (swap_path / "swapped.json").exists()
    assert (swap_old / "swapped.json").exists()


# ---------------------------------------------------------------------------
# 5. §8 Checker environment observation (Python/libm/arch; no NumPy/OpenBLAS)
# ---------------------------------------------------------------------------

def test_checker_environment_verification_positive_and_counterexamples(
    monkeypatch: pytest.MonkeyPatch,
):
    # Use current interpreter's realpath/version/libm to exercise observe_and_verify_checker_environment
    monkeypatch.setattr(sys, "executable", NO_SYMLINK_PYTHON)
    monkeypatch.setattr(platform, "python_version", lambda: str(NO_SYMLINK_PROBE["version"]))

    good_env = {
        "python": {
            "implementation": "cpython",
            "version": NO_SYMLINK_PROBE["version"],
            "executable_sha256": NO_SYMLINK_PYTHON_SHA256,
        },
        "libraries": {"libm": NO_SYMLINK_PROBE["libm_sha256"]},
    }
    good_dep = {
        "runtime": {
            "interpreter": NO_SYMLINK_PYTHON,
            "libraries": {"libm": NO_SYMLINK_PROBE["libm"]},
        }
    }

    # Positive: succeeds even if OMP_NUM_THREADS/OPENBLAS_NUM_THREADS are unset or arbitrary
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
    obs = entry.observe_and_verify_checker_environment(good_env, good_dep)
    assert obs["architecture"] == "x86_64"
    assert obs["python"]["sha256"] == NO_SYMLINK_PYTHON_SHA256
    assert obs["libm"]["sha256"] == NO_SYMLINK_PROBE["libm_sha256"]

    # Wrong interpreter path in deployment
    bad_dep_interp = copy.deepcopy(good_dep)
    bad_dep_interp["runtime"]["interpreter"] = "/usr/bin/python3.11"
    with pytest.raises(entry.CheckError, match="running interpreter disagrees with deployment"):
        entry.observe_and_verify_checker_environment(good_env, bad_dep_interp)

    # Wrong interpreter version
    bad_env_ver = copy.deepcopy(good_env)
    bad_env_ver["python"]["version"] = "3.11.0"
    with pytest.raises(entry.CheckError, match="running version disagrees with expectation"):
        entry.observe_and_verify_checker_environment(bad_env_ver, good_dep)

    # Wrong interpreter SHA-256
    bad_env_sha = copy.deepcopy(good_env)
    bad_env_sha["python"]["executable_sha256"] = "0" * 64
    with pytest.raises(entry.CheckError, match="running interpreter SHA-256 mismatch"):
        entry.observe_and_verify_checker_environment(bad_env_sha, good_dep)

    # Wrong libm SHA-256
    bad_env_libm = copy.deepcopy(good_env)
    bad_env_libm["libraries"]["libm"] = "0" * 64
    with pytest.raises(entry.CheckError, match="libm SHA-256 mismatch"):
        entry.observe_and_verify_checker_environment(bad_env_libm, good_dep)

    # Wrong architecture
    monkeypatch.setattr(platform, "machine", lambda: "aarch64")
    with pytest.raises(entry.CheckError, match="architecture must be x86_64"):
        entry.observe_and_verify_checker_environment(good_env, good_dep)


# ---------------------------------------------------------------------------
# 6. §10 GitPin, repository admission, and 6-command offline Git reader
# ---------------------------------------------------------------------------

def test_git_pin_verification(tmp_path: Path):
    assert entry.verify_git_pin({"executable": REAL_GIT, "sha256": REAL_GIT_SHA256}) == REAL_GIT_SHA256
    with pytest.raises(entry.CheckError, match="SHA-256 mismatch"):
        entry.verify_git_pin({"executable": REAL_GIT, "sha256": "0" * 64})
    with pytest.raises(entry.CheckError, match="executable must be /usr/bin/git"):
        entry.verify_git_pin({"executable": "/bin/git", "sha256": REAL_GIT_SHA256})

    # Helper _resolve_git_in_path rejects shadowing bin dir and empty PATH component
    fake_bin = tmp_path / "fake_bin"
    fake_bin.mkdir()
    fake_git = fake_bin / "git"
    fake_git.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    os.chmod(fake_git, 0o755)
    assert entry._resolve_git_in_path(f"{fake_bin}:/usr/bin:/bin") == f"{fake_bin}/git"
    with pytest.raises(entry.CheckError, match="empty entry in fixed PATH"):
        entry._resolve_git_in_path(":/usr/bin")


@pytest.mark.parametrize(
    ("case_id", "pattern"),
    [
        ("extra_lf", "exact required bytes"),
        ("spaces_not_tab", "exact required bytes"),
        ("extensions_section", "exact required bytes"),
        ("legacy_dotted_section", "exact required bytes"),
        ("format0_config_worktree", "config.worktree: forbidden repository feature"),
        ("shallow", "shallow: forbidden repository feature"),
        ("grafts", "grafts: forbidden repository feature"),
        ("alternates", "alternates: forbidden repository feature"),
        ("http_alternates", "http-alternates: forbidden repository feature"),
        ("promisor", "promisor file rejected"),
        ("loose_replace", "refs.replace: forbidden repository feature"),
        ("packed_replace", "refs/replace found in packed-refs"),
    ],
)
def test_repository_admission_counterexamples(tmp_path: Path, case_id: str, pattern: str):
    repo = tmp_path / f"admit_{case_id}"
    _init_formal_temp_repo(repo)
    # First confirm clean baseline passes
    entry.admit_repository(str(repo))

    cfg = entry.FORMAL_GIT_CONFIG_BYTES
    if case_id == "extra_lf":
        (repo / ".git" / "config").write_bytes(cfg + b"\n")
    elif case_id == "spaces_not_tab":
        (repo / ".git" / "config").write_bytes(cfg.replace(b"\t", b"    "))
    elif case_id == "extensions_section":
        (repo / ".git" / "config").write_bytes(cfg + b"[extensions]\n\tworktreeConfig = true\n")
    elif case_id == "legacy_dotted_section":
        (repo / ".git" / "config").write_bytes(cfg.replace(b'remote "origin"', b"remote.origin"))
    elif case_id == "format0_config_worktree":
        (repo / ".git" / "config.worktree").write_text("[core]\n\tbare = false\n", encoding="utf-8")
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

    with pytest.raises(entry.CheckError, match=pattern):
        entry.admit_repository(str(repo))


def test_offline_git_reader_ancestry_immutability_missing_parent_and_caps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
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

        intro_side, _, _ = reader.verify_immutable_first_parent_addition("side.txt")
        assert intro_side == c_m
        intro_ok, raw_ok, _ = reader.verify_immutable_first_parent_addition("auth/ok.json")
        assert intro_ok == c_f and raw_ok == b'{"ok":true}\n'

        with pytest.raises(entry.CheckError, match="cannot be introduced in root commit"):
            reader.verify_immutable_first_parent_addition("base.txt", allow_root_introduction=False)
        assert reader.verify_immutable_first_parent_addition("base.txt", allow_root_introduction=True)[0] == c_a

        for bad_path in ("bad/mode.txt", "bad/revert.txt", "bad/readd.txt", "bad/oldname.txt"):
            with pytest.raises(entry.CheckError, match="modified, mode-changed, or deleted"):
                reader.verify_immutable_first_parent_addition(bad_path)

        with pytest.raises(entry.CheckError, match="Git command failed"):
            reader.verify_k15_v02_tag_ref()

    # Missing non-first-parent reachable commit fails full-graph check
    obj_path = repo / ".git" / "objects" / c_t[:2] / c_t[2:]
    os.chmod(obj_path, 0o644)
    obj_path.unlink()
    with pytest.raises(entry.CheckError, match="Missing or malformed Git object"):
        entry.StrictOfflineGitReader(str(repo), git_pin=git_pin)

    # Stdout cap enforced
    repo2 = tmp_path / "cap_repo"
    _init_formal_temp_repo(repo2)
    _commit_file(repo2, "big.bin", b"A" * 2048, "big")
    _pin_local_main(repo2)
    monkeypatch.setattr(entry, "GIT_STDOUT_LIMIT", 64)
    with pytest.raises(entry.CheckError, match="exceeded 64 MiB limit"):
        entry.StrictOfflineGitReader(str(repo2), git_pin=git_pin)


def test_decisions_11a_rename_into_path_modes_and_symlink_rejection(tmp_path: Path):
    """Test DECISIONS-11 §4 & DECISIONS-11A N5 (pending owner approval) and N1."""
    repo = tmp_path / "d11a_repo"
    _init_formal_temp_repo(repo)
    git_pin = {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256}

    _commit_file(repo, "root.txt", b"root\n", "root")

    # 1. N5: rename another file into fixed path counts as one addition
    _commit_file(repo, "staging/draft.json", b'{"a":1}\n', "stage draft")
    (repo / "auth").mkdir(exist_ok=True)
    _git(repo, "mv", "staging/draft.json", "auth/renamed_in.json")
    _git(repo, "commit", "-m", "rename into fixed path")
    c_renamed_in = _git(repo, "rev-parse", "HEAD")

    # 2. N5: rename into fixed path, then move away and move back -> rejected
    _commit_file(repo, "staging/draft2.json", b'{"b":2}\n', "stage draft2")
    _git(repo, "mv", "staging/draft2.json", "auth/move_cycle.json")
    _git(repo, "commit", "-m", "rename into move_cycle")
    _git(repo, "mv", "auth/move_cycle.json", "staging/away.json")
    _git(repo, "commit", "-m", "move away")
    _git(repo, "mv", "staging/away.json", "auth/move_cycle.json")
    _git(repo, "commit", "-m", "move back")

    # 3. Mode 100755 accepted if unchanged; changing 100755 -> 100644 rejected
    c_exec_ok = _commit_file(repo, "auth/exec_ok.json", b'{"e":1}\n', "add 755 ok", mode=0o755)
    _commit_file(repo, "auth/exec_changed.json", b'{"e":2}\n', "add 755", mode=0o755)
    _commit_file(repo, "auth/exec_changed.json", b'{"e":2}\n', "chmod 644", mode=0o644)

    # 4. Symlink (mode 120000) introduced at fixed path -> rejected
    sym_path = repo / "auth" / "sym_entry.json"
    sym_path.symlink_to("../root.txt")
    _git(repo, "add", "auth/sym_entry.json")
    _git(repo, "commit", "-m", "add symlink")

    _pin_local_main(repo)

    with entry.StrictOfflineGitReader(str(repo), git_pin=git_pin) as reader:
        intro_ren, raw_ren, _ = reader.verify_immutable_first_parent_addition("auth/renamed_in.json")
        assert intro_ren == c_renamed_in and raw_ren == b'{"a":1}\n'

        with pytest.raises(entry.CheckError, match="modified, mode-changed, or deleted"):
            reader.verify_immutable_first_parent_addition("auth/move_cycle.json")

        intro_755, raw_755, _ = reader.verify_immutable_first_parent_addition("auth/exec_ok.json")
        assert intro_755 == c_exec_ok and raw_755 == b'{"e":1}\n'

        with pytest.raises(entry.CheckError, match="modified, mode-changed, or deleted"):
            reader.verify_immutable_first_parent_addition("auth/exec_changed.json")

        with pytest.raises(entry.CheckError, match="not a regular file"):
            reader.verify_immutable_first_parent_addition("auth/sym_entry.json")


# ---------------------------------------------------------------------------
# 7. End-to-end offline authorization chain, K15 v0.2-final, deployment,
#    and real `-I -S -B` bootstrap (using NO_SYMLINK_PYTHON)
# ---------------------------------------------------------------------------

def _build_end_to_end_temp_repo(tmp_path: Path) -> dict[str, object]:
    repo = tmp_path / "e2e_checkout"
    subprocess.run(
        [REAL_GIT, "clone", "--local", "--no-hardlinks", str(REPO_ROOT), str(repo)],
        check=True,
        capture_output=True,
        env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"},
    )
    (repo / ".git" / "config").write_bytes(entry.FORMAL_GIT_CONFIG_BYTES)
    _git(repo, "checkout", "-B", "main")

    shutil.copy2(Path(entry.__file__), repo / "validation" / "v03_check_fit.py")
    shutil.copy2(Path(checker.__file__), repo / "validation" / "v03_fit_checker.py")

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
        _git(repo, "add", "validation/v03_check_fit.py", "validation/v03_fit_checker.py")
        _git(repo, "commit", "-m", "pin checker part 1")

    tag_commit = _git(repo, "rev-parse", "HEAD")
    _git(repo, "tag", "-a", "v0.3-final", "-m", "synthetic v0.3-final", tag_commit)
    tag_obj = _git(repo, "rev-parse", "--verify", entry.V03_TAG_REF)

    cmp_map = {
        "validation/v03_check_fit.py": hashlib.sha256(
            (repo / "validation" / "v03_check_fit.py").read_bytes()
        ).hexdigest(),
        "validation/v03_fit_checker.py": hashlib.sha256(
            (repo / "validation" / "v03_fit_checker.py").read_bytes()
        ).hexdigest(),
    }

    pub_id = _make_root_dir(tmp_path / "public_root", "public_output", nonce="a" * 32)
    priv_id = _make_root_dir(tmp_path / "private_root", "private_evidence", nonce="b" * 32)
    ext_in = tmp_path / "ext_inputs"
    (ext_in / "hist").mkdir(parents=True)
    (ext_in / "ir").mkdir(parents=True)
    (ext_in / "build").mkdir(parents=True)

    def _make_deployment(stage_name: str, nonce: str) -> tuple[Path, str]:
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
                "numpy_root": str(ext_in / "build" / "numpy_root"),
                "formal_wheel": {"archive": str(ext_in / "build" / "vgpu.whl")},
                "libraries": {"libm": NO_SYMLINK_PROBE["libm"]},
                "standard_library": {"roots": NO_SYMLINK_PROBE["roots"]},
                "import_paths": [str(repo), *NO_SYMLINK_PROBE["sys_path"]],
                "expectation": str(tmp_path / "v03-fit-private-runtime.json"),
                "runtime_expectation_sha256": "4" * 64,
            },
        }
        dep_path = tmp_path / "deployments" / f"v03-{stage_name}-deployment.json"
        dep_sha = _write_canonical(dep_path, dep_obj)
        return dep_path, dep_sha

    mat_dep_path, mat_dep_sha = _make_deployment("matrix", "c" * 32)
    fit_dep_path, fit_dep_sha = _make_deployment("fit", "d" * 32)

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
        "fit_code_sha256": dict(cmp_map),
        "comparison_code_sha256": dict(cmp_map),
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

    pred_auth = {
        **common_ident,
        "status": "prediction_approved",
        "timestamp_utc": "2026-11-30T12:00:00.000000+00:00",
        "outputs": {
            "forecast": entry.STAGE_OUTPUT_NAMES["forecast"],
            "geometry": entry.STAGE_OUTPUT_NAMES["geometry"],
        },
        "release_sha256": "b" * 64,
        "score_approval_sha256": "c" * 64,
        "fit_run": {"path": "v03-fit-run.json", "sha256": "d" * 64},
        "fits": {"path": "v03-fit-bundle.json", "sha256": "e" * 64},
        "stage2_receipt": {"path": "v03-fit-stage2-receipt.json", "sha256": "f" * 64},
        "toolchain_expectation_sha256": "1" * 64,
        "deployments": {"forecast": "2" * 64, "geometry": "3" * 64},
    }
    _commit_file(repo, entry.AUTH_PATHS["prediction"], entry.canonical_json_bytes(pred_auth), "auth pred")

    _pin_local_main(repo)
    _git(repo, "checkout", "--detach", tag_commit)

    return {
        "repo": repo,
        "tag_commit": tag_commit,
        "mat_dep_path": mat_dep_path,
        "mat_dep_sha": mat_dep_sha,
        "matrix_auth": matrix_auth,
    }


def test_e2e_authorizations_k15_deployment_and_isolated_bootstrap(tmp_path: Path):
    ctx = _build_end_to_end_temp_repo(tmp_path)
    repo: Path = ctx["repo"]  # type: ignore[assignment]
    git_pin = {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256}

    # 1. Offline authorization chain + K15 v0.2-final tag ref + deployment
    with entry.StrictOfflineGitReader(str(repo), git_pin=git_pin) as reader:
        k15_tag, k15_commit = reader.verify_k15_v02_tag_ref()
        assert k15_tag == entry.K15_V02_TAG_OBJECT
        assert k15_commit == entry.K15_V02_TAG_COMMIT

        auths = entry.load_verified_authorizations(reader, up_to_stage="prediction")
        assert set(auths.keys()) == {"matrix", "fit", "prediction"}

        dep, pub_dir, priv_dir = entry.load_verified_checker_deployment(
            str(ctx["mat_dep_path"]),
            expected_stage="matrix",
            expected_deployment_sha256=str(ctx["mat_dep_sha"]),
            expected_checkout=str(repo),
        )
        assert dep["stage"] == "matrix"
        pub_dir.close()
        priv_dir.close()

        with pytest.raises(entry.CheckError, match="SHA-256 mismatch"):
            entry.load_verified_checker_deployment(
                str(ctx["mat_dep_path"]),
                expected_stage="matrix",
                expected_deployment_sha256="0" * 64,
                expected_checkout=str(repo),
            )

    # 2. Real isolated `-I -S -B` subprocess bootstrap using NO_SYMLINK_PYTHON
    #    and deriving checkout strictly from module's own __file__ (no entry_file param!)
    runner_code = (
        "import json, sys; "
        "sys.path.insert(0, sys.argv[1]); "
        "from validation import v03_check_fit as entry; "
        "res = entry.bootstrap_checker_context(stage='matrix', deployment_path=sys.argv[2]); "
        "out = {'checkout': res['checkout'], 'verified': sorted(res['verified_modules'].keys()), "
        "'loaded': sorted(sys.modules.keys()), 'arch': res['checker_environment']['architecture']}; "
        "res['private_dir'].close(); res['public_dir'].close(); res['git_reader'].close(); "
        "print(json.dumps(out))"
    )
    proc = subprocess.run(
        [NO_SYMLINK_PYTHON, "-I", "-S", "-B", "-c", runner_code, str(repo), str(ctx["mat_dep_path"])],
        check=True,
        capture_output=True,
        text=True,
    )
    boot = json.loads(proc.stdout)
    assert boot["checkout"] == str(repo)
    assert boot["arch"] == "x86_64"
    assert boot["verified"] == ["validation/v03_check_fit.py", "validation/v03_fit_checker.py"]
    loaded_set = set(boot["loaded"])
    for forbidden in (
        "numpy",
        "torch",
        "triton",
        "virtualgpu",
        "validation.v03_approvals",
        "validation.v03_artifacts",
        "validation.v03_plan",
    ):
        assert forbidden not in loaded_set

    # 3. Authorization mutation counterexample
    _git(repo, "checkout", "main")
    bad_mat = copy.deepcopy(ctx["matrix_auth"])
    bad_mat["timestamp_utc"] = "2026-11-30T10:00:01.000000+00:00"
    _commit_file(repo, entry.AUTH_PATHS["matrix"], entry.canonical_json_bytes(bad_mat), "mutate matrix auth")
    _pin_local_main(repo)
    _git(repo, "checkout", "--detach", str(ctx["tag_commit"]))
    with entry.StrictOfflineGitReader(str(repo), git_pin=git_pin) as reader:
        with pytest.raises(entry.CheckError, match="modified, mode-changed, or deleted"):
            entry.load_verified_authorizations(reader, up_to_stage="matrix")


# ---------------------------------------------------------------------------
# 8. §6 Strict v10 Stage 1 & Stage 2 receipt schema validation (parametrized)
# ---------------------------------------------------------------------------

def _sample_identity() -> dict:
    return {
        "revision": "1" * 40,
        "tag_object": "2" * 40,
        "build": {
            "commit": "1" * 40,
            "dirty": False,
            "result_class": "formal",
            "wheel_sha256": "3" * 64,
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
        "authorization": {
            "path": entry.AUTH_PATHS["matrix"],
            "commit": "a" * 40,
            "sha256": "b" * 64,
        },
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
        "authorization": {
            "path": entry.AUTH_PATHS["fit"],
            "commit": "a" * 40,
            "sha256": "b" * 64,
        },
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
            "gemm": {
                "class_a": {"pass": True, "checked_rows": 3612, "failures": []},
                "class_b": _sample_b_result("gemm"),
            },
            "attention": {
                "class_a": {"pass": True, "checked_rows": 1128, "failures": []},
                "class_b": _sample_b_result("attention"),
            },
        },
    }


def test_v10_receipts_valid_pass_and_fail_shapes():
    s1 = _base_stage1_receipt()
    entry.validate_stage1_receipt(s1)
    s1_cov = copy.deepcopy(s1)
    s1_cov["status"] = "FAIL"
    s1_cov["families"]["gemm"]["pass"] = False
    s1_cov["families"]["gemm"]["failures"] = [{"rule": "coverage", "row_index": None, "field": None}]
    entry.validate_stage1_receipt(s1_cov)

    s2 = _base_stage2_receipt()
    entry.validate_stage2_receipt(s2)
    s2_arith = copy.deepcopy(s2)
    s2_arith["status"] = "FAIL"
    s2_arith["families"]["gemm"]["class_b"]["pass"] = False
    s2_arith["families"]["gemm"]["class_b"]["failures"] = [
        {"rule": "arithmetic", "row_index": 5, "field": None}
    ]
    s2_arith["families"]["gemm"]["class_b"]["maxima"]["e"] = None
    entry.validate_stage2_receipt(s2_arith)


@pytest.mark.parametrize(
    ("case_id", "pattern"),
    [
        ("s1_coverage_plus_value", "sole record"),
        ("s1_leading_zero_index", "invalid value field"),
        ("s1_owner_approved", "object keys do not match exact schema"),
        ("s1_wrong_checked_rows", "must equal 3612"),
        ("s1_status_mismatch", "disagrees with family pass flags"),
        ("s2_arith_nonnull_e", "null maxima.e"),
        ("s2_unsorted_failures", "strictly sorted"),
        ("s2_zero_e_with_worst_row", "must be null when maxima.e is zero"),
        ("s2_disallowed_rule", "disallowed failure rule"),
    ],
)
def test_v10_receipt_counterexamples(case_id: str, pattern: str):
    if case_id.startswith("s1_"):
        rec = _base_stage1_receipt()
        if case_id == "s1_coverage_plus_value":
            rec["status"] = "FAIL"
            rec["families"]["gemm"]["pass"] = False
            rec["families"]["gemm"]["failures"] = [
                {"rule": "coverage", "row_index": None, "field": None},
                {"rule": "value", "row_index": 0, "field": "measured_ns"},
            ]
        elif case_id == "s1_leading_zero_index":
            rec["status"] = "FAIL"
            rec["families"]["gemm"]["pass"] = False
            rec["families"]["gemm"]["failures"] = [
                {"rule": "value", "row_index": 0, "field": "tile.values[01]"}
            ]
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
        if case_id == "s2_arith_nonnull_e":
            rec["status"] = "FAIL"
            rec["families"]["gemm"]["class_b"]["pass"] = False
            rec["families"]["gemm"]["class_b"]["failures"] = [
                {"rule": "arithmetic", "row_index": 5, "field": None}
            ]
        elif case_id == "s2_unsorted_failures":
            rec["status"] = "FAIL"
            rec["families"]["gemm"]["class_b"]["pass"] = False
            rec["families"]["gemm"]["class_b"]["failures"] = [
                {"rule": "B_c", "row_index": None, "field": "coefficients.intercept"},
                {"rule": "B_a", "row_index": None, "field": "coefficients.center[0]"},
            ]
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
            rec["families"]["gemm"]["class_b"]["failures"] = [
                {"rule": "parameters", "row_index": None, "field": None}
            ]
        with pytest.raises(entry.CheckError, match=pattern):
            entry.validate_stage2_receipt(rec)

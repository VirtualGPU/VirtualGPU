"""Synthetic and temporary-repository tests for SCHEMAS-v10 independent checker Part 1."""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from validation import v03_check_fit as entry
from validation import v03_fit_checker as checker


REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_GIT = "/usr/bin/git"
REAL_GIT_SHA256 = hashlib.sha256(Path(REAL_GIT).read_bytes()).hexdigest()


def _git(repo: Path, *args: str, env_extra: dict[str, str] | None = None) -> str:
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
    if env_extra:
        env.update(env_extra)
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
# 1. Static isolation: stdlib-only, no forbidden imports, no except Exception,
#    no fake formal stage1/2 publish entries
# ---------------------------------------------------------------------------

def test_static_isolation_and_no_fake_formal_entries():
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

    # No fake formal comparison entries exposed in Part 1
    assert not hasattr(entry, "evaluate_and_publish_stage1")
    assert not hasattr(entry, "evaluate_and_publish_stage2")


# ---------------------------------------------------------------------------
# 2. §1 & §12 Strict UTF-8 / JSON / canonical bytes / UTC / Decimal
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("require_canonical", [True, False])
def test_strict_json_all_v10_encoding_and_syntax_counterexamples(
    tmp_path: Path, require_canonical: bool
):
    bad_bytes_cases = [
        ("utf8_bom", b"\xef\xbb\xbf{\"a\":1}\n", "UTF-8 BOM"),
        ("utf16le_bom", '{"a":1}\n'.encode("utf-16"), "invalid UTF-8"),
        ("utf16be_bom", b"\xfe\xff" + '{"a":1}\n'.encode("utf-16-be"), "invalid UTF-8"),
        ("utf16le_nobom", b'{\x00"\x00a\x00"\x00:\x001\x00}\x00', "invalid JSON|invalid UTF-8"),
        ("utf16be_nobom", '{"a":1}\n'.encode("utf-16-be"), "invalid JSON|invalid UTF-8"),
        ("utf32le_bom", '{"a":1}\n'.encode("utf-32"), "invalid UTF-8"),
        ("utf32be_bom", b"\x00\x00\xfe\xff" + '{"a":1}\n'.encode("utf-32-be"), "invalid UTF-8"),
        ("utf32be_nobom", '{"a":1}\n'.encode("utf-32-be"), "invalid JSON|invalid UTF-8"),
        ("raw_surrogate", b'{"a":"\xed\xa0\x80"}\n', "invalid UTF-8"),
        ("overlong_utf8", b'{"a":"\xc0\xaf"}\n', "invalid UTF-8"),
        ("truncated_utf8", b'{"a":"\xe2\x82"}\n', "invalid UTF-8"),
        ("invalid_utf8", b'{"a":"\xff"}\n', "invalid UTF-8"),
        ("dup_key", b'{"secret_k":1,"secret_k":2}\n', "Duplicate JSON key"),
        ("nan", b'{"secret_k":NaN}\n', "Non-standard JSON constant"),
        ("pos_inf", b'{"secret_k":Infinity}\n', "Non-standard JSON constant"),
        ("neg_inf", b'{"secret_k":-Infinity}\n', "Non-standard JSON constant"),
        ("pos_overflow", b'{"secret_k":1e999}\n', "Non-finite JSON float"),
        ("neg_overflow", b'{"secret_k":-1e999}\n', "Non-finite JSON float"),
        ("huge_int", b'{"secret_k":' + (b"9" * 5000) + b"}\n", "invalid JSON numeric value"),
        ("deep_list", b"[" * 10000 + b"0" + b"]" * 10000 + b"\n", "JSON nesting depth exceeded"),
        ("deep_obj", b'{"secret_k":' * 10000 + b"0" + b"}" * 10000 + b"\n", "JSON nesting depth exceeded"),
    ]
    for name, payload, pattern in bad_bytes_cases:
        p = tmp_path / f"{name}_{require_canonical}.json"
        p.write_bytes(payload)
        with pytest.raises(entry.CheckError, match=pattern) as ei:
            entry.read_strict_json_file(p, role="matrix", require_canonical=require_canonical)
        msg = str(ei.value)
        assert str(tmp_path) not in msg
        assert "secret_k" not in msg

    # Valid JSON Unicode escapes, int/float preservation, and signed zero
    obj_in = {
        "emoji": "\U0001f600",
        "accent": "\u00e9",
        "ints": [0, -7, 30, 2**62],
        "floats": [0.0, -0.0, 1.5, -1e308, 5e-324],
    }
    p_ok = tmp_path / f"ok_{require_canonical}.json"
    if require_canonical:
        sha_ok = _write_canonical(p_ok, obj_in)
        assert b"\\u00e9" in p_ok.read_bytes()
    else:
        raw_ok = (json.dumps(obj_in, indent=2, ensure_ascii=True) + "\n").encode("utf-8")
        p_ok.write_bytes(raw_ok)
        sha_ok = hashlib.sha256(raw_ok).hexdigest()

    loaded, actual_sha, _ = entry.read_strict_json_file(
        p_ok, role="matrix", expected_sha256=sha_ok, require_canonical=require_canonical
    )
    assert actual_sha == sha_ok
    assert loaded["emoji"] == "\U0001f600" and loaded["accent"] == "\u00e9"
    assert [type(v) for v in loaded["ints"]] == [int, int, int, int]
    assert [checker.float_bits(v) for v in loaded["floats"]] == [
        checker.float_bits(v) for v in obj_in["floats"]
    ]

    # Parseable deep nesting rejected during canonical verification
    p_1200 = tmp_path / "deep_1200.json"
    p_1200.write_bytes(b"[" * 1200 + b"0" + b"]" * 1200 + b"\n")
    entry.read_strict_json_file(p_1200, role="matrix", require_canonical=False)
    with pytest.raises(entry.CheckError, match="JSON nesting depth exceeded"):
        entry.read_strict_json_file(p_1200, role="matrix", require_canonical=True)

    # require_canonical strict bool
    for bad_bool in (1, 0, None, "true"):
        with pytest.raises(entry.CheckError, match="require_canonical must be bool"):
            entry.read_strict_json_file(p_ok, role="matrix", require_canonical=bad_bool)  # type: ignore[arg-type]


def test_utc_and_decimal_validators():
    assert entry.is_valid_utc("2026-11-30T12:34:56.000123+00:00")
    for bad_utc in (
        "2026-11-30T12:34:56Z",
        "2026-11-30T12:34:56+00:00",
        "2026-11-30T23:59:60.000000+00:00",  # leap second
        "2026-02-30T00:00:00.000000+00:00",  # invalid date
        "2026-11-30T12:34:56.000000+08:00",  # non-UTC
    ):
        assert not entry.is_valid_utc(bad_utc)

    for good_dec in ("0", "-0", "0.000001", "1.0", "-1.25E-10", "3.500E+4"):
        assert entry.is_valid_decimal_str(good_dec)
    for bad_dec in ("+1.0", "1e-5", "NaN", "Infinity", ".5", "1.", 1.0):
        assert not entry.is_valid_decimal_str(bad_dec)


# ---------------------------------------------------------------------------
# 3. §1 & §5 Path grammar, StandardLibrary, import_paths counterexamples
# ---------------------------------------------------------------------------

def test_private_path_grammar_and_stdlib_import_path_checks(tmp_path: Path):
    # Accepted: dot-prefixed and internal plus/minus
    assert entry.validate_private_abs_path("/tmp/.v03-root-id.json") == ("tmp", ".v03-root-id.json")
    assert entry.validate_private_abs_path("/opt/a+b-c/v1.0_x") == ("opt", "a+b-c", "v1.0_x")

    # Rejected: normalization bypasses, leading +/-, non-ASCII, whitespace, control chars
    for bad in (
        "",
        "/",
        "relative/path",
        "//double/lead",
        "/trailing/slash/",
        "/a//b",
        "/a/./b",
        "/a/../b",
        "/a/+leadplus",
        "/a/-leadminus",
        "/a/has space",
        "/a/non_ascii_\u00e9",
        "/a/nul\x00byte",
        "/a/back\\slash",
    ):
        with pytest.raises(entry.CheckError):
            entry.validate_private_abs_path(bad)

    # StandardLibrary counterexamples
    d1 = tmp_path / "lib1"
    d2 = tmp_path / "lib2"
    d1.mkdir()
    d2.mkdir()
    assert entry.verify_standard_library({"roots": [str(d1), str(d2)]}, observed_roots=[str(d1), str(d2)]) == [
        str(d1),
        str(d2),
    ]
    # Repeated, reordered, count mismatch, missing
    with pytest.raises(entry.CheckError, match="duplicate"):
        entry.verify_standard_library({"roots": [str(d1), str(d1)]}, observed_roots=[str(d1), str(d1)])
    with pytest.raises(entry.CheckError, match="mismatch"):
        entry.verify_standard_library({"roots": [str(d2), str(d1)]}, observed_roots=[str(d1), str(d2)])
    with pytest.raises(entry.CheckError, match="mismatch"):
        entry.verify_standard_library({"roots": [str(d1)]}, observed_roots=[str(d1), str(d2)])
    with pytest.raises(entry.CheckError):
        entry.verify_standard_library(
            {"roots": [str(tmp_path / "missing")]}, observed_roots=[str(tmp_path / "missing")]
        )

    # Same approved & observed symlink AND symlinked ancestor must both reject
    sym_leaf = tmp_path / "sym_lib"
    sym_leaf.symlink_to(d1)
    with pytest.raises(entry.CheckError):
        entry.verify_standard_library({"roots": [str(sym_leaf)]}, observed_roots=[str(sym_leaf)])

    real_anc = tmp_path / "real_anc"
    (real_anc / "sub").mkdir(parents=True)
    sym_anc = tmp_path / "sym_anc"
    sym_anc.symlink_to(real_anc)
    with pytest.raises(entry.CheckError):
        entry.verify_standard_library(
            {"roots": [str(sym_anc / "sub")]}, observed_roots=[str(sym_anc / "sub")]
        )

    # site-packages / dist-packages themselves or descendants rejected
    for pkg_dir in (
        tmp_path / "site-packages",
        tmp_path / "site-packages" / "child",
        tmp_path / "dist-packages",
        tmp_path / "dist-packages" / "child",
    ):
        pkg_dir.mkdir(parents=True, exist_ok=True)
        with pytest.raises(entry.CheckError, match="site-packages/dist-packages"):
            entry.verify_standard_library({"roots": [str(pkg_dir)]}, observed_roots=[str(pkg_dir)])

    # import_paths: absent pythonXY.zip allowed, existing file or symlink rejected
    absent_zip = tmp_path / "python312.zip"
    assert entry.verify_import_paths([str(d1), str(absent_zip)], actual_sys_path=[str(d1), str(absent_zip)]) == [
        str(d1),
        str(absent_zip),
    ]
    absent_zip.write_bytes(b"zip")
    with pytest.raises(entry.CheckError, match="pythonXY.zip"):
        entry.verify_import_paths([str(d1), str(absent_zip)], actual_sys_path=[str(d1), str(absent_zip)])
    absent_zip.unlink()
    absent_zip.symlink_to(d1)
    with pytest.raises(entry.CheckError, match="pythonXY.zip"):
        entry.verify_import_paths([str(d1), str(absent_zip)], actual_sys_path=[str(d1), str(absent_zip)])


# ---------------------------------------------------------------------------
# 4. §5 & §12 VerifiedDirectory, RootId & publish failure residues
# ---------------------------------------------------------------------------

def test_verified_directory_root_id_and_publish_failure_residues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pub_path = tmp_path / "public_out"
    pub_id = _make_root_dir(pub_path, "public_output", nonce="1" * 32)

    # Wrong purpose or digest rejected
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
        # Normal write-once publish
        sha, raw = entry.publish_canonical_json_once(vdir, "ok.json", {"a": 1})
        assert (pub_path / "ok.json").read_bytes() == raw
        assert sha == hashlib.sha256(raw).hexdigest()

        # Existing destination rejected without overwrite
        with pytest.raises(entry.CheckError, match="already exists"):
            entry.publish_canonical_json_once(vdir, "ok.json", {"a": 2})
        assert (pub_path / "ok.json").read_bytes() == raw

        # owner_approved rejected
        with pytest.raises(entry.CheckError, match="owner_approved"):
            entry.publish_canonical_json_once(vdir, "no-owner.json", {"owner_approved": True})

        # Pre-link failure (os.link error): cleans temp file, leaves no target, no path leak
        def fail_link(*_a, **_kw):
            raise OSError(f"secret_link_err_{tmp_path}")

        with monkeypatch.context() as mp:
            mp.setattr(os, "link", fail_link)
            with pytest.raises(entry.CheckError, match="failed during link") as ei:
                entry.publish_canonical_json_once(vdir, "prelink-fail.json", {"x": 1})
        assert str(tmp_path) not in str(ei.value)
        assert not (pub_path / "prelink-fail.json").exists()
        assert not list(pub_path.glob(".prelink-fail.json.*.partial"))

        # Post-link failure 1: unlink(tmp) fails -> target IS visible AND temp residue preserved
        def fail_unlink(*_a, **_kw):
            raise OSError("unlink_boom")

        with monkeypatch.context() as mp:
            mp.setattr(os, "unlink", fail_unlink)
            with pytest.raises(entry.CheckError, match="target may exist"):
                entry.publish_canonical_json_once(vdir, "post-unlink-fail.json", {"x": 2})
        assert (pub_path / "post-unlink-fail.json").exists()
        assert list(pub_path.glob(".post-unlink-fail.json.*.partial"))

        # Post-link failure 2: dir fsync fails -> target IS visible, NOT deleted
        orig_fsync = os.fsync
        calls = {"n": 0}

        def fail_dir_fsync(fd):
            calls["n"] += 1
            if calls["n"] == 2:
                raise OSError("dir_fsync_boom")
            orig_fsync(fd)

        with monkeypatch.context() as mp:
            mp.setattr(os, "fsync", fail_dir_fsync)
            with pytest.raises(entry.CheckError, match="target may exist"):
                entry.publish_canonical_json_once(vdir, "post-fsync-fail.json", {"x": 3})
        assert (pub_path / "post-fsync-fail.json").exists()

    # Post-link failure 3: parent directory replaced mid-publish -> target remains in former dir
    swap_path = tmp_path / "swap_pub"
    swap_old = tmp_path / "swap_pub_old"
    swap_id = _make_root_dir(swap_path, "public_output", nonce="2" * 32)
    with entry.VerifiedDirectory(
        swap_id["path"],
        expected_purpose="public_output",
        expected_root_id_sha256=swap_id["root_id_sha256"],
    ) as sdir:
        orig_fsync = os.fsync
        calls = {"n": 0}

        def swap_after_dir_fsync(fd):
            orig_fsync(fd)
            calls["n"] += 1
            if calls["n"] == 2:
                os.rename(swap_path, swap_old)
                os.mkdir(swap_path)

        with monkeypatch.context() as mp:
            mp.setattr(os, "fsync", swap_after_dir_fsync)
            with pytest.raises(entry.CheckError, match="former directory"):
                entry.publish_canonical_json_once(sdir, "swapped.json", {"x": 4})
    assert not (swap_path / "swapped.json").exists()
    assert (swap_old / "swapped.json").exists()


# ---------------------------------------------------------------------------
# 5. §10 Repository admission, GitPin & 6-command offline Git reader
# ---------------------------------------------------------------------------

def test_git_pin_and_repository_admission_counterexamples(tmp_path: Path):
    # GitPin valid & invalid
    assert entry.verify_git_pin(
        {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256}, fixed_path_env="/usr/bin:/bin"
    ) == REAL_GIT_SHA256
    with pytest.raises(entry.CheckError, match="SHA-256 mismatch"):
        entry.verify_git_pin(
            {"executable": REAL_GIT, "sha256": "0" * 64}, fixed_path_env="/usr/bin:/bin"
        )
    with pytest.raises(entry.CheckError, match="executable must be /usr/bin/git"):
        entry.verify_git_pin(
            {"executable": "/bin/git", "sha256": REAL_GIT_SHA256}, fixed_path_env="/usr/bin:/bin"
        )
    fake_bin = tmp_path / "fake_bin"
    fake_bin.mkdir()
    fake_git = fake_bin / "git"
    fake_git.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    os.chmod(fake_git, 0o755)
    with pytest.raises(entry.CheckError, match="does not resolve git to /usr/bin/git"):
        entry.verify_git_pin(
            {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256},
            fixed_path_env=f"{fake_bin}:/usr/bin:/bin",
        )

    # Repository admission: valid baseline
    repo = tmp_path / "admit_repo"
    _init_formal_temp_repo(repo)
    entry.admit_repository(str(repo))

    # Bad .git/config (extra byte, space instead of tab, legacy dotted section)
    orig_cfg = entry.FORMAL_GIT_CONFIG_BYTES
    for bad_cfg in (
        orig_cfg + b"\n",
        orig_cfg.replace(b"\t", b"    "),
        orig_cfg + b"[extensions]\n\tworktreeConfig = true\n",
        orig_cfg.replace(b'remote "origin"', b"remote.origin"),
    ):
        (repo / ".git" / "config").write_bytes(bad_cfg)
        with pytest.raises(entry.CheckError, match="exact required bytes"):
            entry.admit_repository(str(repo))
    (repo / ".git" / "config").write_bytes(orig_cfg)

    # Format-0 counterexample: config is exact format 0, but config.worktree exists
    wt_cfg = repo / ".git" / "config.worktree"
    wt_cfg.write_text("[core]\n\tbare = false\n", encoding="utf-8")
    with pytest.raises(entry.CheckError, match="config.worktree"):
        entry.admit_repository(str(repo))
    wt_cfg.unlink()

    # shallow, info/grafts, alternates, http-alternates, promisor, refs/replace (loose & packed)
    bad_files = [
        (repo / ".git" / "shallow", b"0" * 40 + b"\n"),
        (repo / ".git" / "info" / "grafts", b"0" * 40 + b"\n"),
        (repo / ".git" / "objects" / "info" / "alternates", b"/tmp/other\n"),
        (repo / ".git" / "objects" / "info" / "http-alternates", b"https://example.com\n"),
        (repo / ".git" / "objects" / "pack" / "pack-test.promisor", b""),
        (repo / ".git" / "refs" / "replace" / ("a" * 40), b"b" * 40 + b"\n"),
    ]
    for fpath, data in bad_files:
        fpath.parent.mkdir(parents=True, exist_ok=True)
        fpath.write_bytes(data)
        with pytest.raises(entry.CheckError, match="forbidden repository feature|promisor file rejected"):
            entry.admit_repository(str(repo))
        fpath.unlink()
        if fpath.parent.name == "replace":
            fpath.parent.rmdir()

    packed = repo / ".git" / "packed-refs"
    packed.write_bytes(f"{'a' * 40} refs/replace/{'b' * 40}\n".encode("ascii"))
    with pytest.raises(entry.CheckError, match="packed-refs"):
        entry.admit_repository(str(repo))
    packed.unlink()
    entry.admit_repository(str(repo))


def test_offline_git_reader_history_ancestry_immutability_and_caps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    repo = tmp_path / "hist_repo"
    _init_formal_temp_repo(repo)
    git_pin = {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256}

    # Root commit A
    c_a = _commit_file(repo, "base.txt", b"root\n", "root A")

    # Side branch with tag T merged as M's second parent (A -> M -> F, with T as M's second parent)
    _git(repo, "checkout", "-b", "side")
    c_t = _commit_file(repo, "side.txt", b"side\n", "tag T on side")
    _git(repo, "checkout", "main")
    _git(repo, "merge", "--no-ff", "side", "-m", "merge M")
    c_m = _git(repo, "rev-parse", "HEAD")

    # Immutable addition on first-parent main (F)
    c_f = _commit_file(repo, "auth/ok.json", b'{"ok":true}\n', "add auth F")

    # Mode-only change (100644 -> 100755)
    _commit_file(repo, "bad/mode.txt", b"m\n", "add mode")
    _commit_file(repo, "bad/mode.txt", b"m\n", "chmod mode", mode=0o755)

    # Edit-then-revert (final bytes match original!)
    _commit_file(repo, "bad/revert.txt", b"v1\n", "add revert")
    _commit_file(repo, "bad/revert.txt", b"v2\n", "edit revert")
    _commit_file(repo, "bad/revert.txt", b"v1\n", "revert back to v1")

    # Delete-then-readd
    _commit_file(repo, "bad/readd.txt", b"r\n", "add readd")
    _git(repo, "rm", "bad/readd.txt")
    _git(repo, "commit", "-m", "rm readd")
    _commit_file(repo, "bad/readd.txt", b"r\n", "readd")

    # Rename endpoint
    _commit_file(repo, "bad/oldname.txt", b"x\n", "add oldname")
    _git(repo, "mv", "bad/oldname.txt", "bad/newname.txt")
    _git(repo, "commit", "-m", "rename")

    # Dirty / ignored file check
    main_tip = _pin_local_main(repo)
    (repo / ".gitignore").write_text("ignored.tmp\n", encoding="utf-8")
    (repo / "ignored.tmp").write_text("secret\n", encoding="utf-8")
    with pytest.raises(entry.CheckError, match="not clean"):
        entry.StrictOfflineGitReader(str(repo), git_pin=git_pin, fixed_path_env="/usr/bin:/bin")
    (repo / "ignored.tmp").unlink()
    (repo / ".gitignore").unlink()

    with entry.StrictOfflineGitReader(
        str(repo), git_pin=git_pin, fixed_path_env="/usr/bin:/bin"
    ) as reader:
        assert reader.main_pin == main_tip
        # Second-parent tag T is a valid strict ancestor of F (not on first-parent chain!)
        assert reader.is_ancestor(c_t, c_f, strict=True)
        assert not reader.is_ancestor(c_f, c_t, strict=True)
        assert not reader.is_ancestor(c_t, c_t, strict=True)
        assert reader.is_ancestor(c_t, c_t, strict=False)
        with pytest.raises(entry.CheckError, match="not on the first-parent"):
            reader.first_parent_position(c_t)

        # Merge introduction records M (on first-parent main), not side commit T
        intro_side, _, _ = reader.verify_immutable_first_parent_addition("side.txt")
        assert intro_side == c_m

        # Normal immutable addition succeeds
        intro_ok, raw_ok, _ = reader.verify_immutable_first_parent_addition("auth/ok.json")
        assert intro_ok == c_f and raw_ok == b'{"ok":true}\n'

        # Root commit rejected unless allow_root_introduction=True
        with pytest.raises(entry.CheckError, match="root commit"):
            reader.verify_immutable_first_parent_addition("base.txt", allow_root_introduction=False)
        intro_root, _, _ = reader.verify_immutable_first_parent_addition(
            "base.txt", allow_root_introduction=True
        )
        assert intro_root == c_a

        # Mode-only, edit-then-revert, delete-then-readd, and rename source all rejected
        for bad_path in ("bad/mode.txt", "bad/revert.txt", "bad/readd.txt", "bad/oldname.txt"):
            with pytest.raises(entry.CheckError):
                reader.verify_immutable_first_parent_addition(bad_path)

        # K15 v0.2-final missing -> fails
        with pytest.raises(entry.CheckError):
            reader.verify_k15_v02_tag_ref()

    # Missing non-first-parent reachable commit must fail full-graph verification
    obj_path = repo / ".git" / "objects" / c_t[:2] / c_t[2:]
    os.chmod(obj_path, 0o644)
    obj_path.unlink()
    with pytest.raises(entry.CheckError):
        entry.StrictOfflineGitReader(str(repo), git_pin=git_pin, fixed_path_env="/usr/bin:/bin")

    # Test stdout cap enforcement via tight limit on a clean repo
    repo2 = tmp_path / "cap_repo"
    _init_formal_temp_repo(repo2)
    _commit_file(repo2, "big.bin", b"A" * 2048, "big")
    _pin_local_main(repo2)
    with monkeypatch.context() as mp:
        mp.setattr(entry, "GIT_STDOUT_LIMIT", 64)
        with pytest.raises(entry.CheckError, match="exceeded 64 MiB"):
            entry.StrictOfflineGitReader(str(repo2), git_pin=git_pin, fixed_path_env="/usr/bin:/bin")


# ---------------------------------------------------------------------------
# 6. End-to-end offline authorization chain, K15 v0.2-final, deployment,
#    and real `python3 -I -S -B` bootstrap module-loading test
# ---------------------------------------------------------------------------

def _build_end_to_end_temp_repo(tmp_path: Path) -> dict[str, object]:
    """Clone local repo offline into tmp_path so real scope commit and v0.2-final tag exist."""
    repo = tmp_path / "e2e_checkout"
    subprocess.run(
        [REAL_GIT, "clone", "--local", "--no-hardlinks", str(REPO_ROOT), str(repo)],
        check=True,
        capture_output=True,
        env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"},
    )
    (repo / ".git" / "config").write_bytes(entry.FORMAL_GIT_CONFIG_BYTES)

    # Ensure we are on a branch starting from current HEAD (which has real scope commit & v0.2-final)
    _git(repo, "checkout", "-B", "main")

    # Copy our updated validation/v03_check_fit.py into the temp checkout so tag blobs match
    shutil.copy2(Path(entry.__file__), repo / "validation" / "v03_check_fit.py")
    shutil.copy2(Path(checker.__file__), repo / "validation" / "v03_fit_checker.py")

    # Add synthetic execution registration and v03-fit-environment.json before tag
    exec_bytes = b"# Synthetic execution registration\n"
    exec_sha = hashlib.sha256(exec_bytes).hexdigest()
    exec_commit = _commit_file(repo, entry.EXECUTION_REGISTRATION_PATH, exec_bytes, "add execution reg")

    env_obj = {
        "git": {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256},
        "python": {"implementation": "cpython", "version": "3.12.3", "executable_sha256": "1" * 64},
        "numpy": {"version": "2.5.5", "wheel_sha256": "2" * 64},
        "libraries": {"libm": "3" * 64},
        "openblas_version": "0.3.34.237.2",
        "threads": {"openblas": 1, "omp_num_threads_env": "1"},
    }
    env_raw = entry.canonical_json_bytes(env_obj)
    env_sha = hashlib.sha256(env_raw).hexdigest()
    _commit_file(repo, "validation/v03-fit-environment.json", env_raw, "add fit env expectation")

    # Also commit updated checker files if modified relative to HEAD
    status = _git(repo, "status", "--porcelain")
    if status:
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

    # Provision public_output, private_evidence, and external input roots outside checkout
    pub_id = _make_root_dir(tmp_path / "public_root", "public_output", nonce="a" * 32)
    priv_id = _make_root_dir(tmp_path / "private_root", "private_evidence", nonce="b" * 32)
    ext_in = tmp_path / "ext_inputs"
    (ext_in / "hist").mkdir(parents=True)
    (ext_in / "ir").mkdir(parents=True)
    (ext_in / "build").mkdir(parents=True)

    # Query actual -I -S -B stdlib roots & sys.path from this interpreter
    probe_code = (
        "import json, sys, sysconfig; "
        "s=sysconfig.get_path('stdlib'); p=sysconfig.get_path('platstdlib'); "
        "r=[]; "
        "[r.append(x) for x in (s, p, p+'/lib-dynload') if x not in r]; "
        "print(json.dumps({'roots': r, 'sys_path': list(sys.path)}))"
    )
    probe_out = subprocess.run(
        [sys.executable, "-I", "-S", "-B", "-c", probe_code],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    probe = json.loads(probe_out)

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
                "interpreter": sys.executable,
                "numpy_wheel": str(ext_in / "build" / "numpy.whl"),
                "numpy_root": str(ext_in / "build" / "numpy_root"),
                "formal_wheel": {"archive": str(ext_in / "build" / "vgpu.whl")},
                "libraries": {"libm": "/lib/x86_64-linux-gnu/libm.so.6"},
                "standard_library": {"roots": probe["roots"]},
                "import_paths": [str(repo), *probe["sys_path"]],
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
        "tag_obj": tag_obj,
        "mat_dep_path": mat_dep_path,
        "mat_dep_sha": mat_dep_sha,
        "fit_dep_path": fit_dep_path,
        "fit_dep_sha": fit_dep_sha,
        "matrix_auth": matrix_auth,
    }


def test_e2e_authorizations_k15_deployment_and_isolated_bootstrap(tmp_path: Path):
    ctx = _build_end_to_end_temp_repo(tmp_path)
    repo: Path = ctx["repo"]  # type: ignore[assignment]
    git_pin = {"executable": REAL_GIT, "sha256": REAL_GIT_SHA256}

    # 1. Verify full offline authorization chain + K15 v0.2-final tag ref
    with entry.StrictOfflineGitReader(
        str(repo), git_pin=git_pin, fixed_path_env="/usr/bin:/bin"
    ) as reader:
        k15_tag, k15_commit = reader.verify_k15_v02_tag_ref()
        assert k15_tag == entry.K15_V02_TAG_OBJECT
        assert k15_commit == entry.K15_V02_TAG_COMMIT

        auths = entry.load_verified_authorizations(reader, up_to_stage="prediction")
        assert set(auths.keys()) == {"matrix", "fit", "prediction"}

        # Deployment verification (valid)
        dep, pub_dir, priv_dir = entry.load_verified_checker_deployment(
            str(ctx["mat_dep_path"]),
            expected_stage="matrix",
            expected_deployment_sha256=str(ctx["mat_dep_sha"]),
            expected_checkout=str(repo),
        )
        assert dep["stage"] == "matrix"
        pub_dir.close()
        priv_dir.close()

        # Deployment SHA mismatch rejected before trusting any path
        with pytest.raises(entry.CheckError, match="SHA-256 mismatch"):
            entry.load_verified_checker_deployment(
                str(ctx["mat_dep_path"]),
                expected_stage="matrix",
                expected_deployment_sha256="0" * 64,
                expected_checkout=str(repo),
            )

    # 2. Real isolated `-I -S -B` subprocess bootstrap & actual loaded module check
    runner_code = (
        "import json, sys; "
        "sys.path.insert(0, sys.argv[1]); "
        "from validation import v03_check_fit as entry; "
        "res = entry.bootstrap_checker_context("
        "stage='matrix', deployment_path=sys.argv[2], entry_file=sys.argv[1]+'/validation/v03_check_fit.py'); "
        "mods = sorted(res['verified_modules'].keys()); "
        "loaded = sorted(sys.modules.keys()); "
        "res['private_dir'].close(); res['public_dir'].close(); res['git_reader'].close(); "
        "print(json.dumps({'verified': mods, 'loaded': loaded}))"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-S", "-B", "-c", runner_code, str(repo), str(ctx["mat_dep_path"])],
        check=True,
        capture_output=True,
        text=True,
    )
    boot = json.loads(proc.stdout)
    assert boot["verified"] == ["validation/v03_check_fit.py", "validation/v03_fit_checker.py"]
    loaded_set = set(boot["loaded"])
    for forbidden in ("numpy", "torch", "triton", "virtualgpu", "validation.v03_approvals", "validation.v03_artifacts", "validation.v03_plan"):
        assert forbidden not in loaded_set

    # 3. Authorization mutation counterexample: modifying matrix.json after introduction fails
    _git(repo, "checkout", "main")
    bad_mat = copy.deepcopy(ctx["matrix_auth"])
    bad_mat["timestamp_utc"] = "2026-11-30T10:00:01.000000+00:00"
    _commit_file(repo, entry.AUTH_PATHS["matrix"], entry.canonical_json_bytes(bad_mat), "mutate matrix auth")
    _pin_local_main(repo)
    _git(repo, "checkout", "--detach", str(ctx["tag_commit"]))
    with entry.StrictOfflineGitReader(
        str(repo), git_pin=git_pin, fixed_path_env="/usr/bin:/bin"
    ) as reader:
        with pytest.raises(entry.CheckError, match="modified, mode-changed, or deleted"):
            entry.load_verified_authorizations(reader, up_to_stage="matrix")


# ---------------------------------------------------------------------------
# 7. §6 Strict v10 Stage 1 & Stage 2 receipt schema validation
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
    return {
        "official": "1.0",
        "reference": "1.0",
        "absolute": "0",
        "relative": "0",
        "normalized": "0",
    }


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


def test_v10_stage1_and_stage2_receipt_validators():
    s1 = {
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
    entry.validate_stage1_receipt(s1)

    # Coverage FAIL is sole failure for gemm
    s1_cov = copy.deepcopy(s1)
    s1_cov["status"] = "FAIL"
    s1_cov["families"]["gemm"]["pass"] = False
    s1_cov["families"]["gemm"]["failures"] = [{"rule": "coverage", "row_index": None, "field": None}]
    entry.validate_stage1_receipt(s1_cov)

    # Coverage mixed with value -> rejected
    s1_mix = copy.deepcopy(s1_cov)
    s1_mix["families"]["gemm"]["failures"].append({"rule": "value", "row_index": 0, "field": "measured_ns"})
    with pytest.raises(entry.CheckError, match="sole record"):
        entry.validate_stage1_receipt(s1_mix)

    # Leading-zero feature index -> rejected
    s1_lz = copy.deepcopy(s1)
    s1_lz["status"] = "FAIL"
    s1_lz["families"]["gemm"]["pass"] = False
    s1_lz["families"]["gemm"]["failures"] = [{"rule": "value", "row_index": 0, "field": "tile.values[01]"}]
    with pytest.raises(entry.CheckError, match="invalid value field"):
        entry.validate_stage1_receipt(s1_lz)

    # Stage 2 PASS
    s2 = {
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
    entry.validate_stage2_receipt(s2)

    # Arithmetic failure requires null maxima.e and null e_worst_row
    s2_arith = copy.deepcopy(s2)
    s2_arith["status"] = "FAIL"
    s2_arith["families"]["gemm"]["class_b"]["pass"] = False
    s2_arith["families"]["gemm"]["class_b"]["failures"] = [
        {"rule": "arithmetic", "row_index": 5, "field": None}
    ]
    with pytest.raises(entry.CheckError, match="null maxima.e"):
        entry.validate_stage2_receipt(s2_arith)
    s2_arith["families"]["gemm"]["class_b"]["maxima"]["e"] = None
    entry.validate_stage2_receipt(s2_arith)

    # Unsorted failures rejected
    s2_unsorted = copy.deepcopy(s2)
    s2_unsorted["status"] = "FAIL"
    s2_unsorted["families"]["gemm"]["class_b"]["pass"] = False
    s2_unsorted["families"]["gemm"]["class_b"]["failures"] = [
        {"rule": "B_c", "row_index": None, "field": "coefficients.intercept"},
        {"rule": "B_a", "row_index": None, "field": "coefficients.center[0]"},
    ]
    with pytest.raises(entry.CheckError, match="strictly sorted"):
        entry.validate_stage2_receipt(s2_unsorted)

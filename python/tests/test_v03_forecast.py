"""Exercise the formal forecast entry with synthetic inputs only."""

import os

import pytest

from validation.holdout import sha256
from validation.v03_forecast import store_ir, verify_ir_store

FIRST = b'{"body":1}'
SECOND = b'{"body":2}'


def test_ir_store_writes_exact_bytes_under_their_digest(tmp_path):
    bodies = {sha256(FIRST): FIRST, sha256(SECOND): SECOND}
    store_ir(tmp_path, bodies)
    assert {path.name: path.read_bytes() for path in (tmp_path / "ir").iterdir()} == {
        f"{digest}.json": raw for digest, raw in bodies.items()
    }
    store_ir(tmp_path, {sha256(FIRST): FIRST})
    assert len(list((tmp_path / "ir").iterdir())) == 2


@pytest.mark.parametrize(
    "raw",
    (b'{"body": 1}', b'{"b":1,"a":2}', b'{"body":1}\n', b"null", b"[1]", b'{"body":1e999}', b"{"),
)
def test_ir_store_writes_nothing_for_bytes_that_are_not_a_canonical_object(tmp_path, raw):
    with pytest.raises(ValueError):
        store_ir(tmp_path, {sha256(FIRST): FIRST, sha256(raw): raw})
    assert not (tmp_path / "ir").exists()
    store_ir(tmp_path, {sha256(FIRST): FIRST})
    (tmp_path / "ir" / f"{sha256(raw)}.json").write_bytes(raw)
    with pytest.raises(ValueError):
        verify_ir_store(tmp_path, {"c": {"k": {"x": {"status": "ok", "sha256": sha256(raw)}}}})


@pytest.mark.parametrize("change", ("digest", "name", "existing", "symlink-file", "symlink-root"))
def test_ir_store_rejects_substitution(tmp_path, change):
    digest = sha256(FIRST)
    directory = tmp_path / "ir"
    if change == "digest":
        bodies = {digest: SECOND}
    elif change == "name":
        bodies = {"../" + digest[3:]: FIRST}
    else:
        bodies = {digest: FIRST}
    if change == "existing":
        directory.mkdir()
        (directory / f"{digest}.json").write_bytes(SECOND)
    if change == "symlink-file":
        directory.mkdir()
        (tmp_path / "elsewhere.json").write_bytes(FIRST)
        os.symlink(tmp_path / "elsewhere.json", directory / f"{digest}.json")
    if change == "symlink-root":
        (tmp_path / "elsewhere").mkdir()
        os.symlink(tmp_path / "elsewhere", directory)
    with pytest.raises((ValueError, OSError)):
        store_ir(tmp_path, bodies)
    if change == "symlink-root":
        assert not list((tmp_path / "elsewhere").iterdir())
    if change == "existing":
        assert (directory / f"{digest}.json").read_bytes() == SECOND


def _index(*bodies):
    rows = {f"config-{n}": {"status": "ok", "sha256": sha256(raw)} for n, raw in enumerate(bodies)}
    rows["failed"] = {"status": "failed", "stage": "capture_aot", "reason": "fixture"}
    return {"gb10-gemm": {"case": rows}}


def test_stored_ir_matches_the_official_index(tmp_path):
    store_ir(tmp_path, {sha256(FIRST): FIRST, sha256(SECOND): SECOND})
    verify_ir_store(tmp_path, _index(FIRST, SECOND, FIRST))


@pytest.mark.parametrize(
    "change",
    ("unreferenced", "missing", "changed", "noncanonical", "overflow", "symlink", "directory"),
)
def test_ir_store_that_differs_from_the_index_is_rejected(tmp_path, change):
    spaced = b'{"body": 1}'
    second = {"noncanonical": spaced, "overflow": b'{"body":1e999}'}.get(change, SECOND)
    bodies = [FIRST, second]
    store_ir(tmp_path, {sha256(FIRST): FIRST})
    (tmp_path / "ir" / f"{sha256(second)}.json").write_bytes(second)
    target = tmp_path / "ir" / f"{sha256(SECOND)}.json"
    if change == "unreferenced":
        (tmp_path / "ir" / "extra.json").write_bytes(FIRST)
    if change == "missing":
        target.unlink()
    if change == "changed":
        target.chmod(0o600)
        target.write_bytes(FIRST)
    if change == "symlink":
        target.unlink()
        (tmp_path / "copy.json").write_bytes(SECOND)
        os.symlink(tmp_path / "copy.json", target)
    if change == "directory":
        target.unlink()
        target.mkdir()
    with pytest.raises((ValueError, OSError)):
        verify_ir_store(tmp_path, _index(*bodies))


@pytest.mark.parametrize(
    "raw",
    (
        b"\xef\xbb\xbf" + FIRST,
        FIRST.decode().encode("utf-16"),
        FIRST.decode().encode("utf-16-le"),
        FIRST.decode().encode("utf-32-le"),
        b'{"body":"\xed\xa0\x80"}',
        b'{"body":"\xc0\xaf"}',
        b'{"body":"\xe2\x82"}',
    ),
)
def test_stored_ir_must_be_strict_utf8_even_with_a_matching_digest(tmp_path, raw):
    with pytest.raises(ValueError):
        store_ir(tmp_path, {sha256(raw): raw})
    assert not (tmp_path / "ir").exists()
    (tmp_path / "ir").mkdir()
    (tmp_path / "ir" / f"{sha256(raw)}.json").write_bytes(raw)
    with pytest.raises(ValueError):
        verify_ir_store(tmp_path, _index(raw))


# --- Stage 2 / Part 1: formal forecast entry, DECISIONS-33, authority, deployment, cross-bindings ---


def test_forecast_cli_usage_system_exit_and_interrupt_codes():
    """CLI rejects unknown/missing args with exit 2; SystemExit -> exit 1; KeyboardInterrupt -> 130."""
    import subprocess
    import sys

    from validation import v03_forecast as entry
    from validation import v03_plan

    repo_root = str(v03_plan.REPO_ROOT)

    # Usage errors -> exit 2, fixed message, empty stdout.
    for argv in ([], ["--help"], ["--deployment", "/tmp/a", "--extra", "1"]):
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                "import sys; from validation import v03_forecast as e; raise SystemExit(e.main(sys.argv[1:]))",
                *argv,
            ],
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONPATH": repo_root},
            check=False,
        )
        assert proc.returncode == 2, (argv, proc.returncode, proc.stderr)
        assert proc.stdout == ""
        assert proc.stderr == "Formal forecast failed: usage\n"

    # DECISIONS-33 item 3: SystemExit -> exit 1 + fixed error; KeyboardInterrupt -> exit 130.
    for exc_name, exc_arg, expected_code, expected_stderr, secret in (
        (
            "KeyboardInterrupt",
            "'secret-interrupt-payload'",
            130,
            "Formal forecast failed: interrupted\n",
            "secret-interrupt-payload",
        ),
        (
            "SystemExit",
            "'secret-exit-payload'",
            1,
            "Formal forecast failed: unexpected\n",
            "secret-exit-payload",
        ),
        ("SystemExit", "0", 1, "Formal forecast failed: unexpected\n", None),
        ("SystemExit", "23", 1, "Formal forecast failed: unexpected\n", None),
        ("SystemExit", "255", 1, "Formal forecast failed: unexpected\n", None),
        ("SystemExit", "-1", 1, "Formal forecast failed: unexpected\n", None),
        ("SystemExit", "256", 1, "Formal forecast failed: unexpected\n", None),
    ):
        program = (
            "from validation import v03_forecast as entry\n"
            f"def failing(*a, **k): raise {exc_name}({exc_arg})\n"
            "entry.run_formal_forecast = failing\n"
            "raise SystemExit(entry.main(['--deployment', 'fixture']))\n"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", program],
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONPATH": repo_root},
            check=False,
        )
        assert proc.returncode == expected_code, (exc_name, exc_arg, proc.returncode)
        assert proc.stdout == ""
        assert proc.stderr == expected_stderr
        if secret is not None:
            assert secret not in proc.stderr
        assert "Traceback" not in proc.stderr

    # _step converts SystemExit to fixed ForecastRuleError while propagating KeyboardInterrupt.
    cause = ValueError("internal cause")
    with pytest.raises(KeyboardInterrupt) as ki_info:

        def _raise_ki():
            raise KeyboardInterrupt("inner") from cause

        entry._step("authority", _raise_ki)
    assert ki_info.value.__cause__ is cause

    with pytest.raises(entry.ForecastRuleError, match="Formal forecast failed: authority"):
        entry._step("authority", lambda: (_ for _ in ()).throw(SystemExit(0)))


def test_forecast_fit_cross_bindings_unit():
    """SCHEMAS-v10 §9 (1541-1544) & §10 (2200-2201) three cross-bindings."""
    import copy

    from validation.v03_artifacts import canonical_json
    from validation.v03_forecast import verify_forecast_fit_cross_bindings
    from validation.v03_toolchain import PUBLIC_ENVIRONMENT

    interp_sha = "1" * 64
    numpy_sha = "2" * 64
    git_sha = "3" * 64

    pred_exp = {
        "status": "prediction_toolchain_expected",
        "core": {"dirty": False, "result_class": "formal"},
        "git": {"executable": "/usr/bin/git", "sha256": git_sha},
        "python": {"implementation": "cpython", "version": "3.12.3"},
        "startup_flags": {"isolated": True, "no_site": True, "dont_write_bytecode": True},
        "wheels": [
            {"distribution": "numpy", "version": "2.5.5", "sha256": numpy_sha},
            {"distribution": "triton", "version": "3.9.0", "sha256": "4" * 64},
        ],
        "assemblers": [],
        "native_files": [{"role": "interpreter", "sha256": interp_sha}],
        "environment": dict(PUBLIC_ENVIRONMENT),
    }
    fit_doc = {
        "python": {
            "implementation": "cpython",
            "version": "3.12.3",
            "executable_sha256": interp_sha,
        },
        "git": {"executable": "/usr/bin/git", "sha256": git_sha},
        "numpy": {"version": "2.5.5", "wheel_sha256": numpy_sha},
        "libraries": {"libm": "5" * 64},
        "openblas_version": "0.3.29",
        "threads": {"openblas": 1, "omp_num_threads_env": "1"},
        "dependency_wheels": [],
    }
    fit_raw = canonical_json(fit_doc)
    fit_sha = sha256(fit_raw)

    # Positive: all three cross-bindings match.
    assert verify_forecast_fit_cross_bindings(pred_exp, fit_raw, fit_sha) == fit_doc

    # Negative: wrong expected fit expectation digest.
    with pytest.raises(ValueError, match="differs from matrix authority"):
        verify_forecast_fit_cross_bindings(pred_exp, fit_raw, "f" * 64)

    # Negative 1 (§9): interpreter SHA mismatch.
    bad_interp = copy.deepcopy(fit_doc)
    bad_interp["python"]["executable_sha256"] = "a" * 64
    raw = canonical_json(bad_interp)
    with pytest.raises(ValueError, match="interpreter SHA differs"):
        verify_forecast_fit_cross_bindings(pred_exp, raw, sha256(raw))

    # Negative 2 (§9): NumPy archive SHA mismatch, and missing numpy wheel in prediction expectation.
    bad_numpy = copy.deepcopy(fit_doc)
    bad_numpy["numpy"]["wheel_sha256"] = "b" * 64
    raw = canonical_json(bad_numpy)
    with pytest.raises(ValueError, match="NumPy archive SHA differs"):
        verify_forecast_fit_cross_bindings(pred_exp, raw, sha256(raw))

    no_numpy_pred = copy.deepcopy(pred_exp)
    no_numpy_pred["wheels"] = [
        row for row in no_numpy_pred["wheels"] if row["distribution"] != "numpy"
    ]
    with pytest.raises(ValueError, match="NumPy archive SHA differs"):
        verify_forecast_fit_cross_bindings(no_numpy_pred, fit_raw, fit_sha)

    # Negative 3 (§10): Git SHA mismatch.
    bad_git = copy.deepcopy(fit_doc)
    bad_git["git"]["sha256"] = "c" * 64
    raw = canonical_json(bad_git)
    with pytest.raises(ValueError, match="Git pin differs"):
        verify_forecast_fit_cross_bindings(pred_exp, raw, sha256(raw))


_SYNTHETIC_FORECAST_CORE_PY = """\
import json
from pathlib import Path


def build_info():
    return json.loads(Path(__file__).with_name("_core_build.json").read_text(encoding="utf-8"))
"""

_FORECAST_TEST_REPO_MODULES = (
    "validation/holdout.py",
    "validation/v02_score.py",
    "validation/v03_approvals.py",
    "validation/v03_artifacts.py",
    "validation/v03_fits.py",
    "validation/v03_forecast.py",
    "validation/v03_ldmatrix.py",
    "validation/v03_ptxas.py",
    "validation/v03_score_code.py",
    "validation/v03_toolchain.py",
)


def _git_cmd(cwd, *args):
    import subprocess

    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(cwd),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_AUTHOR_NAME": "Synthetic",
        "GIT_AUTHOR_EMAIL": "synthetic@example.invalid",
        "GIT_COMMITTER_NAME": "Synthetic",
        "GIT_COMMITTER_EMAIL": "synthetic@example.invalid",
        "GIT_AUTHOR_DATE": "2026-12-04T10:00:00+00:00",
        "GIT_COMMITTER_DATE": "2026-12-04T10:00:00+00:00",
    }
    return subprocess.check_output(["/usr/bin/git", *args], cwd=cwd, env=env)


def _make_wheel(archive_path, root_dir, distribution, version, files, *, wheel_tag="py3-none-any"):
    import base64
    import csv
    import hashlib
    import io
    import stat
    from zipfile import ZipFile, ZipInfo

    all_files = dict(files)
    all_files[f"{distribution}-{version}.dist-info/METADATA"] = (
        f"Name: {distribution}\nVersion: {version}\n".encode(),
        False,
    )
    all_files[f"{distribution}-{version}.dist-info/WHEEL"] = (
        f"Wheel-Version: 1.0\nGenerator: synth\nRoot-Is-Purelib: true\nTag: {wheel_tag}\n".encode(),
        False,
    )
    record_name = f"{distribution}-{version}.dist-info/RECORD"
    rows = io.StringIO()
    writer = csv.writer(rows)
    for name, (raw, _exec_bit) in sorted(all_files.items()):
        digest = base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).rstrip(b"=").decode("ascii")
        writer.writerow((name, f"sha256={digest}", len(raw)))
    writer.writerow((record_name, "", ""))
    all_files[record_name] = (rows.getvalue().encode(), False)

    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive_path, "w") as handle:
        for name, (raw, exec_bit) in sorted(all_files.items()):
            dest = root_dir / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(raw)
            mode = 0o755 if exec_bit else 0o644
            dest.chmod(mode)
            info = ZipInfo(name)
            info.external_attr = (stat.S_IFREG | mode) << 16
            handle.writestr(info, raw)
    return sha256(archive_path.read_bytes())


def _probe_python_runtime(interpreter):
    import json
    import subprocess

    code = (
        "import json, platform, sys, sysconfig; "
        "s=sysconfig.get_path('stdlib'); p=sysconfig.get_path('platstdlib'); "
        "r=[]; [r.append(x) for x in (s, p, p + '/lib-dynload') if x not in r]; "
        "print(json.dumps({"
        "'implementation': platform.python_implementation().lower(), "
        "'version': platform.python_version(), "
        "'default_sys_path': list(sys.path), "
        "'stdlib': r}))"
    )
    return json.loads(
        subprocess.check_output(
            [interpreter, "-I", "-S", "-B", "-c", code],
            env={"PATH": "/usr/bin:/bin"},
        )
    )


def _synthetic_stage2_families(passed=True):
    from validation.v03_fits import STAGE2_FAMILY_ROWS, STAGE2_FEATURE_WIDTH

    diff = {
        "official": "1.0",
        "reference": "1.0",
        "absolute": "0",
        "relative": "0",
        "normalized": "0",
    }
    out = {}
    for family in ("gemm", "attention"):
        n_rows = STAGE2_FAMILY_ROWS[family]
        width = STAGE2_FEATURE_WIDTH[family]
        out[family] = {
            "class_a": {"pass": passed, "checked_rows": n_rows, "failures": []},
            "class_b": {
                "pass": passed,
                "checked_rows": n_rows,
                "failures": [],
                "maxima": {
                    "a": "0.0000001",
                    "b": "0.0000001",
                    "c": "0.0000001",
                    "d": "0.0000001",
                    "e": "0.0000001",
                },
                "e_worst_row": {
                    "source": "gb10-v02",
                    "case_id": "case-0",
                    "config_id": "cfg-0",
                    "cache": "warm",
                },
                "diagnostics": {
                    "center": [dict(diff) for _ in range(width)],
                    "scale": [dict(diff) for _ in range(width)],
                    "intercept": dict(diff),
                    "weights": [dict(diff) for _ in range(width)],
                    "kappa_inf": "12.5",
                    "residual_l2_approx": "0.00000001",
                },
            },
        }
    return out


def _build_formal_forecast_env(
    base,
    *,
    expectation_mutator=None,
    fit_expectation_mutator=None,
    toolchain_mutator=None,
    aot_audit_mutator=None,
    stage2_status="PASS",
    core_wheel_extra_py=None,
    numpy_root_rel="wheels/numpy-root",
    triton_root_rel="wheels/triton-root",
    core_root_rel="wheels/core-root",
):
    """Create a complete synthetic ordinary Git clone, approvals, wheels, and forecast deployment."""
    import base64
    from pathlib import Path

    from validation import v03_approvals, v03_plan
    from validation.v03_artifacts import canonical_json
    from validation.v03_ldmatrix import canonical_ir
    from validation.v03_toolchain import PUBLIC_ENVIRONMENT

    base = Path(base)
    base.mkdir(parents=True, exist_ok=True)
    interpreter = "/usr/bin/python3.12"
    if not Path(interpreter).is_file() or Path(interpreter).is_symlink():
        interpreter = os.path.realpath(os.sys.executable)
    rt = _probe_python_runtime(interpreter)
    interp_sha = sha256(Path(interpreter).read_bytes())
    git_sha = sha256(Path("/usr/bin/git").read_bytes())

    origin = base / "origin.git"
    work = base / "work"
    origin.mkdir()
    work.mkdir()
    _git_cmd(origin, "init", "--bare", "--initial-branch=main")
    _git_cmd(work, "init", "--initial-branch=main")
    origin_url = f"file://{origin}"
    _git_cmd(work, "remote", "add", "origin", origin_url)

    def write_rel(rel, raw):
        dest = work / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)

    # 1. Registrations + synthetic v0.2 tag.
    scope_bytes = b"# synthetic scope amendment\n"
    exec_bytes = b"# synthetic execution amendment\n"
    write_rel("validation/v03-training-profile-amendment.md", scope_bytes)
    write_rel("validation/v03-training-execution-amendment.md", exec_bytes)
    _git_cmd(work, "add", ".")
    _git_cmd(work, "commit", "-m", "Add synthetic registrations")
    reg_commit = _git_cmd(work, "rev-parse", "HEAD").decode().strip()

    # 2. Manifest release + inputs + profiles + synthetic AOT case files.
    gb10_profile_raw = canonical_ir({"identity": {"name": "gb10-synth", "arch": "sm_121"}})
    rtx_profile_raw = canonical_ir({"identity": {"name": "rtx4070-synth", "arch": "sm_89"}})
    gb10_profile_sha = sha256(gb10_profile_raw)
    rtx_profile_sha = sha256(rtx_profile_raw)
    history_raw = canonical_ir({"records": []})
    aot_dir = base / "aot_in"
    aot_dir.mkdir(parents=True, exist_ok=True)
    aot_case_files = {}
    aot_cohorts = {}
    gemm_devices = {}
    attn_devices = {}
    for device in ("gb10", "rtx4070"):
        for family in ("gemm", "attention"):
            cohort = f"{device}-{family}"
            case_id = f"{cohort}-case0"
            aot_name = f"{case_id}.json"
            aot_payload = canonical_ir({"cfg0": {"status": "fits_profile"}})
            aot_path = aot_dir / aot_name
            aot_path.write_bytes(aot_payload)
            aot_case_files[cohort] = aot_path
            aot_cohorts[cohort] = {
                "cases": {
                    case_id: {
                        "aot_file": aot_name,
                        "aot_sha256": sha256(aot_payload),
                    }
                }
            }
            case_entry = {"cases": [{"case_id": case_id, "config_ids": ["cfg0"]}]}
            if family == "gemm":
                gemm_devices[device] = case_entry
            else:
                attn_devices[device] = case_entry
    gemm_raw = canonical_ir({"devices": gemm_devices, "configs": [{"config_id": "cfg0"}]})
    attn_raw = canonical_ir({"devices": attn_devices, "configs": [{"config_id": "cfg0"}]})
    aot_doc = {
        "history_sha256": sha256(history_raw),
        "manifests": {"gemm": sha256(gemm_raw), "attention": sha256(attn_raw)},
        "cohorts": aot_cohorts,
    }
    if aot_audit_mutator is not None:
        aot_audit_mutator(aot_doc)
    aot_raw = canonical_ir(aot_doc)
    release_doc = {
        "status": "released",
        "timestamp_utc": "2026-12-01T10:00:00+00:00",
        "code_commit": reg_commit,
        "inputs": {
            "history": sha256(history_raw),
            "aot": sha256(aot_raw),
            "gemm": sha256(gemm_raw),
            "attention": sha256(attn_raw),
        },
        "capture_profiles": {"gb10": {}, "rtx4070": {}},
    }
    release_raw = canonical_ir(release_doc)
    write_rel("profiles/gb10-0.23.0.json", gb10_profile_raw)
    write_rel("validation/v03-prediction-profiles/rtx4070-carry-over.json", rtx_profile_raw)
    write_rel("validation/v03-holdout-history.json", history_raw)
    write_rel("validation/v03-gemm-holdout.json", gemm_raw)
    write_rel("validation/v03-attention-holdout.json", attn_raw)
    write_rel("validation/v03-holdout-aot-audit.json", aot_raw)
    write_rel("validation/v03-manifest-release.json", release_raw)
    _git_cmd(work, "add", ".")
    _git_cmd(work, "commit", "-m", "Add manifest release and inputs")

    # 3. Reviewed code commit (using actual current repo modules + patched v03_approvals pins).
    repo_root = v03_plan.REPO_ROOT
    from validation.v03_score_code import SCORE_CODE

    for rel in sorted(set(SCORE_CODE)):
        src_path = repo_root / rel
        if not src_path.is_file():
            continue
        raw = src_path.read_bytes()
        if rel == "validation/v03_approvals.py":
            text = raw.decode("utf-8")
            text = text.replace(
                'ORIGIN_URL = "https://github.com/VirtualGPU/VirtualGPU.git"',
                f'ORIGIN_URL = "{origin_url}"',
            )
            old_reg_block = text[text.index("REGISTRATIONS = {") : text.index("PROFILES = {")]
            new_reg_block = (
                "REGISTRATIONS = {\n"
                '    "scope": {\n'
                f'        "commit": "{reg_commit}",\n'
                '        "path": "validation/v03-training-profile-amendment.md",\n'
                f'        "sha256": "{sha256(scope_bytes)}",\n'
                "    },\n"
                '    "execution": {\n'
                f'        "commit": "{reg_commit}",\n'
                '        "path": "validation/v03-training-execution-amendment.md",\n'
                f'        "sha256": "{sha256(exec_bytes)}",\n'
                "    },\n"
                "}\n"
            )
            text = text.replace(old_reg_block, new_reg_block, 1)
            old_prof_block = text[text.index("PROFILES = {") : text.index("_INTERNAL = object()")]
            new_prof_block = (
                "PROFILES = {\n"
                '    "gb10": {\n'
                '        "path": "profiles/gb10-0.23.0.json",\n'
                f'        "sha256": "{gb10_profile_sha}",\n'
                "    },\n"
                '    "rtx4070": {\n'
                '        "path": "validation/v03-prediction-profiles/rtx4070-carry-over.json",\n'
                f'        "sha256": "{rtx_profile_sha}",\n'
                "    },\n"
                "}\n"
            )
            text = text.replace(old_prof_block, new_prof_block, 1)
            raw = text.encode("utf-8")
        write_rel(rel, raw)
    write_rel("python/virtualgpu/_core.py", _SYNTHETIC_FORECAST_CORE_PY.encode("utf-8"))
    _git_cmd(work, "add", ".")
    _git_cmd(work, "commit", "-m", "Freeze reviewed forecast code")
    score_code_commit = _git_cmd(work, "rev-parse", "HEAD").decode().strip()

    # 4. Score approval commit.
    score_approval_doc = {
        "status": "score_approved",
        "timestamp_utc": "2026-12-01T10:05:00+00:00",
        "release_sha256": sha256(release_raw),
        "score_code_commit": score_code_commit,
        "control_ids": ["ldmatrix"],
        "profiles": {
            "gb10": {"path": "profiles/gb10-0.23.0.json", "sha256": gb10_profile_sha},
            "rtx4070": {
                "path": "validation/v03-prediction-profiles/rtx4070-carry-over.json",
                "sha256": rtx_profile_sha,
            },
        },
    }
    score_approval_raw = canonical_ir(score_approval_doc)
    write_rel("validation/v03-score-approval.json", score_approval_raw)
    _git_cmd(work, "add", "validation/v03-score-approval.json")
    _git_cmd(work, "commit", "-m", "Add score approval")

    # 5. Build synthetic third-party wheels (jsonschema + numpy + triton with interleaved ptxas).
    wheels_dir = base / "wheels"
    js_archive = wheels_dir / "jsonschema-4.26.0.whl"
    js_root = base / "wheels/jsonschema-root"
    js_sha = _make_wheel(
        js_archive,
        js_root,
        "jsonschema",
        "4.26.0",
        {"jsonschema/__init__.py": (b"class Draft202012Validator:\n    pass\n", False)},
    )

    numpy_archive = wheels_dir / "numpy-2.5.5.whl"
    numpy_root = base / numpy_root_rel
    numpy_sha = _make_wheel(
        numpy_archive,
        numpy_root,
        "numpy",
        "2.5.5",
        {"numpy/__init__.py": (b"__version__ = '2.5.5'\n", False)},
    )

    ptxas_sm89_raw = b"#!/bin/sh\nprintf 'E' >&2\nprintf 'O'\nprintf 'F' >&2\n"
    ptxas_sm121_raw = b"#!/bin/sh\nprintf 'B' >&2\nprintf 'L'\nprintf 'K' >&2\n"
    triton_archive = wheels_dir / "triton-3.9.0.whl"
    triton_root = base / triton_root_rel
    triton_sha = _make_wheel(
        triton_archive,
        triton_root,
        "triton",
        "3.9.0",
        {
            "triton/__init__.py": (b"__version__ = '3.9.0'\n", False),
            "triton/backends/nvidia/bin/ptxas": (ptxas_sm89_raw, True),
            "triton/backends/nvidia/bin/ptxas-blackwell": (ptxas_sm121_raw, True),
        },
    )
    ptxas_sm89_path = triton_root / "triton/backends/nvidia/bin/ptxas"
    ptxas_sm121_path = triton_root / "triton/backends/nvidia/bin/ptxas-blackwell"

    # 6. Tagged prediction toolchain expectation + fit environment expectation (with 3 cross-bindings).
    expectation_doc = {
        "status": "prediction_toolchain_expected",
        "core": {"dirty": False, "result_class": "formal"},
        "git": {"executable": "/usr/bin/git", "sha256": git_sha},
        "python": {"implementation": rt["implementation"], "version": rt["version"]},
        "startup_flags": {"isolated": True, "no_site": True, "dont_write_bytecode": True},
        "wheels": [
            {"distribution": "jsonschema", "version": "4.26.0", "sha256": js_sha},
            {"distribution": "numpy", "version": "2.5.5", "sha256": numpy_sha},
            {"distribution": "triton", "version": "3.9.0", "sha256": triton_sha},
        ],
        "assemblers": [
            {
                "target": "sm_121",
                "basename": "ptxas-blackwell",
                "sha256": sha256(ptxas_sm121_raw),
                "version_output_sha256": sha256(b"BLK"),
            },
            {
                "target": "sm_89",
                "basename": "ptxas",
                "sha256": sha256(ptxas_sm89_raw),
                "version_output_sha256": sha256(b"EOF"),
            },
        ],
        "native_files": [{"role": "interpreter", "sha256": interp_sha}],
        "environment": dict(PUBLIC_ENVIRONMENT),
    }
    if expectation_mutator is not None:
        expectation_mutator(expectation_doc)
    expectation_raw = canonical_json(expectation_doc)

    fit_env_doc = {
        "python": {
            "implementation": rt["implementation"],
            "version": rt["version"],
            "executable_sha256": interp_sha,
        },
        "git": {"executable": "/usr/bin/git", "sha256": git_sha},
        "numpy": {"version": "2.5.5", "wheel_sha256": numpy_sha},
        "libraries": {
            "libm": "2" * 64,
            "numpy_core": {
                "distribution": "numpy",
                "member": "numpy/_core/_multiarray_umath.so",
                "sha256": "3" * 64,
            },
            "numpy_linalg": {
                "distribution": "numpy",
                "member": "numpy/linalg/_umath_linalg.so",
                "sha256": "4" * 64,
            },
            "openblas": {
                "distribution": "numpy",
                "member": "numpy.libs/libscipy_openblas64_-synth.so",
                "sha256": "5" * 64,
            },
        },
        "openblas_version": "0.3.29",
        "threads": {"openblas": 1, "omp_num_threads_env": "1"},
        "dependency_wheels": [],
    }
    if fit_expectation_mutator is not None:
        fit_expectation_mutator(fit_env_doc)
    fit_env_raw = canonical_json(fit_env_doc)

    write_rel("validation/v03-prediction-toolchain.json", expectation_raw)
    write_rel("validation/v03-fit-environment.json", fit_env_raw)
    _git_cmd(
        work,
        "add",
        "validation/v03-prediction-toolchain.json",
        "validation/v03-fit-environment.json",
    )
    _git_cmd(work, "commit", "-m", "Add tagged expectations")
    tag_revision = _git_cmd(work, "rev-parse", "HEAD").decode().strip()
    _git_cmd(work, "tag", "-a", "v0.3-final", "-m", "Synthetic v0.3-final tag")
    tag_object = _git_cmd(work, "rev-parse", "refs/tags/v0.3-final").decode().strip()

    # 7. Build synthetic core wheel with real python/virtualgpu/*.py matching the tag + synthetic _core.py.
    core_files = {}
    for rel in sorted(SCORE_CODE):
        if rel.startswith("python/virtualgpu/") and rel.endswith(".py"):
            member = rel.removeprefix("python/")
            core_files[member] = ((work / rel).read_bytes(), False)
    core_files["virtualgpu/_core.py"] = (_SYNTHETIC_FORECAST_CORE_PY.encode("utf-8"), False)
    core_files["virtualgpu/_core_build.json"] = (
        canonical_json({"commit": tag_revision, "dirty": False, "result_class": "formal"}),
        False,
    )
    if core_wheel_extra_py is not None:
        for member, raw in core_wheel_extra_py.items():
            core_files[member] = (raw, False)
    core_archive = wheels_dir / "virtualgpu-0.3.0.whl"
    core_root = base / core_root_rel
    core_wheel_sha = _make_wheel(core_archive, core_root, "virtualgpu", "0.3.0", core_files)

    # 8. Provision public output root, private evidence root, and private temp dirs.
    out_dir = base / "public_out"
    ev_dir = base / "private_ev"
    out_dir.mkdir()
    ev_dir.mkdir()
    out_root_id = v03_approvals.provision_root(str(out_dir), "public_output")
    ev_root_id = v03_approvals.provision_root(str(ev_dir), "private_evidence")

    private_env = {"PATH": "/usr/bin:/bin"}
    for key in ("HOME", "TMPDIR", "TRITON_CACHE_DIR"):
        d = base / f"env_{key.lower()}"
        d.mkdir(mode=0o700)
        private_env[key] = str(d)

    # 9. Assemble forecast deployment (checkout will be at base / "checkout").
    checkout_dir = base / "checkout"
    reviewed_sources = sorted(
        (
            {
                "module": rel.removesuffix(".py").replace("/", "."),
                "path": rel,
                "sha256": sha256((work / rel).read_bytes()),
            }
            for rel in _FORECAST_TEST_REPO_MODULES
        ),
        key=lambda r: r["module"],
    )
    import_paths = [
        *rt["default_sys_path"],
        str(core_root),
        str(js_root),
        str(numpy_root),
        str(triton_root),
        str(checkout_dir),
    ]
    toolchain_doc = {
        "wheels": [
            {
                "distribution": "jsonschema",
                "archive": str(js_archive),
                "root": str(js_root),
                "modules": [["jsonschema", "jsonschema/__init__.py"]],
            },
            {
                "distribution": "numpy",
                "archive": str(numpy_archive),
                "root": str(numpy_root),
                "modules": [["numpy", "numpy/__init__.py"]],
            },
            {
                "distribution": "triton",
                "archive": str(triton_archive),
                "root": str(triton_root),
                "modules": [["triton", "triton/__init__.py"]],
            },
        ],
        "core": {
            "distribution": "virtualgpu",
            "version": "0.3.0",
            "archive": str(core_archive),
            "root": str(core_root),
            "modules": [
                ["virtualgpu", "virtualgpu/__init__.py"],
                ["virtualgpu._core", "virtualgpu/_core.py"],
            ],
        },
        "import_paths": import_paths,
        "repository": {"root": str(checkout_dir), "revision": tag_revision},
        "standard_library": {"roots": list(rt["stdlib"])},
        "reviewed_sources": reviewed_sources,
        "assemblers": [
            {
                "target": "sm_121",
                "path": str(ptxas_sm121_path),
                "version_output": base64.b64encode(b"BLK").decode("ascii"),
            },
            {
                "target": "sm_89",
                "path": str(ptxas_sm89_path),
                "version_output": base64.b64encode(b"EOF").decode("ascii"),
            },
        ],
        "native_files": [{"role": "interpreter", "path": interpreter}],
        "environment": dict(private_env),
    }
    if toolchain_mutator is not None:
        toolchain_mutator(toolchain_doc, base)

    deployment_doc = {
        "stage": "forecast",
        "nonce": "ab" * 16,
        "output_root": {"path": str(out_dir), "root_id_sha256": out_root_id},
        "private_evidence_root": {"path": str(ev_dir), "root_id_sha256": ev_root_id},
        "checkout": str(checkout_dir),
        "input_roots": {"aot": {"path": str(aot_dir)}},
        "toolchain": toolchain_doc,
    }
    deployment_raw = canonical_json(deployment_doc)
    deployment_path = base / "deploy" / "v03-forecast-deployment.json"
    deployment_path.parent.mkdir(parents=True, exist_ok=True)
    deployment_path.write_bytes(deployment_raw)
    deployment_sha = sha256(deployment_raw)

    # 10. Commit 3-stage public authorizations on main AFTER the tag.
    identity = {
        "revision": tag_revision,
        "tag_object": tag_object,
        "build": {
            "commit": tag_revision,
            "dirty": False,
            "result_class": "formal",
            "wheel_sha256": core_wheel_sha,
        },
        "profiles": {
            "gb10": {"path": "profiles/gb10-0.23.0.json", "sha256": gb10_profile_sha},
            "rtx4070": {
                "path": "validation/v03-prediction-profiles/rtx4070-carry-over.json",
                "sha256": rtx_profile_sha,
            },
        },
        "registrations": {
            "scope": {
                "commit": reg_commit,
                "path": "validation/v03-training-profile-amendment.md",
                "sha256": sha256(scope_bytes),
            },
            "execution": {
                "commit": reg_commit,
                "path": "validation/v03-training-execution-amendment.md",
                "sha256": sha256(exec_bytes),
            },
        },
    }
    matrix_auth = {
        "status": "matrix_approved",
        "timestamp_utc": "2026-12-02T10:00:00.000000+00:00",
        **identity,
        "deployment_sha256": "6" * 64,
        "historical_inputs_sha256": "6" * 64,
        "environment_expectation": {
            "path": "validation/v03-fit-environment.json",
            "sha256": sha256(fit_env_raw),
        },
        "build_receipt": {"path": "v03-fit-build-receipt.json", "sha256": "7" * 64},
        "fit_code_sha256": {
            "validation/v03_historical_fit.py": "1" * 64,
            "validation/v03_fit_historical.py": "2" * 64,
            "validation/v03_fit_environment.py": "3" * 64,
        },
        "comparison_code_sha256": {
            "validation/v03_fit_checker.py": "4" * 64,
            "validation/v03_check_fit.py": "5" * 64,
        },
        "output_names": v03_approvals.output_names("matrix"),
    }
    matrix_raw = canonical_json(matrix_auth)
    write_rel("validation/v03-approvals/matrix.json", matrix_raw)
    _git_cmd(work, "add", "validation/v03-approvals/matrix.json")
    _git_cmd(work, "commit", "-m", "Approve matrix")

    fit_auth = {
        "status": "fit_approved",
        "timestamp_utc": "2026-12-02T10:01:00.000000+00:00",
        **identity,
        "deployment_sha256": "a" * 64,
        "matrix_run": {"path": "v03-matrix-run.json", "sha256": "b" * 64},
        "matrix": {"path": "v03-fit-matrix.json", "sha256": "c" * 64},
        "row_inventory": {"path": "v03-fit-row-inventory.json", "sha256": "d" * 64},
        "stage1_receipt": {"path": "v03-fit-stage1-receipt.json", "sha256": "e" * 64},
        "output_names": sorted(
            [
                "v03-fit-bundle.json",
                "v03-fit-environment-receipt.json",
                "v03-fit-run.json",
            ]
        ),
    }
    fit_raw = canonical_json(fit_auth)
    write_rel("validation/v03-approvals/fit.json", fit_raw)
    _git_cmd(work, "add", "validation/v03-approvals/fit.json")
    _git_cmd(work, "commit", "-m", "Approve fit")
    fit_auth_commit = _git_cmd(work, "rev-parse", "HEAD").decode().strip()
    fit_auth_ref = {
        "path": "validation/v03-approvals/fit.json",
        "commit": fit_auth_commit,
        "sha256": sha256(fit_raw),
    }

    # 10b. Populate synthetic upstream fit completion index, marker, bundle, env receipt, and Stage 2 receipt.
    fit_marker_name = v03_approvals.marker_name("fit", fit_auth_ref["sha256"])
    fit_marker_doc = {
        "status": "started",
        "stage": "fit",
        "timestamp_utc": "2026-12-02T10:01:10.000000+00:00",
        "identity": identity,
        "deployment_sha256": fit_auth["deployment_sha256"],
        "authorization": fit_auth_ref,
    }
    fit_marker_raw = canonical_json(fit_marker_doc)
    (out_dir / fit_marker_name).write_bytes(fit_marker_raw)

    fit_bundle_raw = canonical_json({"synthetic_fit_bundle": True})
    fit_env_receipt_raw = canonical_json({"synthetic_fit_env_receipt": True})
    (out_dir / "v03-fit-bundle.json").write_bytes(fit_bundle_raw)
    (out_dir / "v03-fit-environment-receipt.json").write_bytes(fit_env_receipt_raw)

    fit_env_receipt_ref = {
        "path": "v03-fit-environment-receipt.json",
        "sha256": sha256(fit_env_receipt_raw),
    }
    fit_bundle_ref = {"path": "v03-fit-bundle.json", "sha256": sha256(fit_bundle_raw)}
    fit_artifacts = sorted(
        [
            {"path": fit_marker_name, "sha256": sha256(fit_marker_raw)},
            fit_bundle_ref,
            fit_env_receipt_ref,
        ],
        key=lambda ref: ref["path"],
    )
    fit_run_doc = {
        "status": "complete",
        "stage": "fit",
        "timestamp_utc": "2026-12-02T10:01:20.000000+00:00",
        "identity": identity,
        "authorization": fit_auth_ref,
        "deployment_sha256": fit_auth["deployment_sha256"],
        "artifacts": fit_artifacts,
    }
    fit_run_raw = canonical_json(fit_run_doc)
    (out_dir / "v03-fit-run.json").write_bytes(fit_run_raw)
    fit_run_ref = {"path": "v03-fit-run.json", "sha256": sha256(fit_run_raw)}

    stage2_doc = {
        "identity": identity,
        "timestamp_utc": "2026-12-02T10:01:30.000000+00:00",
        "status": stage2_status,
        "authorization": fit_auth_ref,
        "deployment_sha256": fit_auth["deployment_sha256"],
        "comparison_code_sha256": matrix_auth["comparison_code_sha256"],
        "private_environment_sha256": "9" * 64,
        "stage": 2,
        "matrix_run": fit_auth["matrix_run"],
        "fit_run": fit_run_ref,
        "matrix": fit_auth["matrix"],
        "row_inventory": fit_auth["row_inventory"],
        "fits": fit_bundle_ref,
        "stage1_receipt": fit_auth["stage1_receipt"],
        "environment_receipt": fit_env_receipt_ref,
        "epsilon": "0.000001",
        "penalty": "1.0",
        "families": _synthetic_stage2_families(passed=(stage2_status == "PASS")),
    }
    stage2_raw = canonical_json(stage2_doc)
    (out_dir / "v03-fit-stage2-receipt.json").write_bytes(stage2_raw)
    stage2_ref = {"path": "v03-fit-stage2-receipt.json", "sha256": sha256(stage2_raw)}

    pred_auth = {
        "status": "prediction_approved",
        "timestamp_utc": "2026-12-02T10:02:00.000000+00:00",
        **identity,
        "release_sha256": sha256(release_raw),
        "score_approval_sha256": sha256(score_approval_raw),
        "toolchain_expectation_sha256": sha256(expectation_raw),
        "fit_run": fit_run_ref,
        "fits": fit_bundle_ref,
        "stage2_receipt": stage2_ref,
        "deployments": {"forecast": deployment_sha, "geometry": "4" * 64},
        "outputs": {
            "forecast": sorted(
                [
                    "v03-forecast-run.json",
                    "v03-ldmatrix-control.json",
                    "v03-prediction-toolchain-receipt.json",
                    "v03-predictions.json",
                    "v03-sensitivity.json",
                ]
            ),
            "geometry": sorted(["v03-geometry-run.json", "v03-near-l2-geometry.json"]),
        },
    }
    pred_raw = canonical_json(pred_auth)
    pred_auth_sha = sha256(pred_raw)
    write_rel("validation/v03-approvals/prediction.json", pred_raw)
    _git_cmd(work, "add", "validation/v03-approvals/prediction.json")
    _git_cmd(work, "commit", "-m", "Approve prediction")

    _git_cmd(work, "push", "origin", "main:refs/heads/main")
    _git_cmd(work, "push", "origin", "refs/tags/v0.3-final")

    # 11. Create an ordinary clean clone at checkout_dir checked out at v0.3-final.
    _git_cmd(base, "clone", origin_url, str(checkout_dir))
    _git_cmd(checkout_dir, "checkout", "--detach", "refs/tags/v0.3-final")
    # Ensure exact GIT_CONFIG expected by v03_approvals.admit_repository.
    (checkout_dir / ".git" / "config").write_bytes(
        v03_approvals.GIT_CONFIG.replace(
            b"https://github.com/VirtualGPU/VirtualGPU.git", origin_url.encode("utf-8")
        )
    )

    return {
        "interpreter": interpreter,
        "checkout": checkout_dir,
        "entry": checkout_dir / "validation/v03_forecast.py",
        "deployment_path": deployment_path,
        "deployment_sha": deployment_sha,
        "pred_auth_sha": pred_auth_sha,
        "out_dir": out_dir,
        "ev_dir": ev_dir,
        "aot_dir": aot_dir,
        "aot_case_files": [str(p) for p in aot_case_files.values()],
        "fit_marker_name": fit_marker_name,
        "env": {**PUBLIC_ENVIRONMENT, **private_env},
        "core_wheel_sha": core_wheel_sha,
        "core_root": core_root,
        "numpy_root": numpy_root,
        "triton_root": triton_root,
        "watched_wheels": [
            str(core_archive),
            str(js_archive),
            str(numpy_archive),
            str(triton_archive),
        ],
    }


def test_formal_forecast_part1_prepare_e2e_isolated_success():
    """Real -I -S -B forecast Part 1: zero pre-auth imports, verified wheels, merged ptxas tool_outputs."""
    import base64
    import json
    import subprocess
    import tempfile

    with tempfile.TemporaryDirectory(prefix="v03-fc-p1-ok-") as temp:
        fx = _build_formal_forecast_env(temp)
        # Direct CLI invocation passes Parts 1-2 (writes exclusive marker) and stops at Part 3 boundary.
        cli_proc = subprocess.run(
            [
                fx["interpreter"],
                "-I",
                "-S",
                "-B",
                str(fx["entry"]),
                "--deployment",
                str(fx["deployment_path"]),
            ],
            env=fx["env"],
            capture_output=True,
            text=True,
        )
        assert cli_proc.returncode == 1, cli_proc.stderr
        assert cli_proc.stdout == ""
        assert cli_proc.stderr == "Formal forecast failed: forecast_compute\n"
        assert (fx["out_dir"] / f".v03-forecast-{fx['pred_auth_sha']}.started.json").is_file()
        assert not (fx["out_dir"] / "v03-forecast-run.json").exists()

        # Now run prepare_formal_forecast directly under -I -S -B (with __main__ == entry) to verify
        # every Part 1 invariant end-to-end.
        prep_driver = (
            "import json, sys\n"
            "entry, dep_path = sys.argv[1:3]\n"
            "code = open(entry, 'rb').read()\n"
            "ns = {'__name__': '__main__', '__file__': entry}\n"
            "# Execute module definitions without triggering if __name__ == '__main__' CLI.\n"
            "import types\n"
            "mod = types.ModuleType('__main__')\n"
            "mod.__file__ = entry\n"
            "sys.modules['__main__'] = mod\n"
            "src = code.decode('utf-8').split('\\nif __name__ == \"__main__\":')[0]\n"
            "exec(compile(src, entry, 'exec'), mod.__dict__)\n"
            "pre_third_party = [m for m in sys.modules if m.split('.')[0] in ('numpy', 'torch', 'triton', 'virtualgpu')]\n"
            "assert not pre_third_party, pre_third_party\n"
            "prepared = mod.prepare_formal_forecast(dep_path, entry_file=entry)\n"
            "after_stamps, after_core_sha = prepared.observe_boundary()\n"
            "assert after_stamps == prepared.before_stamps\n"
            "assert after_core_sha == prepared.core_sha256\n"
            "import numpy, triton\n"
            "print(json.dumps({\n"
            "    'core_sha256': prepared.core_sha256,\n"
            "    'core_file': prepared.loaded_core.__file__,\n"
            "    'numpy_file': numpy.__file__,\n"
            "    'triton_file': triton.__file__,\n"
            "    'tool_outputs': prepared.tool_outputs,\n"
            "}))\n"
        )
        proc = subprocess.run(
            [
                fx["interpreter"],
                "-I",
                "-S",
                "-B",
                "-c",
                prep_driver,
                str(fx["entry"]),
                str(fx["deployment_path"]),
            ],
            env=fx["env"],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert proc.stderr == ""
        data = json.loads(proc.stdout)
        assert data["core_sha256"] == fx["core_wheel_sha"]
        assert data["core_file"] == str(fx["core_root"] / "virtualgpu/_core.py")
        assert data["numpy_file"] == str(fx["numpy_root"] / "numpy/__init__.py")
        assert data["triton_file"] == str(fx["triton_root"] / "triton/__init__.py")
        # Two boundary calls x two assemblers = 4 merged-stream entries in real interleaved order.
        assert len(data["tool_outputs"]) == 4
        assert data["tool_outputs"][:2] == [
            {
                "tool": "sm_121:ptxas-blackwell",
                "output_base64": base64.b64encode(b"BLK").decode("ascii"),
            },
            {"tool": "sm_89:ptxas", "output_base64": base64.b64encode(b"EOF").decode("ascii")},
        ]
        # DECISIONS-32 item 1 positive: approved wheel root containing site-packages is accepted.
        fx_sp = _build_formal_forecast_env(
            os.path.join(temp, "sp"),
            numpy_root_rel="venv/lib/python3.12/site-packages",
        )
        proc_sp = subprocess.run(
            [
                fx_sp["interpreter"],
                "-I",
                "-S",
                "-B",
                "-c",
                prep_driver,
                str(fx_sp["entry"]),
                str(fx_sp["deployment_path"]),
            ],
            env=fx_sp["env"],
            capture_output=True,
            text=True,
        )
        assert proc_sp.returncode == 0, proc_sp.stdout + proc_sp.stderr


def test_formal_forecast_decisions_33_validation_shadowing():
    """DECISIONS-33: real -I -S -B entry refuses untracked validation.py (sys.exit(0)) & all suffixes."""
    import importlib.machinery
    import subprocess
    import tempfile
    from pathlib import Path

    from validation import v03_forecast as entry

    ext_suffix = importlib.machinery.EXTENSION_SUFFIXES[0]
    with tempfile.TemporaryDirectory(prefix="v03-fc-d33-") as temp:
        base = Path(temp)
        # Unit check on symlinked validation/ directory and direct __init__ suffixes.
        unit_dir = base / "unit"
        (unit_dir / "validation").mkdir(parents=True)
        entry.reject_validation_shadowing(str(unit_dir))
        for rel in (
            "validation.py",
            "validation/__init__.py",
            "validation/__init__.pyc",
            f"validation/__init__{ext_suffix}",
        ):
            p = unit_dir / rel
            p.write_bytes(b"")
            with pytest.raises(ValueError, match="validation package shadowing entry"):
                entry.reject_validation_shadowing(str(unit_dir))
            p.unlink()

        sym_dir = base / "sym"
        real_val = base / "real_val"
        sym_dir.mkdir()
        real_val.mkdir()
        (sym_dir / "validation").symlink_to(real_val)
        with pytest.raises(ValueError, match="validation directory must be a real directory"):
            entry.reject_validation_shadowing(str(sym_dir))

        shadow_cases = (
            ("validation_py_exit0", "validation.py", b"import sys\nsys.exit(0)\n", False),
            (
                "validation_init_py_exit0",
                "validation/__init__.py",
                b"import sys\nsys.exit(0)\n",
                False,
            ),
            ("validation_pyc", "validation.pyc", b"\x00" * 16, False),
            ("validation_init_pyc", "validation/__init__.pyc", b"\x00" * 16, False),
            ("validation_ext_so", f"validation{ext_suffix}", b"\x7fELF", False),
            ("validation_init_ext_so", f"validation/__init__{ext_suffix}", b"\x7fELF", False),
            ("validation_py_dangling_link", "validation.py", None, True),
        )
        for label, rel_path, payload, is_dangling in shadow_cases:
            fx = _build_formal_forecast_env(base / label)
            target = fx["checkout"] / rel_path
            if is_dangling:
                target.symlink_to(base / f"missing-{label}")
            else:
                target.write_bytes(payload)

            proc = subprocess.run(
                [
                    fx["interpreter"],
                    "-I",
                    "-S",
                    "-B",
                    str(fx["entry"]),
                    "--deployment",
                    str(fx["deployment_path"]),
                ],
                env=fx["env"],
                capture_output=True,
                text=True,
            )
            assert proc.returncode == 1, (label, proc.returncode, proc.stdout, proc.stderr)
            assert proc.stdout == ""
            assert proc.stderr == "Formal forecast failed: bootstrap\n"
            assert not list(fx["out_dir"].glob(".v03-forecast-*.started.json"))

            if label in ("validation_py_exit0", "validation_init_py_exit0"):
                driver = (
                    "import os, sys\n"
                    "entry, dep_path, forbidden = sys.argv[1:4]\n"
                    "opened = []\n"
                    "def hook(event, args):\n"
                    "    if event == 'open' and isinstance(args[0], (str, bytes)):\n"
                    "        if os.fsdecode(args[0]) == forbidden:\n"
                    "            opened.append(os.fsdecode(args[0]))\n"
                    "sys.addaudithook(hook)\n"
                    "sys.argv = [entry, '--deployment', dep_path]\n"
                    "__file__ = entry\n"
                    "rc = None\n"
                    "try:\n"
                    "    exec(compile(open(entry, 'rb').read(), entry, 'exec'))\n"
                    "except SystemExit as exc:\n"
                    "    rc = exc.code\n"
                    "assert rc == 1, f'expected rc=1, got {rc}'\n"
                    "assert not opened, f'shadowing file was opened: {opened}'\n"
                )
                hook_proc = subprocess.run(
                    [
                        fx["interpreter"],
                        "-I",
                        "-S",
                        "-B",
                        "-c",
                        driver,
                        str(fx["entry"]),
                        str(fx["deployment_path"]),
                        str(target),
                    ],
                    env=fx["env"],
                    capture_output=True,
                    text=True,
                )
                assert hook_proc.returncode == 0, hook_proc.stdout + hook_proc.stderr
                assert hook_proc.stdout == ""
                assert hook_proc.stderr == "Formal forecast failed: bootstrap\n"


def test_formal_forecast_part1_isolated_refusals_and_zero_wheel_opens():
    """Real -I -S -B refusals with audit hook proving ZERO wheel opens for pre-wheel gates."""
    import json
    import subprocess
    import tempfile
    from pathlib import Path

    def run_zero_wheel_open(fx, expected_rule, *, simulate_32bit=False, deployment_override=None):
        dep_arg = str(fx["deployment_path"] if deployment_override is None else deployment_override)
        driver = (
            "import json, os, platform, sys\n"
            "entry, dep_path, watched_json, sim32 = sys.argv[1:5]\n"
            "watched = set(json.loads(watched_json))\n"
            "if sim32 == '1':\n"
            "    platform.machine = lambda: 'x86_64'\n"
            "    sys.maxsize = (2**31) - 1\n"
            "opened = []\n"
            "def hook(event, args):\n"
            "    if event == 'open' and isinstance(args[0], (str, bytes)):\n"
            "        p = os.fsdecode(args[0])\n"
            "        if p in watched or p.endswith('.whl'):\n"
            "            opened.append(p)\n"
            "sys.addaudithook(hook)\n"
            "sys.argv = [entry, '--deployment', dep_path]\n"
            "__file__ = entry\n"
            "rc = None\n"
            "try:\n"
            "    exec(compile(open(entry, 'rb').read(), entry, 'exec'))\n"
            "except SystemExit as exc:\n"
            "    rc = exc.code\n"
            "assert rc == 1, f'expected rc=1, got {rc}'\n"
            "assert not opened, f'wheel opened before refusal: {opened}'\n"
        )
        proc = subprocess.run(
            [
                fx["interpreter"],
                "-I",
                "-S",
                "-B",
                "-c",
                driver,
                str(fx["entry"]),
                dep_arg,
                json.dumps(fx["watched_wheels"]),
                "1" if simulate_32bit else "0",
            ],
            env=fx["env"],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert proc.stdout == ""
        assert proc.stderr == f"Formal forecast failed: {expected_rule}\n"
        assert not list(fx["out_dir"].glob(".v03-forecast-*.started.json"))

    with tempfile.TemporaryDirectory(prefix="v03-fc-p1-neg-") as temp:
        base = Path(temp)

        # 1. Dirty checkout -> authority refusal, zero wheel opens.
        fx_dirty = _build_formal_forecast_env(base / "dirty")
        (fx_dirty["checkout"] / "untracked.txt").write_text("dirty\n", encoding="utf-8")
        run_zero_wheel_open(fx_dirty, "authority")

        # 2. Wrong deployment filename -> deployment refusal, zero wheel opens.
        fx_dep = _build_formal_forecast_env(base / "bad_dep")
        bad_name = base / "bad_dep" / "deploy" / "wrong-name.json"
        bad_name.write_bytes(fx_dep["deployment_path"].read_bytes())
        run_zero_wheel_open(fx_dep, "deployment", deployment_override=bad_name)

        # 3. Three cross-binding refusals (§9 interpreter, §9 NumPy archive SHA, §10 Git) -> zero wheel opens.
        fx_cb_interp = _build_formal_forecast_env(
            base / "cb_interp",
            fit_expectation_mutator=lambda d: d["python"].update({"executable_sha256": "a" * 64}),
        )
        run_zero_wheel_open(fx_cb_interp, "environment_before")

        fx_cb_numpy = _build_formal_forecast_env(
            base / "cb_numpy",
            fit_expectation_mutator=lambda d: d["numpy"].update({"wheel_sha256": "b" * 64}),
        )
        run_zero_wheel_open(fx_cb_numpy, "environment_before")

        fx_cb_git = _build_formal_forecast_env(
            base / "cb_git",
            fit_expectation_mutator=lambda d: d["git"].update({"sha256": "c" * 64}),
        )
        run_zero_wheel_open(fx_cb_git, "environment_before")

        # 4. Full import_paths enforcement (DECISIONS-35 item 4): extra directory & wrong order -> zero wheel opens.
        def add_extra_import_path(tc, b):
            extra = b / "extra_dir"
            extra.mkdir()
            tc["import_paths"].insert(len(tc["import_paths"]) - 1, str(extra))

        fx_extra_ip = _build_formal_forecast_env(
            base / "extra_ip", toolchain_mutator=add_extra_import_path
        )
        run_zero_wheel_open(fx_extra_ip, "environment_before")

        def swap_checkout_first(tc, b):
            tc["import_paths"] = [tc["import_paths"][-1], *tc["import_paths"][:-1]]

        fx_order_ip = _build_formal_forecast_env(
            base / "order_ip", toolchain_mutator=swap_checkout_first
        )
        run_zero_wheel_open(fx_order_ip, "environment_before")

        # 5. 64-bit x86_64 gate (32-bit userspace on 64-bit x86_64 kernel) -> zero wheel opens.
        fx_32bit = _build_formal_forecast_env(base / "sim32")
        run_zero_wheel_open(fx_32bit, "environment_before", simulate_32bit=True)

        # 6. DECISIONS-29C wheel root containment -> zero wheel opens.
        def nest_wheel_root(tc, b):
            tc["wheels"][1]["root"] = tc["core"]["root"] + "/nested"
            tc["import_paths"] = [
                tc["wheels"][1]["root"] if p.endswith("numpy-root") else p
                for p in tc["import_paths"]
            ]

        fx_29c = _build_formal_forecast_env(base / "d29c", toolchain_mutator=nest_wheel_root)
        run_zero_wheel_open(fx_29c, "environment_before")

        # 7. DECISIONS-35 item 2 non-canonical base64 "YR==" -> zero wheel opens.
        fx_b64 = _build_formal_forecast_env(
            base / "bad_b64",
            expectation_mutator=lambda e: e["assemblers"][0].update(
                {"version_output_sha256": sha256(b"a")}
            ),
            toolchain_mutator=lambda tc, b: tc["assemblers"][0].update({"version_output": "YR=="}),
        )
        run_zero_wheel_open(fx_b64, "environment_before")

        # 8. Core wheel virtualgpu/*.py differs from tag blob -> refused before import (environment_before).
        fx_tamper_py = _build_formal_forecast_env(
            base / "tamper_py",
            core_wheel_extra_py={"virtualgpu/__init__.py": b"# tampered source not matching tag\n"},
        )
        proc_tamper = subprocess.run(
            [
                fx_tamper_py["interpreter"],
                "-I",
                "-S",
                "-B",
                str(fx_tamper_py["entry"]),
                "--deployment",
                str(fx_tamper_py["deployment_path"]),
            ],
            env=fx_tamper_py["env"],
            capture_output=True,
            text=True,
        )
        assert proc_tamper.returncode == 1
        assert proc_tamper.stdout == ""
        assert proc_tamper.stderr == "Formal forecast failed: environment_before\n"


def test_formal_forecast_part2_pre_marker_zero_body_opens_and_marker_reservation():
    """Part 2: pre-marker checks read ONLY indexes/metadata (zero fit bundle & zero AOT opens), then reserve exclusive marker."""
    import json
    import shutil
    import subprocess
    import tempfile
    from pathlib import Path

    from validation.v03_artifacts import canonical_json, read_canonical

    def run_with_body_audit(fx, expected_rule, *, expect_marker=False):
        forbidden_names = {
            "v03-fit-bundle.json",
            "v03-fit-environment-receipt.json",
            *(os.path.basename(p) for p in fx["aot_case_files"]),
        }
        forbidden_paths = {
            str(fx["out_dir"] / "v03-fit-bundle.json"),
            str(fx["out_dir"] / "v03-fit-environment-receipt.json"),
            *fx["aot_case_files"],
        }
        driver = (
            "import json, os, sys\n"
            "entry, dep_path, names_json, paths_json = sys.argv[1:5]\n"
            "bad_names = set(json.loads(names_json))\n"
            "bad_paths = set(json.loads(paths_json))\n"
            "opened = []\n"
            "def hook(event, args):\n"
            "    if event == 'open' and isinstance(args[0], (str, bytes)):\n"
            "        p = os.fsdecode(args[0])\n"
            "        if p in bad_paths or os.path.basename(p) in bad_names:\n"
            "            opened.append(p)\n"
            "sys.addaudithook(hook)\n"
            "sys.argv = [entry, '--deployment', dep_path]\n"
            "__file__ = entry\n"
            "rc = None\n"
            "try:\n"
            "    exec(compile(open(entry, 'rb').read(), entry, 'exec'))\n"
            "except SystemExit as exc:\n"
            "    rc = exc.code\n"
            "assert rc == 1, f'expected rc=1, got {rc}'\n"
            "assert not opened, f'pre-marker opened forbidden body files: {opened}'\n"
        )
        proc = subprocess.run(
            [
                fx["interpreter"],
                "-I",
                "-S",
                "-B",
                "-c",
                driver,
                str(fx["entry"]),
                str(fx["deployment_path"]),
                json.dumps(sorted(forbidden_names)),
                json.dumps(sorted(forbidden_paths)),
            ],
            env=fx["env"],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert proc.stdout == ""
        assert proc.stderr == f"Formal forecast failed: {expected_rule}\n"
        marker_path = fx["out_dir"] / f".v03-forecast-{fx['pred_auth_sha']}.started.json"
        if expect_marker:
            assert marker_path.is_file()
            marker = read_canonical(marker_path.read_bytes())
            assert marker["status"] == "started"
            assert marker["stage"] == "forecast"
            assert marker["deployment_sha256"] == fx["deployment_sha"]
            assert marker["authorization"]["sha256"] == fx["pred_auth_sha"]
        else:
            assert not marker_path.exists()
        assert not (fx["out_dir"] / "v03-forecast-run.json").exists()

    with tempfile.TemporaryDirectory(prefix="v03-fc-p2-") as temp:
        base = Path(temp)

        # Positive: passes all pre-marker checks with ZERO opens of v03-fit-bundle.json,
        # v03-fit-environment-receipt.json, or any AOT case file; writes exclusive marker;
        # stops at forecast_compute (Part 3 boundary) preserving marker and no completion index.
        fx_ok = _build_formal_forecast_env(base / "ok")
        run_with_body_audit(fx_ok, "forecast_compute", expect_marker=True)

        # Negative 1: missing v03-fit-run.json -> prerequisites, no marker, zero body opens.
        fx_no_fit_run = _build_formal_forecast_env(base / "no_fit_run")
        (fx_no_fit_run["out_dir"] / "v03-fit-run.json").unlink()
        run_with_body_audit(fx_no_fit_run, "prerequisites", expect_marker=False)

        # Negative 2: valid-schema v03-fit-run.json with 1-us timestamp drift (SHA mismatch only).
        fx_bad_fit_run = _build_formal_forecast_env(base / "bad_fit_run")
        fit_run_path = fx_bad_fit_run["out_dir"] / "v03-fit-run.json"
        drifted_fit_run = read_canonical(fit_run_path.read_bytes())
        drifted_fit_run["timestamp_utc"] = "2026-12-02T10:01:20.000001+00:00"
        fit_run_path.write_bytes(canonical_json(drifted_fit_run))
        run_with_body_audit(fx_bad_fit_run, "prerequisites", expect_marker=False)

        # Negative 3: missing fit attempt marker -> prerequisites, no marker, zero body opens.
        fx_no_fit_marker = _build_formal_forecast_env(base / "no_fit_marker")
        (fx_no_fit_marker["out_dir"] / fx_no_fit_marker["fit_marker_name"]).unlink()
        run_with_body_audit(fx_no_fit_marker, "prerequisites", expect_marker=False)

        # Negative 4: Stage 2 receipt status FAIL (even with matching authorized SHA) -> prerequisites.
        fx_s2_fail = _build_formal_forecast_env(base / "stage2_fail", stage2_status="FAIL")
        run_with_body_audit(fx_s2_fail, "prerequisites", expect_marker=False)

        # Negative 5: tampered Stage 2 receipt bytes -> prerequisites.
        fx_s2_tamper = _build_formal_forecast_env(base / "stage2_tamper")
        (fx_s2_tamper["out_dir"] / "v03-fit-stage2-receipt.json").write_bytes(b"{}\n")
        run_with_body_audit(fx_s2_tamper, "prerequisites", expect_marker=False)

        # Negative 6: wrong root-id purpose in private_evidence_root -> prerequisites.
        fx_bad_ev_root = _build_formal_forecast_env(base / "bad_ev_root")
        ev_id_path = fx_bad_ev_root["ev_dir"] / ".v03-root-id.json"
        ev_id_path.unlink()
        ev_id_path.write_bytes(
            canonical_json(
                {"schema": "v03-root-id-v1", "purpose": "public_output", "nonce": "0" * 32}
            )
        )
        run_with_body_audit(fx_bad_ev_root, "prerequisites", expect_marker=False)

        # Negative 7: AOT input root replaced by symlink -> prerequisites, no marker, zero body opens.
        fx_sym_aot = _build_formal_forecast_env(base / "sym_aot")
        real_aot = base / "sym_aot" / "aot_real_moved"
        shutil.move(str(fx_sym_aot["aot_dir"]), str(real_aot))
        fx_sym_aot["aot_dir"].symlink_to(real_aot)
        run_with_body_audit(fx_sym_aot, "prerequisites", expect_marker=False)

        # Negative 8: AOT audit missing cohort or containing an unregistered extra cohort -> prerequisites.
        fx_missing_cohort = _build_formal_forecast_env(
            base / "missing_cohort",
            aot_audit_mutator=lambda d: d["cohorts"].pop("gb10-attention"),
        )
        run_with_body_audit(fx_missing_cohort, "prerequisites", expect_marker=False)

        fx_extra_cohort = _build_formal_forecast_env(
            base / "extra_cohort",
            aot_audit_mutator=lambda d: d["cohorts"].update({"extra-cohort": {"cases": {}}}),
        )
        run_with_body_audit(fx_extra_cohort, "prerequisites", expect_marker=False)

        # Negative 9: AOT audit entry with traversal aot_file -> prerequisites, no marker.
        fx_bad_aot_name = _build_formal_forecast_env(
            base / "bad_aot_name",
            aot_audit_mutator=lambda d: d["cohorts"]["gb10-gemm"]["cases"][
                "gb10-gemm-case0"
            ].update({"aot_file": "../escape.json"}),
        )
        run_with_body_audit(fx_bad_aot_name, "prerequisites", expect_marker=False)

        # Negative 10 (marker): pre-existing forecast marker blocks reservation without overwrite.
        fx_prev_marker = _build_formal_forecast_env(base / "prev_marker")
        old_marker = fx_prev_marker["out_dir"] / f".v03-forecast-{'0' * 64}.started.json"
        old_marker.write_bytes(b"original-marker\n")
        run_with_body_audit(fx_prev_marker, "marker", expect_marker=False)
        assert old_marker.read_bytes() == b"original-marker\n"

        # Negative 11 (marker): pre-existing ir/ directory blocks forecast marker reservation.
        fx_prev_ir = _build_formal_forecast_env(base / "prev_ir")
        (fx_prev_ir["out_dir"] / "ir").mkdir()
        run_with_body_audit(fx_prev_ir, "marker", expect_marker=False)

        # Negative 12 (marker): pre-existing forecast output v03-predictions.json blocks reservation.
        fx_prev_out = _build_formal_forecast_env(base / "prev_out")
        (fx_prev_out["out_dir"] / "v03-predictions.json").write_bytes(b"existing\n")
        run_with_body_audit(fx_prev_out, "marker", expect_marker=False)
        assert (fx_prev_out["out_dir"] / "v03-predictions.json").read_bytes() == b"existing\n"

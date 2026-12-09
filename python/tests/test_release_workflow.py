"""Tests for scripts/release_notes.py and .github/workflows/release.yml invariants."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import scripts.release_notes as release_notes

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS_DIR = REPO_ROOT / ".github" / "workflows"
RELEASE_YML = WORKFLOWS_DIR / "release.yml"
USES_RE = re.compile(r"^\s*-?\s*uses:\s*(\S+)")
PINNED_ACTION_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_./-]+@[0-9a-f]{40}$")


def _job_blocks(workflow_text: str) -> dict[str, str]:
    lines = workflow_text.splitlines()
    jobs_idx = lines.index("jobs:")
    blocks: dict[str, list[str]] = {}
    current: str | None = None
    for line in lines[jobs_idx + 1 :]:
        m = re.match(r"^  ([a-zA-Z0-9_-]+):\s*$", line)
        if m:
            current = m.group(1)
            blocks[current] = []
        elif current is not None:
            blocks[current].append(line)
    return {name: "\n".join(body) for name, body in blocks.items()}


def test_release_notes_extracts_matching_version_below_newer_section(
    tmp_path: Path, monkeypatch
) -> None:
    (tmp_path / "crates" / "vgpu-core").mkdir(parents=True)
    (tmp_path / "pyproject.toml").write_text('[project]\nversion = "0.3.0"\n', encoding="utf-8")
    (tmp_path / "crates" / "vgpu-core" / "Cargo.toml").write_text(
        '[package]\nname = "vgpu-core"\nversion = "0.3.0"\n', encoding="utf-8"
    )
    (tmp_path / "CHANGELOG.md").write_text(
        "# Changelog\n\n## 0.4.0\n\n### Added\n\n- Next item\n\n"
        "## 0.3.0\n\n### Added\n\n- Shipped item\n\n## 0.2.0\n\n- Older item\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(release_notes, "ROOT", tmp_path)

    monkeypatch.setattr(sys, "argv", ["release_notes.py", "v0.3.0"])
    assert release_notes.main() == 0

    monkeypatch.setattr(sys, "argv", ["release_notes.py", "0.3.0"])
    assert release_notes.main() == 2

    monkeypatch.setattr(sys, "argv", ["release_notes.py", "v0.4.0"])
    assert release_notes.main() == 1

    (tmp_path / "pyproject.toml").write_text('[project]\nversion = "0.5.0"\n', encoding="utf-8")
    (tmp_path / "crates" / "vgpu-core" / "Cargo.toml").write_text(
        '[package]\nname = "vgpu-core"\nversion = "0.5.0"\n', encoding="utf-8"
    )
    monkeypatch.setattr(sys, "argv", ["release_notes.py", "v0.5.0"])
    assert release_notes.main() == 1


def test_release_notes_succeeds_for_current_v030_repo_version() -> None:
    res = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "release_notes.py"), "v0.3.0"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert "v0.3 holdout results" in res.stdout
    assert "PyPI Trusted Publishing" not in res.stdout


def test_all_workflow_actions_are_sha_pinned() -> None:
    workflow_files = sorted(WORKFLOWS_DIR.glob("*.yml"))
    assert workflow_files
    for wf in workflow_files:
        for lineno, line in enumerate(wf.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = line.split("#", 1)[0].rstrip()
            m = USES_RE.match(stripped)
            if m:
                ref = m.group(1)
                assert PINNED_ACTION_RE.match(ref), f"{wf.name}:{lineno} unpinned action {ref}"


def test_release_workflow_verifies_all_artifacts_and_publishes_to_pypi_with_attestations() -> None:
    text = RELEASE_YML.read_text(encoding="utf-8")
    jobs = _job_blocks(text)
    assert {"check", "wheels", "sdist", "verify", "verify-sdist", "release", "pypi"} <= set(jobs)

    # Both x86_64 and aarch64 wheels must be verified on matching runners.
    verify = jobs["verify"]
    assert "arch: x86_64" in verify
    assert "arch: aarch64" in verify
    assert "runner: ubuntu-24.04-arm" in verify
    assert "name: wheel-linux-${{ matrix.arch }}" in verify

    # Source archive and PyPI metadata must be validated before publishing.
    verify_sdist = jobs["verify-sdist"]
    assert "needs: [wheels, sdist]" in verify_sdist
    assert 'twine@7.0.0 check --strict "$DIST"/*.whl "$DIST"/*.tar.gz' in verify_sdist
    assert '"$VENV/bin/pip" install "$DIST"/*.tar.gz' in verify_sdist

    # GitHub Release requires all build and verification jobs to pass.
    assert "needs: [wheels, sdist, verify, verify-sdist]" in jobs["release"]

    # PyPI job uses least-privilege Trusted Publishing (id-token: write only, no checkout)
    # with PEP 740 build attestations enabled.
    pypi = jobs["pypi"]
    assert "needs: [wheels, sdist, verify, verify-sdist, release]" in pypi
    assert "if: github.event_name == 'push' && github.repository == 'VirtualGPU/VirtualGPU'" in pypi
    assert "name: pypi" in pypi
    assert "id-token: write" in pypi
    assert "contents:" not in pypi
    assert "actions/checkout" not in pypi
    assert "pypa/gh-action-pypi-publish@" in pypi
    assert "attestations: true" in pypi

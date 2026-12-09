import re
from pathlib import Path

import tomllib

ROOT = Path(__file__).resolve().parents[2]


def test_fallback_version_matches_pyproject():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    init = (ROOT / "python/virtualgpu/__init__.py").read_text()
    assert re.search(r'__version__ = "([^"]+)"', init).group(1) == project

"""Exercise source hash and import closure rules without importing fixture modules."""

import ast

import pytest

from validation.holdout import sha256
from validation.v03_dependencies import DynamicSite, import_closure


def write_sources(root, sources):
    for path, source in sources.items():
        file = root / path
        file.parent.mkdir(exist_ok=True, parents=True)
        file.write_text(source, encoding="utf-8")
    return tuple(sources)


def test_lazy_relative_imports_and_package_initializers(tmp_path):
    sources = {
        "validation/start.py": "def later():\n    from virtualgpu.frontend import one\n",
        "python/virtualgpu/__init__.py": "from . import api\n",
        "python/virtualgpu/api.py": "",
        "python/virtualgpu/frontend/__init__.py": "",
        "python/virtualgpu/frontend/one.py": "from .. import other\nfrom . import inner\n",
        "python/virtualgpu/other.py": "",
        "python/virtualgpu/frontend/inner.py": "",
        "validation/unrelated.py": "eval('outside closure')\n",
    }
    tracked = write_sources(tmp_path, sources)
    assert import_closure(tmp_path, ("validation.start",), tracked, {}) == (
        sources.keys() - {"validation/unrelated.py"}
    )


@pytest.mark.parametrize(
    "source",
    (
        "import importlib as loader\nloader.import_module('unapproved')\n",
        "from importlib import import_module as load\nload('unapproved')\n",
        "eval('unapproved')\n",
        "exec('unapproved')\n",
        "import runpy\nrunpy.run_path('unapproved.py')\n",
        "from subprocess import run\nrun(['python3', '-m', 'unapproved'])\n",
    ),
)
def test_unmapped_dynamic_loading_and_python_process_execution_fail(tmp_path, source):
    tracked = write_sources(tmp_path, {"entry.py": source})
    with pytest.raises(ValueError, match="Unreviewed dynamic call"):
        import_closure(tmp_path, ("entry",), tracked, {})


def test_dynamic_mapping_cannot_move_to_changed_source(tmp_path):
    path = "entry.py"
    raw = "import importlib\ndef select(name):\n    importlib.import_module(name)\n"
    tracked = write_sources(tmp_path, {path: raw, "fixture_target.py": ""})
    expression = ast.dump(ast.parse("importlib.import_module(name)").body[0].value)
    site = DynamicSite(path, sha256(raw.encode()), ("select",), (3, 4), expression)
    approved = {site: ("fixture_target",)}
    assert import_closure(tmp_path, ("entry",), tracked, approved) == set(tracked)
    (tmp_path / path).write_text(raw + "# source changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unreviewed dynamic call"):
        import_closure(tmp_path, ("entry",), tracked, approved)


def test_both_approved_workload_modules_and_scoring_closures_are_bound():
    from validation import v03_plan, v03_predict, v03_score
    from validation.v03_dependencies import APPROVED_SITES

    root = v03_plan.REPO_ROOT
    tracked = v03_plan.git("ls-files", "-z", "--", "*.py").decode().rstrip("\0").split("\0")
    score = import_closure(root, ("validation.v03_score",), tracked, APPROVED_SITES)
    prediction = import_closure(
        root,
        v03_predict.PREDICTION_ROOTS,
        tracked,
        APPROVED_SITES,
    )
    assert {"validation/runner.py", "validation/attention.py"} <= score
    assert {"validation/runner.py", "validation/attention.py"} <= prediction
    assert "validation/v03_capture.py" not in score
    assert "validation/phase2_aot.py" not in score | prediction
    assert score | prediction <= set(v03_plan.SCORE_CODE)
    assert "validation/v03_near_l2_diagnostic.py" in v03_plan.SCORE_CODE
    v03_score.verify_scoring_dependencies()
    v03_predict.verify_prediction_dependencies()


def test_registered_compiler_sites_are_invalidated_by_source_change(tmp_path):
    from validation import v03_plan
    from validation.v03_dependencies import APPROVED_SITES

    compiler = "python/virtualgpu/frontend/compiler.py"
    source = (v03_plan.REPO_ROOT / compiler).read_text(encoding="utf-8")
    tracked = write_sources(
        tmp_path,
        {
            compiler: source,
            "validation/runner.py": "",
            "validation/attention.py": "",
        },
    )
    roots = ("virtualgpu.frontend.compiler",)
    assert import_closure(tmp_path, roots, tracked, APPROVED_SITES) == set(tracked)
    (tmp_path / compiler).write_text(source + "# different source\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unreviewed dynamic call"):
        import_closure(tmp_path, roots, tracked, APPROVED_SITES)

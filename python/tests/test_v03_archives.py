"""Test archive identities and scoring order without accessing workload inputs."""

import json
from copy import deepcopy

import pytest

from validation import v03_score
from validation.holdout import sha256
from validation.v02_inputs import DRAWS, SEED
from validation.v02_score import CACHES, METHODS
from validation.v03_coverage import freeze_coverage
from validation.v03_forecast_rows import SENSITIVITY_SCENARIOS
from validation.v03_ldmatrix import transform_sha256
from validation.v03_plan import DEVICES, FAMILIES

REVISION = "1" * 40
CODE = "2" * 40
DIGEST = "3" * 64


@pytest.fixture
def frozen_archives(tmp_path, monkeypatch):
    from validation import v03_archives

    monkeypatch.setattr(v03_archives, "diagnostic_source_digests", lambda *args: {})
    monkeypatch.setattr(v03_archives, "verify_geometry_before_release", lambda *args: None)
    cases = [{"case_id": "fixture", "config_ids": ["tile"]}]
    inputs = {
        family: {"devices": {device: {"cases": cases} for device in DEVICES}} for family in FAMILIES
    }
    inputs["attention"]["configs"] = [{"config_id": "tile", "num_stages": 2}]
    build = {"commit": REVISION, "dirty": False, "result_class": "formal"}
    failed = {
        cache: {method: {"tile": {"status": "unsupported", "build": build}} for method in METHODS}
        for cache in CACHES
    }
    names = {f"{device}-{family}" for device in DEVICES for family in FAMILIES}
    all_forecasts = {name: {"fixture": failed} for name in names}
    all_ir = {name: {"fixture": {"tile": {"status": "unsupported"}}} for name in names}
    rtx = {name for name in names if name.startswith("rtx4070-")}
    release = {
        "inputs": {"gemm": DIGEST, "attention": DIGEST, "history": DIGEST, "aot": DIGEST},
        "capture_profiles": {device: DIGEST for device in DEVICES},
    }
    freeze = {
        "score_code_commit": CODE,
        "revision": REVISION,
        "tag_object": REVISION,
        "release_sha256": DIGEST,
        "score_approval_sha256": DIGEST,
        "profiles": {"fixture": {"sha256": DIGEST}},
        "near_l2": {"path": "geometry.json", "sha256": DIGEST},
        "build": build,
        "fits": {"path": "fit.json", "sha256": DIGEST},
        "seals": {},
    }
    identity = {
        "revision": REVISION,
        "tag_object": REVISION,
        "prediction_code_commit": CODE,
        "profiles": freeze["profiles"],
        "fits": freeze["fits"],
        "inputs": release["inputs"],
        "draws": DRAWS,
        "seed": SEED,
        "build": build,
    }
    core_forecasts = {
        name: {"fixture": {cache: {"core": failed[cache]["core"]} for cache in CACHES}}
        for name in names
    }
    archives = {
        "official": {
            **identity,
            "role": "official",
            "id": "official",
            "forecasts": all_forecasts,
            "ir": all_ir,
        },
        "sensitivity": {
            **identity,
            "role": "sensitivity",
            "id": "sensitivity",
            "ir": {name: all_ir[name] for name in rtx},
            "scenarios": {
                scenario: {
                    "profile_sha256": DIGEST,
                    "forecasts": {name: all_forecasts[name] for name in rtx},
                }
                for scenario in sorted(SENSITIVITY_SCENARIOS)
            },
        },
        "ldmatrix": {
            **identity,
            "role": "control/ldmatrix",
            "id": "ldmatrix",
            "transform_sha256": transform_sha256(),
            "variants": {
                key: {"forecasts": deepcopy(core_forecasts), "ir": deepcopy(all_ir)}
                for key in ("corrected", "legacy")
            },
        },
    }

    def write():
        refs = {}
        for key, record in archives.items():
            path = tmp_path / (key + ".json")
            path.write_bytes(raw := json.dumps(record).encode())
            refs[key] = {"path": path.name, "sha256": sha256(raw)}
        freeze["forecast_coverage"] = freeze_coverage(
            {
                "official": archives["official"],
                "sensitivity": archives["sensitivity"],
                "control/ldmatrix": archives["ldmatrix"],
            }
        )
        freeze.update(
            predictions=refs["official"],
            sensitivity=refs["sensitivity"],
            controls={"ldmatrix": refs["ldmatrix"]},
        )

    return inputs, release, freeze, archives, write


@pytest.mark.parametrize(
    "change",
    (
        "swap",
        "missing",
        "unknown",
        "wrong-sha",
        "role",
        "identity",
        "tag-object",
        "build-identity",
        "cache",
        "sensitivity",
        "control_extra_method",
        "missing_official_copy",
        "coverage_receipt",
        "missing_geometry",
        "shared_copy",
        "sensitivity_shared_copy",
        "control",
    ),
)
def test_invalid_archives_stop_before_first_report_open(
    tmp_path, monkeypatch, frozen_archives, change
):
    inputs, release, freeze, archives, write = frozen_archives
    if change == "role":
        archives["ldmatrix"]["id"] = "sensitivity"
    if change == "identity":
        archives["ldmatrix"]["prediction_code_commit"] = REVISION
    if change == "tag-object":
        archives["official"]["tag_object"] = CODE
    if change == "build-identity":
        archives["ldmatrix"]["build"] = {**freeze["build"], "extra": True}
    if change == "cache":
        archives["official"]["forecasts"]["gb10-gemm"]["fixture"].pop("cold")
    if change == "control_extra_method":
        methods = archives["ldmatrix"]["variants"]["legacy"]["forecasts"]["gb10-gemm"]["fixture"][
            "cold"
        ]
        methods["roofline_wave"] = methods["core"]
    if change == "sensitivity":
        archives["sensitivity"]["scenarios"].pop(next(iter(SENSITIVITY_SCENARIOS)))
    if change == "control":
        archives["ldmatrix"]["variants"].pop("legacy")
    if change == "missing_official_copy":
        del archives["official"]["forecasts"]["gb10-gemm"]["fixture"]["warm"]["core"]["tile"]
    if change == "shared_copy":
        official = archives["official"]
        binding = {"status": "failed", "stage": "capture_aot", "reason": "fixture"}
        official["ir"]["gb10-gemm"]["fixture"]["tile"] = binding
        rows = deepcopy(official["forecasts"]["gb10-gemm"]["fixture"])
        for methods in rows.values():
            for by_key in methods.values():
                by_key["tile"].update(binding)
        rows["warm"]["roofline_wave"]["tile"] = {"status": "ok", "nominal_latency_ns": 2}
        official["forecasts"]["gb10-gemm"]["fixture"] = rows
    if change == "sensitivity_shared_copy":
        scenario = next(iter(archives["sensitivity"]["scenarios"].values()))
        rows = deepcopy(scenario["forecasts"]["rtx4070-gemm"]["fixture"])
        rows["warm"]["roofline_wave"]["tile"] = {
            "status": "failed",
            "stage": "capture_aot",
            "reason": "unexpected",
        }
        scenario["forecasts"]["rtx4070-gemm"]["fixture"] = rows
    write()
    if change == "missing_geometry":
        del freeze["near_l2"]
    if change == "coverage_receipt":
        freeze["forecast_coverage"]["unique_artifact_mismatches"] = [{"unexpected": True}]
    if change == "swap":
        freeze["predictions"], freeze["sensitivity"] = freeze["sensitivity"], freeze["predictions"]
    if change == "missing":
        freeze["controls"].clear()
    if change == "unknown":
        freeze["controls"]["unknown"] = freeze["predictions"]
    if change == "wrong-sha":
        freeze["predictions"]["sha256"] = DIGEST
    monkeypatch.setattr(v03_score, "verify_reports", lambda *a: pytest.fail("opened a report"))
    with pytest.raises(ValueError):
        v03_score.run_scoring(
            "main",
            tmp_path,
            tmp_path,
            tmp_path / "result.json",
            freeze,
            DIGEST,
            DIGEST,
            release,
            inputs,
        )
    assert not list(tmp_path.glob(".v03-score-*"))


def test_run_uses_only_official_rows_and_rejects_second_output(
    tmp_path, monkeypatch, frozen_archives
):
    inputs, release, freeze, archives, write = frozen_archives
    write()
    snapshots = object()
    marker = tmp_path / f".v03-score-{DIGEST}.started.json"

    def prepare(_freeze, _inputs, _root, _aot, official, capture_profiles):
        assert capture_profiles == release["capture_profiles"]
        assert official == archives["official"]["forecasts"]
        return {}

    def score(_collection, raw):
        assert raw is snapshots
        assert marker.is_file()
        return {f"{d}-{f}": {"pass": True, "cases": {}} for d in DEVICES for f in FAMILIES}

    monkeypatch.setattr(v03_score, "verify_published_seals", lambda *_: None)
    monkeypatch.setattr(v03_score, "prepare_collection", prepare)
    monkeypatch.setattr(v03_score, "verify_collection_reports", lambda _: snapshots)
    monkeypatch.setattr(v03_score, "score_collection", score)
    result = tmp_path / "result.json"
    v03_score.run_scoring(
        "main", tmp_path, tmp_path, result, freeze, DIGEST, DIGEST, release, inputs
    )
    first_result = result.read_bytes()
    with pytest.raises(FileExistsError):
        v03_score.run_scoring(
            "main",
            tmp_path,
            tmp_path,
            tmp_path / "second.json",
            freeze,
            DIGEST,
            DIGEST,
            release,
            inputs,
        )
    assert result.read_bytes() == first_result
    assert json.loads(result.read_bytes())["devices"] == {"gb10": True, "rtx4070": True}


def test_control_failure_keeps_published_score_and_blocks_reentry(
    tmp_path, monkeypatch, frozen_archives
):
    inputs, release, freeze, _, write = frozen_archives
    write()
    result = tmp_path / "result.json"
    unchanged = {}

    def control(*args):
        unchanged["bytes"] = result.read_bytes()
        raise ValueError("injected control failure")

    monkeypatch.setattr(v03_score, "verify_published_seals", lambda *_: None)
    monkeypatch.setattr(v03_score, "prepare_collection", lambda *args: {})
    monkeypatch.setattr(v03_score, "verify_collection_reports", lambda _: {})
    monkeypatch.setattr(
        v03_score,
        "score_collection",
        lambda *_: {f"{d}-{f}": {"pass": True, "cases": {}} for d in DEVICES for f in FAMILIES},
    )
    monkeypatch.setattr(v03_score, "ldmatrix_report", control)
    with pytest.raises(ValueError, match="injected control failure"):
        v03_score.run_scoring(
            "main", tmp_path, tmp_path, result, freeze, DIGEST, DIGEST, release, inputs
        )
    assert result.read_bytes() == unchanged["bytes"]
    with pytest.raises(FileExistsError):
        v03_score.run_scoring(
            "main",
            tmp_path,
            tmp_path,
            tmp_path / "retry.json",
            freeze,
            DIGEST,
            DIGEST,
            release,
            inputs,
        )

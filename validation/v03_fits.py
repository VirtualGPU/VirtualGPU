"""Validate the single provenance-bound v0.3 historical fit bundle."""

import json
import math
from subprocess import CalledProcessError

import numpy as np

from validation.holdout import sha256
from validation.neusight import EfficiencyFit
from validation.v02_score import require_digest
from validation.v03_artifacts import open_archive, unique_object
from validation.v03_plan import git, require_ancestor

HISTORICAL_MANIFEST = "e0128ad31f379973ea23bc06572dd1040bf4a348670bae1c04ee05dffd26c79b"
TRAINING_REGISTRATION = "validation/v03-training-profile-amendment.md"
APPROVED_STATUS = b"**Status: approved by both project owners.**"
FIT_CODE = (
    "validation/attention_baseline.py",
    "validation/baseline.py",
    "validation/neusight.py",
    "validation/v03_historical_features.py",
    "validation/v03_historical_inputs.py",
    "validation/v03_fit_historical.py",
    "validation/score.py",
)
FEATURE_WIDTHS = {"gemm": 13, "attention": 14}
SOURCES = {
    "rtx4070-m2-development": ("gemm", "rtx4070", "development", 510),
    "rtx4070-phase1-workload": ("gemm", "rtx4070", "holdout", 648),
    "gb10-phase2-primary": ("gemm", "gb10", "development", 510),
    "gb10-phase2-secondary": ("gemm", "gb10", "holdout", 648),
    "rtx4070-v02-gemm": ("gemm", "rtx4070", "holdout", 648),
    "gb10-v02-gemm": ("gemm", "gb10", "holdout", 648),
    "rtx4070-attention-development": ("attention", "rtx4070", "development", 376),
    "rtx4070-attention-holdout": ("attention", "rtx4070", "holdout", 376),
    "gb10-v02-attention": ("attention", "gb10", "holdout", 376),
}
FIT_SETTINGS = {
    "target": "log(max(((measured_ns - launch_ns) / waves) / wave_floor_ns, 1.0))",
    "normalization": "feature_mean_population_std_zero_to_one",
    "ridge_penalty": 1.0,
}


def _checked_sources(sources):
    expected = {
        source: {"family": family, "device": device, "split": split, "rows": count}
        for source, (family, device, split, count) in SOURCES.items()
    }
    if sources != expected:
        raise ValueError(
            "Historical training sources, splits or row counts differ from registration"
        )


def _coefficients(row, width, count):
    if not isinstance(row, dict) or set(row) != {
        "center",
        "scale",
        "weights",
        "intercept",
        "training_inputs_sha256",
        "feature_matrix_sha256",
        "target",
    }:
        raise ValueError("Unexpected frozen fit fields")
    arrays = []
    for name in ("center", "scale", "weights"):
        values = row[name]
        if (
            not isinstance(values, list)
            or len(values) != width
            or any(type(value) not in (int, float) or not math.isfinite(value) for value in values)
        ):
            raise ValueError(f"Invalid {name} in frozen fit")
        arrays.append(np.asarray(values, dtype=float))
    center, scale, weights = arrays
    intercept = row["intercept"]
    if not (scale > 0).all() or type(intercept) not in (int, float) or not math.isfinite(intercept):
        raise ValueError("Invalid scale or intercept in frozen fit")
    target = row["target"]
    if (
        not isinstance(target, list)
        or len(target) != count
        or any(
            type(value) not in (int, float) or not math.isfinite(value) or value < 0
            for value in target
        )
    ):
        raise ValueError("Invalid frozen fit targets")
    for key in ("training_inputs_sha256", "feature_matrix_sha256"):
        require_digest(row[key], key)
    return EfficiencyFit(center, scale, weights, float(intercept))


def _json_object(raw):
    value = json.loads(raw, object_pairs_hook=unique_object)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object in historical fit provenance")
    return value


def _read_blob(revision, path):
    try:
        return git("show", f"{revision}:{path}")
    except (CalledProcessError, FileNotFoundError) as exc:
        raise ValueError("Required historical fit input is missing from the checked tree") from exc


def _published_addition(main, revision, path):
    changes = git("log", "--first-parent", "--format=%H", main, "--", path).decode().splitlines()
    if len(changes) != 1:
        raise ValueError("Historical fit records must be published once and remain unchanged")
    commit = changes[0]
    added = (
        git("diff", "--name-status", "--find-renames", f"{commit}^1", commit).decode().splitlines()
    )
    if f"A\t{path}" not in added:
        raise ValueError("Historical fit records must be introduced by an addition")
    require_ancestor(commit, revision)
    return commit


def load_fit_bundle(raw, digest, *, revision, tag_object, build, profiles, approval):
    """Validate the pre-tag bundle and coefficients without fitting or reading labels."""
    require_digest(digest, "Fit bundle")
    if sha256(raw) != digest:
        raise ValueError("Fit bundle SHA-256 mismatch")
    package = _json_object(raw)
    if not isinstance(approval, dict) or approval.get("status") != "training_profiles_approved":
        raise ValueError("The tag lacks the approved historical training registration")
    if approval.get("profiles") != profiles or approval.get("settings") != FIT_SETTINGS:
        raise ValueError("Training profiles or fit settings differ from the registered approval")
    profile_digests = {device: row["sha256"] for device, row in profiles.items()}
    expected = {
        "core_revision": revision,
        "tag_object": tag_object,
        "build": build,
        "profile_sha256": profile_digests,
        "training_profile_sha256": profile_digests,
        "historical_manifest_sha256": HISTORICAL_MANIFEST,
        "settings": FIT_SETTINGS,
        "registration": approval["registration"],
        "feature_code_sha256": approval["feature_code_sha256"],
    }
    fields = {"fits", "sources", "training_inventory", "runtime"}
    if set(package) != set(expected) | fields or any(
        package.get(key) != value for key, value in expected.items()
    ):
        raise ValueError("Frozen fit provenance differs from its reviewed inputs")
    _checked_sources(package["sources"])
    inventory = package["training_inventory"]
    if (
        not isinstance(inventory, dict)
        or set(inventory) != {"rows", "sha256"}
        or inventory["rows"] != 4740
    ):
        raise ValueError("Frozen fit does not bind all 4,740 historical rows")
    require_digest(inventory["sha256"], "Historical ordered row inventory")
    runtime = package["runtime"]
    if (
        not isinstance(runtime, dict)
        or set(runtime) != {"numpy", "python", "environment_sha256"}
        or any(
            not isinstance(runtime[name], str) or not runtime[name] for name in ("numpy", "python")
        )
    ):
        raise ValueError("Missing frozen fit runtime")
    require_digest(runtime["environment_sha256"], "Fit runtime environment")
    if not isinstance(package["fits"], dict) or package["fits"].keys() != FEATURE_WIDTHS.keys():
        raise ValueError("One GEMM and one attention fit are required")
    return {
        family: _coefficients(
            package["fits"][family],
            width,
            sum(count for name, _, _, count in SOURCES.values() if name == family),
        )
        for family, width in FEATURE_WIDTHS.items()
    }


def tagged_training_approval(main, revision, profiles):
    """Bind the approved mainline training amendment and fit sources into the tag."""
    if git("rev-parse", "--is-shallow-repository").strip() != b"false":
        raise ValueError("Training registration verification requires complete Git history")
    raw = _read_blob(revision, TRAINING_REGISTRATION)
    approved_at = _published_addition(main, revision, TRAINING_REGISTRATION)
    if APPROVED_STATUS not in raw.splitlines() or raw != _read_blob(
        approved_at, TRAINING_REGISTRATION
    ):
        raise ValueError("The tag lacks the unchanged approved historical training registration")
    for profile in profiles.values():
        if (
            profile["path"].encode() not in raw
            or profile["sha256"].encode() not in raw
            or sha256(_read_blob(revision, profile["path"])) != profile["sha256"]
        ):
            raise ValueError("Training profile binding differs from the approved tagged inputs")
    return {
        "status": "training_profiles_approved",
        "profiles": profiles,
        "settings": FIT_SETTINGS,
        "registration": {
            "commit": approved_at,
            "path": TRAINING_REGISTRATION,
            "sha256": sha256(raw),
        },
        "feature_code_sha256": {path: sha256(_read_blob(revision, path)) for path in FIT_CODE},
    }


def load_bound_fit(root, fit_path, fit_sha256, *, expected_binding=None, **identity):
    """Read the explicit post-tag file and verify its identity against the tag."""
    ref = {"path": fit_path, "sha256": fit_sha256}
    if expected_binding is not None and expected_binding != ref:
        raise ValueError("The requested fit differs from the published freeze reference")
    with open_archive(root, fit_path) as (stream, _):
        raw = stream.read()
    return load_fit_bundle(raw, fit_sha256, **identity)

"""Row checks and numerical fit for authorized v0.3 historical training."""

import math
from hashlib import sha256
from pathlib import Path
from statistics import median

import numpy as np

from validation import neusight

NEUSIGHT_SHA256 = "b1fc317d0357accc103bcf2bbe2b2463f08ecdccf89a91cdbfb3032c7b4e814b"
SAMPLES_PER_ROW = 30


def _finite_number(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def historical_median(samples):
    """Reduce one row after the three effective sessions have been verified."""
    if len(samples) != SAMPLES_PER_ROW or any(
        not _finite_number(sample) or sample <= 0 for sample in samples
    ):
        raise ValueError("Expected 30 finite positive historical timing samples")
    result = median(samples)
    if not math.isfinite(result):
        raise ValueError("Historical timing median is not finite")
    return result


def _validate_rows(rows):
    if not rows:
        raise ValueError("Historical fitting requires at least one training row")
    width = None
    for row in rows:
        if row.get("split") not in ("development", "holdout"):
            raise ValueError("Expected the original historical training split")
        measured = row.get("measured_ns")
        if not _finite_number(measured) or measured <= 0:
            raise ValueError("Expected a finite positive historical timing median")
        tile = row.get("tile")
        if not isinstance(tile, neusight.TileFeatures):
            raise ValueError("Expected verified historical tile features")
        if (
            type(tile.waves) is not int
            or tile.waves <= 0
            or not _finite_number(tile.waves)
            or not _finite_number(tile.wave_floor_ns)
            or tile.wave_floor_ns <= 0
            or not _finite_number(tile.launch_ns)
            or tile.launch_ns < 0
        ):
            raise ValueError("Invalid historical wave or launch provenance")
        if not tile.values or not all(_finite_number(value) for value in tile.values):
            raise ValueError("Expected finite nonempty historical tile features")
        if width is None:
            width = len(tile.values)
        if len(tile.values) != width:
            raise ValueError("Historical training rows must share the same feature width")


def fit_historical(rows):
    """Fit already authorized rows in their fixed order and return the fit and target."""
    if sha256(Path(neusight.__file__).read_bytes()).hexdigest() != NEUSIGHT_SHA256:
        raise ValueError("The frozen NeuSight numerical reference has changed")
    _validate_rows(rows)
    matrix = np.asarray([row["tile"].values for row in rows], dtype=float)
    # The finite input check precedes numeric equality. Both zero signs are equal here.
    constant = np.flatnonzero(matrix.min(axis=0) == matrix.max(axis=0))
    if constant.size:
        raise ValueError(f"Exact constant feature column: {constant[0]}")

    # Keep these operations bit-identical to neusight.fit with penalty 1.0.
    # Eligibility is established by the historical input checks. Keep the original split.
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            center = matrix.mean(axis=0)
            scale = matrix.std(axis=0)
            scale[scale == 0] = 1.0
            normalized = (matrix - center) / scale
    except FloatingPointError as error:
        raise ValueError("Historical feature normalization is not finite") from error

    if not all(np.isfinite(array).all() for array in (center, scale, normalized)):
        raise ValueError("Historical feature normalization is not finite")

    target = []
    for row in rows:
        tile = row["tile"]
        wave_ns = (row["measured_ns"] - tile.launch_ns) / tile.waves
        inverse_efficiency = wave_ns / tile.wave_floor_ns
        if not math.isfinite(inverse_efficiency):
            raise ValueError("Historical inverse-efficiency target is not finite")
        target.append(math.log(max(inverse_efficiency, 1.0)))
    target = np.asarray(target)
    intercept = float(target.mean())

    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            ridge = normalized.T @ normalized + 1.0 * np.eye(matrix.shape[1])
            response = normalized.T @ (target - intercept)
    except FloatingPointError as error:
        raise ValueError("Historical ridge system is not finite") from error
    if not np.isfinite(ridge).all() or not np.isfinite(response).all():
        raise ValueError("Historical ridge system is not finite")

    try:
        weights = np.linalg.solve(ridge, response)
    except np.linalg.LinAlgError as error:
        raise ValueError("Historical ridge solve failed") from error
    if not np.isfinite(weights).all():
        raise ValueError("Historical fitting produced nonfinite weights")
    return neusight.EfficiencyFit(center, scale, weights, intercept), target

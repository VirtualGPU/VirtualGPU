"""Historical fit workflow helpers for synthetic contract checks.

The formal entry points depend on the reviewed transport and release
bindings. This module does not open historical reports or start a stage.
"""

import json
import math
import os
from hashlib import sha256
from itertools import pairwise
from pathlib import Path
from tempfile import NamedTemporaryFile

from validation.v03_artifacts import open_archive, unique_object
from validation.v03_fits import SOURCES
from validation.v03_historical_fit import ROW_IDENTITY, checked_tile, fit_historical, row_identity

_FAMILIES = ("gemm", "attention")


def _index_rows(rows, family):
    indexed = {}
    for row in rows:
        key = row_identity(row)
        source = SOURCES.get(row["source"])
        if source is None or source[:3] != (family, row["device"], row["original_split"]):
            raise ValueError(f"Historical source provenance differs from registration: {key}")
        if key in indexed:
            raise ValueError(f"Duplicate historical row: {key}")
        indexed[key] = row
    return indexed


def order_rows(rows, expected_inventory):
    """Validate outer families and row provenance before ordering stage 1 rows."""
    if any(
        type(data) is not dict or data.keys() != set(_FAMILIES)
        for data in (rows, expected_inventory)
    ):
        raise ValueError("Expected outer GEMM and attention families")
    result = {}
    for family in _FAMILIES:
        expected = _index_rows(expected_inventory[family], family)
        actual = _index_rows(rows[family], family)
        if expected.keys() != actual.keys():
            raise ValueError(f"Missing or extra historical matrix rows in {family}")
        for key, row in actual.items():
            if any(row[field] != expected[key][field] for field in ROW_IDENTITY):
                raise ValueError(f"Historical row provenance changed: {key}")
            checked_tile(row, family)
        result[family] = [actual[key] for key in sorted(actual)]
    return result


def canonical_json(data):
    """Use the v0.2 writer's finite, compact JSON byte convention."""
    return (json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode(
        "utf-8"
    )


def _nonfinite_json(value):
    raise ValueError(f"Nonfinite historical JSON number: {value}")


def _finite_json_float(value):
    parsed = float(value)
    if not math.isfinite(parsed):
        _nonfinite_json(value)
    return parsed


def read_fixed_json(raw, expected_sha256):
    """Require the caller's digest and the canonical bytes before consuming a fixed matrix."""
    if sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("Fixed historical JSON SHA-256 mismatch")
    try:
        data = json.loads(
            raw,
            object_pairs_hook=unique_object,
            parse_constant=_nonfinite_json,
            parse_float=_finite_json_float,
        )
        canonical = canonical_json(data)
    except RecursionError:
        raise ValueError("Historical JSON nesting is too deep") from None
    if canonical != raw:
        raise ValueError("Expected canonical historical JSON bytes")
    return data


def read_fixed_file(path, expected_sha256):
    """Read the same bytes that are SHA-checked, rejecting symlinked path components."""
    path = Path(path).absolute()
    relative = path.relative_to(path.anchor).as_posix()
    with open_archive(path.anchor, relative) as (stream, identity):
        before = os.fstat(stream.fileno())
        raw = stream.read()
        with open_archive(path.anchor, relative) as (current, current_identity):
            after = os.fstat(current.fileno())
            if current_identity != identity or (
                before.st_size,
                before.st_mtime_ns,
                before.st_ctime_ns,
            ) != (after.st_size, after.st_mtime_ns, after.st_ctime_ns):
                raise ValueError("Fixed historical JSON path was replaced while reading")
    return read_fixed_json(raw, expected_sha256)


def solve_families(training):
    """Check both row orders before invoking either family solver."""
    if training.keys() != set(_FAMILIES) or any(not training[family] for family in _FAMILIES):
        raise ValueError("Expected nonempty GEMM and attention training rows")
    for family in _FAMILIES:
        keys = map(row_identity, training[family])
        if any(left >= right for left, right in pairwise(keys)):
            raise ValueError(f"Historical {family} row keys must be strictly increasing")
    return {family: fit_historical(training[family], family=family) for family in _FAMILIES}


def _sync_directory(path):
    directory = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def publish_once(output, marker, *, attempt, build):
    """Reserve the authorized attempt, then publish a complete JSON without replacement."""
    if output.resolve() == marker.resolve() or os.path.lexists(output):
        raise FileExistsError("Expected a new historical output distinct from the attempt marker")
    with marker.open("xb") as stream:
        stream.write(canonical_json(attempt))
        stream.flush()
        os.fsync(stream.fileno())
    _sync_directory(marker.parent)

    raw = canonical_json(build())
    with NamedTemporaryFile(dir=output.parent, prefix=f".{output.name}.", delete=False) as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    os.link(stream.name, output)
    os.unlink(stream.name)
    _sync_directory(output.parent)

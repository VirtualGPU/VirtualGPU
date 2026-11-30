"""Historical fit workflow helpers for synthetic contract checks.

The formal entry points depend on the reviewed transport and release
bindings. This module does not open historical reports or start a stage.
"""

import json
import os
from hashlib import sha256
from tempfile import NamedTemporaryFile

from validation.v03_historical_fit import fit_historical

_ROW_KEY = ("source", "case_id", "config_id", "cache")
_ROW_IDENTITY = (*_ROW_KEY, "device", "family", "original_split")
_FAMILIES = ("gemm", "attention")


def _index_rows(rows):
    indexed = {}
    for row in rows:
        if any(type(row.get(field)) is not str or not row[field] for field in _ROW_IDENTITY):
            raise ValueError("Invalid historical row identity")
        if (
            row["cache"] not in ("cold", "warm")
            or row["original_split"] not in ("development", "holdout")
            or row["device"] not in ("gb10", "rtx4070")
            or row["family"] not in _FAMILIES
        ):
            raise ValueError("Invalid historical row identity")
        key = (row["family"], *(row[field] for field in _ROW_KEY))
        if key in indexed:
            raise ValueError(f"Duplicate historical row: {key}")
        indexed[key] = row
    return indexed


def order_rows(rows, expected_inventory):
    """Validate identities against an independent inventory, then sort within each family."""
    expected = _index_rows(expected_inventory)
    actual = _index_rows(rows)
    if expected.keys() != actual.keys():
        raise ValueError("Missing or extra historical matrix rows")
    for key, row in actual.items():
        if any(row[field] != expected[key][field] for field in _ROW_IDENTITY):
            raise ValueError(f"Historical row provenance changed: {key}")
    result = {family: [] for family in _FAMILIES}
    for key in sorted(actual):
        result[key[0]].append(actual[key])
    return result


def canonical_json(data):
    """Use the v0.2 writer's finite, compact JSON byte convention."""
    return (json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode(
        "utf-8"
    )


def _unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON object key")
    return result


def read_fixed_json(raw, expected_sha256):
    """Require the caller's digest and the canonical bytes before consuming a fixed matrix."""
    if sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("Fixed historical JSON SHA-256 mismatch")
    data = json.loads(raw, object_pairs_hook=_unique_object)
    if canonical_json(data) != raw:
        raise ValueError("Expected canonical historical JSON bytes")
    return data


def solve_families(training):
    """Invoke the numerical solver once per family, in registered order."""
    if training.keys() != set(_FAMILIES) or any(not training[family] for family in _FAMILIES):
        raise ValueError("Expected nonempty GEMM and attention training rows")
    return {family: fit_historical(training[family]) for family in _FAMILIES}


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

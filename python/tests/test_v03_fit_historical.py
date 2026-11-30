"""Verify the historical workflow helpers without a real report or fitted artifact."""

import math
import os
import struct
from hashlib import sha256

import pytest

from validation import v03_fit_historical as workflow


def identity(case_id, *, cache="warm", split="holdout", device="gb10", family="gemm"):
    return {
        "source": f"{device}-{family}",
        "case_id": case_id,
        "config_id": "fixture",
        "cache": cache,
        "device": device,
        "family": family,
        "original_split": split,
    }


def test_order_rows_uses_python_string_order_and_keeps_the_original_split():
    rows = [
        identity("case2"),
        identity("case10"),
        identity("case2", cache="cold"),
        identity("Case2"),
        identity("case1", device="rtx4070", split="development"),
        identity("case2", family="attention"),
    ]
    ordered = workflow.order_rows(rows, reversed(rows))
    assert list(ordered) == ["gemm", "attention"]
    assert ordered["gemm"] == [rows[i] for i in (3, 1, 2, 0, 4)]
    assert ordered["attention"] == [rows[5]]
    assert rows[0]["original_split"] == "holdout"


@pytest.mark.parametrize("change", ["duplicate", "missing", "extra", "split", "device", "family"])
def test_matrix_inventory_rejects_identity_drift(change):
    expected = [identity("case1"), identity("case2")]
    rows = [dict(row) for row in expected]
    if change == "duplicate":
        rows.append(rows[0])
    elif change == "missing":
        del rows[0]
    elif change == "extra":
        rows.append(identity("case3"))
    else:
        key, value = {
            "split": ("original_split", "development"),
            "device": ("device", "rtx4070"),
            "family": ("family", "attention"),
        }[change]
        rows[0][key] = value
    with pytest.raises(ValueError, match="Duplicate|Missing or extra|provenance changed"):
        workflow.order_rows(rows, expected)


def test_inventory_with_duplicate_expectations_stops():
    row = identity("case1")
    with pytest.raises(ValueError, match="Duplicate"):
        workflow.order_rows([row], [row, row])


def test_canonical_json_retains_signed_zero_and_round_trips_binary64():
    numbers = [-0.0, 0.0, 1.0, math.nextafter(1.0, 2.0), math.ulp(0.0)]
    data = {"z": numbers, "a": "\u03bb"}
    raw = workflow.canonical_json(data)
    assert raw.startswith(b'{"a":"\\u03bb","z":[-0.0,0.0,')
    assert raw.endswith(b"]}\n")
    restored = workflow.read_fixed_json(raw, sha256(raw).hexdigest())
    assert [struct.pack(">d", x) for x in restored["z"]] == [struct.pack(">d", x) for x in numbers]


@pytest.mark.parametrize(
    "raw,reason",
    [
        (b'{"a":1,"a":2}\n', "Duplicate JSON object key"),
        (b'{"a":NaN}\n', "not JSON compliant"),
        (b'{"a":1e999}\n', "not JSON compliant"),
        (b'{"a": 2}\n', "canonical historical JSON"),
    ],
)
def test_invalid_or_noncanonical_matrix_json_is_rejected(raw, reason):
    with pytest.raises(ValueError, match=reason):
        workflow.read_fixed_json(raw, sha256(raw).hexdigest())


def test_wrong_matrix_sha_is_rejected():
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        workflow.read_fixed_json(b"{}\n", sha256(b"[]\n").hexdigest())


def test_fit_order_and_atomic_publication(tmp_path, monkeypatch):
    output = tmp_path / "fit.json"
    marker = tmp_path / "fit.started"
    calls = []

    def solve(rows):
        assert marker.exists() and not output.exists()
        calls.append(rows[0])
        return rows[0]

    monkeypatch.setattr(workflow, "fit_historical", solve)
    workflow.publish_once(
        output,
        marker,
        attempt={"stage": "synthetic-fit"},
        build=lambda: workflow.solve_families({"attention": ["attention"], "gemm": ["gemm"]}),
    )
    assert calls == ["gemm", "attention"]
    assert output.read_bytes() == b'{"attention":"attention","gemm":"gemm"}\n'
    assert marker.read_bytes() == b'{"stage":"synthetic-fit"}\n'
    assert set(tmp_path.iterdir()) == {marker, output}


def test_second_family_error_leaves_a_marker_but_no_partial_fit(tmp_path, monkeypatch):
    output = tmp_path / "fit.json"
    marker = tmp_path / "fit.started"
    calls = []

    def solve(rows):
        calls.append(rows[0])
        if rows[0] == "attention":
            raise RuntimeError("synthetic failure")
        return "gemm"

    monkeypatch.setattr(workflow, "fit_historical", solve)

    def build():
        return workflow.solve_families({"gemm": ["gemm"], "attention": ["attention"]})

    with pytest.raises(RuntimeError, match="synthetic failure"):
        workflow.publish_once(output, marker, attempt={}, build=build)
    assert marker.exists() and not output.exists()
    with pytest.raises(FileExistsError):
        workflow.publish_once(output, marker, attempt={}, build=build)
    assert calls == ["gemm", "attention"]


def test_atomic_link_preserves_competing_output_and_attempt(tmp_path, monkeypatch):
    output = tmp_path / "fit.json"
    marker = tmp_path / "fit.started"
    real_link = os.link

    def competing_link(source, target):
        output.write_bytes(b"existing\n")
        real_link(source, target)

    monkeypatch.setattr(workflow.os, "link", competing_link)
    with pytest.raises(FileExistsError):
        workflow.publish_once(output, marker, attempt={}, build=lambda: {"synthetic": True})
    assert output.read_bytes() == b"existing\n"
    assert marker.exists()
    assert [p.read_bytes() for p in tmp_path.glob(".fit.json.*")] == [b'{"synthetic":true}\n']


def test_already_published_output_never_starts_work(tmp_path):
    marker = tmp_path / "fit.started"
    output = tmp_path / "fit.json"
    output.write_bytes(b"existing\n")
    with pytest.raises(FileExistsError):
        workflow.publish_once(
            output, marker, attempt={}, build=lambda: pytest.fail("unexpected fit")
        )
    assert not marker.exists()


def test_interruption_consumes_the_attempt_without_creating_output(tmp_path):
    marker = tmp_path / "matrix.started"
    output = tmp_path / "matrix.json"

    def interrupt():
        assert marker.exists()
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        workflow.publish_once(output, marker, attempt={}, build=interrupt)
    assert marker.exists() and not output.exists()
    with pytest.raises(FileExistsError):
        workflow.publish_once(output, marker, attempt={}, build=lambda: pytest.fail("retry"))


def test_dangling_output_symlink_does_not_start_work(tmp_path):
    marker = tmp_path / "matrix.started"
    output = tmp_path / "matrix.json"
    output.symlink_to(tmp_path / "missing")
    with pytest.raises(FileExistsError):
        workflow.publish_once(output, marker, attempt={}, build=lambda: pytest.fail("work"))
    assert output.is_symlink() and not marker.exists()

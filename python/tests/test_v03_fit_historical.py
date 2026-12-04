"""Verify the historical workflow helpers without a real report or fitted artifact."""

import math
import os
import struct
from contextlib import contextmanager
from hashlib import sha256

import pytest

from validation import v03_fit_historical as workflow


def matrix_row(case_id, *, cache="warm", split="holdout", device="gb10", family="gemm"):
    return {
        "source": {
            ("gb10", "gemm"): "gb10-v02-gemm",
            ("gb10", "attention"): "gb10-v02-attention",
            ("rtx4070", "gemm"): "rtx4070-m2-development",
        }[device, family],
        "case_id": case_id,
        "config_id": "fixture",
        "cache": cache,
        "device": device,
        "sample_count": 30,
        "measured_ns": 30.0,
        "tile": {
            "values": [1.0] * {"gemm": 13, "attention": 14}[family],
            "launch_ns": 0.0,
            "waves": 1,
            "wave_floor_ns": 2.0,
        },
        "original_split": split,
    }


def by_family(gemm, attention=()):
    return {"gemm": gemm, "attention": attention}


def test_order_rows_uses_python_string_order_and_keeps_the_original_split():
    rows = [
        matrix_row("case2"),
        matrix_row("case10"),
        matrix_row("case2", cache="cold"),
        matrix_row("Case2"),
        matrix_row("case1", device="rtx4070", split="development"),
        matrix_row("case2", family="attention"),
    ]
    ordered = workflow.order_rows(by_family(rows[:5], rows[5:]), by_family(rows[4::-1], rows[5:]))
    assert list(ordered) == ["gemm", "attention"]
    assert ordered["gemm"] == [rows[i] for i in (3, 1, 2, 0, 4)]
    assert ordered["attention"] == [rows[5]]
    assert rows[0]["original_split"] == "holdout"


@pytest.mark.parametrize("change", ["duplicate", "missing", "extra", "split", "device", "family"])
def test_matrix_inventory_rejects_identity_drift(change):
    expected = [matrix_row("case1"), matrix_row("case2")]
    rows = [dict(row) for row in expected]
    if change == "duplicate":
        rows.append(rows[0])
    elif change == "missing":
        del rows[0]
    elif change == "extra":
        rows.append(matrix_row("case3"))
    else:
        key, value = {
            "split": ("original_split", "development"),
            "device": ("device", "rtx4070"),
            "family": ("family", "attention"),
        }[change]
        rows[0][key] = value
    with pytest.raises(
        ValueError, match="Duplicate|Missing or extra|provenance differs|matrix row fields"
    ):
        workflow.order_rows(by_family(rows), by_family(expected))


def test_inventory_with_duplicate_expectations_stops():
    row = matrix_row("case1")
    with pytest.raises(ValueError, match="Duplicate"):
        workflow.order_rows(by_family([row]), by_family([row, row]))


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
        (b'{"a":1,"a":2}\n', "Duplicate JSON key"),
        (b'{"a":NaN}\n', "Nonfinite historical JSON"),
        (b'{"a":Infinity}\n', "Nonfinite historical JSON"),
        (b'{"a":-Infinity}\n', "Nonfinite historical JSON"),
        (b'{"row":{"key":1,"key":2}}\n', "Duplicate JSON key"),
        (b'{"a":1e999}\n', "Nonfinite historical JSON"),
        (b'{"a": 2}\n', "canonical historical JSON"),
        (b'{"a":"\xff"}\n', "UTF-8|utf-8"),
        (b"\xef\xbb\xbf{}\n", "canonical historical JSON"),
        ("{}\n".encode("utf-16"), "canonical historical JSON"),
        ("{}\n".encode("utf-32"), "canonical historical JSON"),
        (b'{"a":' + b"1" * 5000 + b"}\n", "limit"),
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

    def solve(rows, *, family):
        assert marker.exists() and not output.exists()
        assert rows[0]["case_id"] == family
        calls.append(family)
        return family

    monkeypatch.setattr(workflow, "fit_historical", solve)
    workflow.publish_once(
        output,
        marker,
        attempt={"stage": "synthetic-fit"},
        build=lambda: workflow.solve_families(
            {
                "attention": [matrix_row("attention", family="attention")],
                "gemm": [matrix_row("gemm")],
            }
        ),
    )
    assert calls == ["gemm", "attention"]
    assert output.read_bytes() == b'{"attention":"attention","gemm":"gemm"}\n'
    assert marker.read_bytes() == b'{"stage":"synthetic-fit"}\n'
    assert set(tmp_path.iterdir()) == {marker, output}


def test_second_family_error_leaves_a_marker_but_no_partial_fit(tmp_path, monkeypatch):
    output = tmp_path / "fit.json"
    marker = tmp_path / "fit.started"
    calls = []

    def solve(rows, *, family):
        assert rows[0]["case_id"] == family
        calls.append(family)
        if family == "attention":
            raise RuntimeError("synthetic failure")
        return "gemm"

    monkeypatch.setattr(workflow, "fit_historical", solve)

    def build():
        return workflow.solve_families(
            by_family([matrix_row("gemm")], [matrix_row("attention", family="attention")])
        )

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


def test_order_rows_rejects_unknown_outer_family():
    with pytest.raises(ValueError, match="outer GEMM and attention"):
        workflow.order_rows({"gemm": [], "other": []}, by_family([]))


def test_order_rows_rejects_a_source_in_the_wrong_outer_family():
    row = matrix_row("case", family="attention")
    with pytest.raises(ValueError, match="source provenance"):
        workflow.order_rows(by_family([row]), by_family([]))


@pytest.mark.parametrize("placement", ["file", "parent"])
def test_read_fixed_file_rejects_symlink_components(tmp_path, placement):
    data = b"{}\n"
    real = tmp_path / "real"
    real.mkdir()
    (real / "matrix.json").write_bytes(data)
    if placement == "file":
        link = tmp_path / "matrix.json"
        link.symlink_to(real / "matrix.json")
    else:
        parent = tmp_path / "linked"
        parent.symlink_to(real, target_is_directory=True)
        link = parent / "matrix.json"
    with pytest.raises(OSError):
        workflow.read_fixed_file(link, sha256(data).hexdigest())


def test_read_fixed_file_checks_actual_bytes(tmp_path):
    matrix = tmp_path / "matrix.json"
    matrix.write_bytes(b"{}\n")
    assert workflow.read_fixed_file(matrix, sha256(b"{}\n").hexdigest()) == {}
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        workflow.read_fixed_file(matrix, sha256(b"[]\n").hexdigest())


def test_read_fixed_file_rejects_same_byte_path_replacement(tmp_path, monkeypatch):
    data = b"{}\n"
    matrix = tmp_path / "matrix.json"
    replacement = tmp_path / "replacement.json"
    for path in (matrix, replacement):
        path.write_bytes(data)
    open_archive = workflow.open_archive

    @contextmanager
    def replace_after_open(root, relative):
        with open_archive(root, relative) as opened:
            if replacement.exists():
                replacement.replace(matrix)
            yield opened

    monkeypatch.setattr(workflow, "open_archive", replace_after_open)
    with pytest.raises(ValueError, match="replaced while reading"):
        workflow.read_fixed_file(matrix, sha256(data).hexdigest())


def test_synthetic_matrix_publication_feeds_both_numerical_fits(tmp_path):
    rows = by_family(
        [matrix_row(f"case{i}") for i in (2, 0, 1)],
        [matrix_row(f"case{i}", family="attention") for i in (2, 0, 1)],
    )
    for family_rows in rows.values():
        for i, row in enumerate(family_rows):
            row["tile"]["values"] = [float((i + 1) * value) for value in row["tile"]["values"]]
            row["measured_ns"] = float(10 * (i + 1))
    identities = {family: list(reversed(items)) for family, items in rows.items()}
    ordered = workflow.order_rows(rows, identities)
    output = tmp_path / "matrix.json"
    workflow.publish_once(output, tmp_path / "matrix.started", attempt={}, build=lambda: ordered)

    fixed = workflow.read_fixed_file(output, sha256(workflow.canonical_json(ordered)).hexdigest())
    assert all(
        [row["case_id"] for row in items] == ["case0", "case1", "case2"] for items in fixed.values()
    )
    fits = workflow.solve_families(fixed)
    assert list(fits) == ["gemm", "attention"]
    for family, width in (("gemm", 13), ("attention", 14)):
        fit, target = fits[family]
        assert fit.weights.shape == (width,)
        assert all(math.isfinite(weight) for weight in fit.weights)
        assert target.tolist() == [math.log(10), math.log(15), math.log(5)]


def test_zero_scale_in_second_fit_preserves_attempt_without_publishing_bundle(tmp_path):
    rows = by_family(
        [matrix_row(f"case{i}") for i in range(3)],
        [matrix_row(f"case{i}", family="attention") for i in range(3)],
    )
    for family_rows in rows.values():
        for i, row in enumerate(family_rows):
            row["tile"]["values"] = [float(i)] * len(row["tile"]["values"])
    for i, row in enumerate(rows["attention"]):
        row["tile"]["values"][-1] = i * 1e-200

    output, marker = tmp_path / "fit.json", tmp_path / "fit.started"
    with pytest.raises(ValueError, match="finite positive feature scale: column 13$"):
        workflow.publish_once(
            output, marker, attempt={}, build=lambda: workflow.solve_families(rows)
        )
    assert set(tmp_path.iterdir()) == {marker}


@pytest.mark.parametrize("depth", [10_000, 50_000, 100_000])
@pytest.mark.parametrize("start,end", [(b"[", b"]"), (b'{"a":', b"}")], ids=["list", "object"])
@pytest.mark.parametrize("complete", [False, True], ids=["unclosed", "complete"])
def test_deep_matrix_json_is_rejected_without_echoing_input(depth, start, end, complete):
    raw = start * depth
    if complete:
        raw += b"0" + end * depth + b"\n"
    with pytest.raises(ValueError, match="^Historical JSON nesting is too deep$") as error:
        workflow.read_fixed_json(raw, sha256(raw).hexdigest())
    assert error.value.__suppress_context__


def test_canonical_serialization_recursion_error_is_also_rejected(monkeypatch):
    data = 0
    for _ in range(10_000):
        data = [data]
    # Return a parsed tree to exercise recursion in the real encoder independently.
    monkeypatch.setattr(workflow.json, "loads", lambda *args, **kwargs: data)
    raw = b"null\n"
    with pytest.raises(ValueError, match="^Historical JSON nesting is too deep$"):
        workflow.read_fixed_json(raw, sha256(raw).hexdigest())


@pytest.mark.parametrize("start,end", [(b"[", b"]"), (b'{"a":', b"}")], ids=["list", "object"])
def test_deep_but_valid_matrix_json_round_trips(start, end):
    raw = start * 800 + b'[-0.0,5e-324,"\\u03bb"]' + end * 800 + b"\n"
    result = workflow.read_fixed_json(raw, sha256(raw).hexdigest())
    for _ in range(800):
        result = result[0] if start == b"[" else result["a"]
    assert result[0].hex() == "-0x0.0p+0"
    assert result[1].hex() == math.ulp(0.0).hex()
    assert result[2] == "\u03bb"


@pytest.mark.parametrize("family", ["gemm", "attention"])
@pytest.mark.parametrize(
    "case_ids", [("case2", "case10"), ("case2", "case2")], ids=["reversed", "duplicate"]
)
def test_solve_rejects_unordered_rows_in_either_family_before_solving(
    family, case_ids, monkeypatch
):
    rows = {
        name: [
            matrix_row(case, family=name)
            for case in (case_ids if name == family else ("case10", "case2"))
        ]
        for name in ("gemm", "attention")
    }
    monkeypatch.setattr(
        workflow, "fit_historical", lambda *args, **kwargs: pytest.fail("fit called")
    )
    with pytest.raises(
        ValueError, match=f"Historical {family} row keys must be strictly increasing"
    ):
        workflow.solve_families(rows)

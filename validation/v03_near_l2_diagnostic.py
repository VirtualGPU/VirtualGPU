"""Core reader, artifact builder, and formal CLI entry for pre-opening GB10 near-L2 geometry."""

import argparse
import base64
import csv
import hashlib
import io
import os
import platform
import re
import stat
import sys
import sysconfig
from email.parser import BytesHeaderParser
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

if __name__ != "__main__":
    from validation.holdout import sha256
    from validation.provenance import REPO_ROOT
    from validation.v02_inputs import TARGETS
    from validation.v03_artifacts import (
        Releases,
        canonical_json,
        open_archive,
        open_directory,
        private_path,
        publish_exclusive,
        read_canonical,
        read_private_file,
        strict_json,
    )
    from validation.v03_geometry import (
        CACHES,
        DIAGNOSTIC_SOURCES,
        FAMILIES,
        GEOMETRY_ARTIFACT_NAME,
        HIGH_BYTES,
        LOW_BYTES,
        NEAR_L2_29,
        OFFICIAL_PREDICTIONS_NAME,
        UNCOMPUTABLE_REASON,
        diagnostic_source_digests,
        official_ir_unavailable,
        publish_geometry_index,
        require_digest,
        reserve_geometry_marker,
        resident_wave_triplet,
        verify_fit_prerequisites,
        verify_geometry,
        verify_geometry_forecast_binding,
    )
    from validation.v03_ldmatrix import canonical_ir
    from validation.v03_plan import (
        DEVICES,
        INPUTS,
        git,
        read_published,
        require_reviewed_code,
    )
    from validation.v03_score import (
        PREDICTION_PROFILES,
        SCORE_APPROVAL,
        TAG,
        published_tag_revision,
        verify_prediction_profiles,
        verify_score_approval,
    )

U64_MAX = (1 << 64) - 1
CORE_WHEEL_KEYS = frozenset({"distribution", "version", "archive", "root", "modules"})
GEOMETRY_ENVIRONMENT_KEYS = frozenset(
    {
        "core",
        "dependency_wheels",
        "interpreter",
        "repository",
        "standard_library",
        "reviewed_sources",
        "import_paths",
    }
)
FIT_ENVIRONMENT_KEYS = frozenset(
    {
        "python",
        "git",
        "numpy",
        "libraries",
        "openblas_version",
        "threads",
        "dependency_wheels",
    }
)
TOOLCHAIN_EXPECTATION_KEYS = frozenset(
    {
        "status",
        "git",
        "core",
        "python",
        "startup_flags",
        "wheels",
        "assemblers",
        "native_files",
        "environment",
    }
)
PUBLIC_NONPATH_ENV = {
    "CUDA_VISIBLE_DEVICES": "",
    "TRITON_BACKENDS_IN_TREE": "1",
    "LANG": "C.UTF-8",
    "LC_ALL": "C.UTF-8",
    "TZ": "UTC",
}
STARTUP_FLAG_NAMES = ("isolated", "no_site", "dont_write_bytecode")
PACKAGE_DIRECTORIES = frozenset({"site-packages", "dist-packages"})
BUILTIN_ORIGINS = frozenset({"built-in", "frozen"})
FORBIDDEN_POST_LOAD_MODULES = frozenset({"numpy", "torch", "triton"})
FORBIDDEN_PRE_AUTH_MODULES = FORBIDDEN_POST_LOAD_MODULES | frozenset({"virtualgpu"})
_PRE_AUTH_ALLOWED_REPO_MODULES = frozenset(
    {
        "validation",
        "validation.holdout",
        "validation.v03_approvals",
        "validation.v03_artifacts",
    }
)
_ENTRY_RELATIVE_PATH = "validation/v03_near_l2_diagnostic.py"
_DIGEST_RE = re.compile(r"[0-9a-f]{64}")
_COMMIT_RE = re.compile(r"[0-9a-f]{40}")
_PYTHON_VERSION_RE = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+")
_MODULE_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")
_NAME_RE = re.compile(r"[A-Za-z0-9._][A-Za-z0-9._+-]*")

GEOMETRY_FAILURE_RULES = frozenset(
    {
        "usage",
        "bootstrap",
        "authority",
        "deployment",
        "environment_before",
        "prerequisites",
        "marker",
        "official_archive",
        "diagnostic",
        "environment_after",
        "publication",
        "cleanup",
        "unexpected",
    }
)


class GeometryRuleError(ValueError):
    """Fixed public failure rule for the formal geometry entry; never quotes paths or input."""

    def __init__(self, rule):
        if rule not in GEOMETRY_FAILURE_RULES:
            rule = "unexpected"
        super().__init__(f"Formal geometry failed: {rule}")
        self.rule = rule


def _step(rule, fn):
    try:
        return fn()
    except GeometryRuleError:
        raise
    except Exception:
        raise GeometryRuleError(rule) from None


def _file_stamp(info):
    return (
        info.st_dev,
        info.st_ino,
        info.st_mode,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


def _actual_standard_library():
    stdlib = sysconfig.get_path("stdlib")
    platstdlib = sysconfig.get_path("platstdlib")
    if not isinstance(stdlib, str) or not isinstance(platstdlib, str):
        raise ValueError("Interpreter did not report standard library paths")
    derived = []
    for item in (stdlib, platstdlib, f"{platstdlib}/lib-dynload"):
        if item not in derived:
            derived.append(item)
    return derived


def _require_pre_auth_isolation(checkout, modules):
    """Ensure no third-party or post-authorization repository modules loaded before authority."""
    for name, module in list(modules.items()):
        top = name.partition(".")[0]
        if top in FORBIDDEN_PRE_AUTH_MODULES:
            raise ValueError(f"Forbidden module loaded before authorization: {name}")
        origin = getattr(module, "__file__", None)
        if not isinstance(origin, str):
            continue
        if origin == checkout or origin.startswith(checkout + "/"):
            if name == "__main__":
                if origin != f"{checkout}/{_ENTRY_RELATIVE_PATH}":
                    raise ValueError("Entry __main__ file differs from the geometry script")
                continue
            if name not in _PRE_AUTH_ALLOWED_REPO_MODULES:
                raise ValueError(
                    f"Unexpected repository module loaded before authorization: {name}"
                )


def _load_geometry_toolchain_expectation(raw):
    """Parse canonical v03-prediction-toolchain.json and extract geometry's applicable pins."""
    from validation.v03_artifacts import read_canonical as _read_canonical

    record = _read_canonical(raw)
    if type(record) is not dict or set(record) != TOOLCHAIN_EXPECTATION_KEYS:
        raise ValueError("Toolchain expectation has unexpected keys")
    if record["status"] != "prediction_toolchain_expected":
        raise ValueError("Toolchain expectation status mismatch")
    git_pin = record["git"]
    if (
        type(git_pin) is not dict
        or set(git_pin) != {"executable", "sha256"}
        or git_pin["executable"] != "/usr/bin/git"
        or type(git_pin["sha256"]) is not str
        or _DIGEST_RE.fullmatch(git_pin["sha256"]) is None
    ):
        raise ValueError("Toolchain expectation git pin is invalid")
    core_rule = record["core"]
    if (
        type(core_rule) is not dict
        or set(core_rule) != {"dirty", "result_class"}
        or core_rule["dirty"] is not False
        or core_rule["result_class"] != "formal"
    ):
        raise ValueError("Toolchain expectation core rule is invalid")
    py_info = record["python"]
    if (
        type(py_info) is not dict
        or set(py_info) != {"implementation", "version"}
        or py_info["implementation"] != "cpython"
        or type(py_info["version"]) is not str
        or _PYTHON_VERSION_RE.fullmatch(py_info["version"]) is None
    ):
        raise ValueError("Toolchain expectation python pin is invalid")
    flags = record["startup_flags"]
    if (
        type(flags) is not dict
        or set(flags) != set(STARTUP_FLAG_NAMES)
        or any(flags[name] is not True for name in STARTUP_FLAG_NAMES)
    ):
        raise ValueError("Toolchain expectation startup_flags is invalid")
    if record["environment"] != PUBLIC_NONPATH_ENV:
        raise ValueError("Toolchain expectation environment differs from the five fixed values")
    if type(record["wheels"]) is not list or type(record["assemblers"]) is not list:
        raise ValueError("Toolchain expectation wheels and assemblers must be lists")
    natives = record["native_files"]
    if (
        type(natives) is not list
        or not natives
        or any(
            type(row) is not dict
            or set(row) != {"role", "sha256"}
            or type(row["role"]) is not str
            or not row["role"]
            or type(row["sha256"]) is not str
            or _DIGEST_RE.fullmatch(row["sha256"]) is None
            for row in natives
        )
    ):
        raise ValueError("Toolchain expectation native_files is invalid")
    roles = [row["role"] for row in natives]
    if roles != sorted(set(roles)) or "interpreter" not in roles:
        raise ValueError(
            "Toolchain expectation native_files must sort unique roles with interpreter"
        )
    interpreter_sha = next(row["sha256"] for row in natives if row["role"] == "interpreter")
    return record, interpreter_sha


def _repo_relative_path(value):
    if type(value) is not str or not value or value.startswith("/"):
        return False
    parts = value.split("/")
    return all(_NAME_RE.fullmatch(part) is not None and part not in (".", "..") for part in parts)


def _verify_real_directory(path):
    from validation.v03_artifacts import Releases as _Releases
    from validation.v03_artifacts import open_directory as _open_directory
    from validation.v03_artifacts import private_path as _private_path

    if not _private_path(path):
        raise ValueError("Directory path is not written canonically")
    with _Releases(lambda: ValueError("Directory descriptor could not be closed")) as held:
        held.acquire(_open_directory, path)


def _verify_standard_library_roots(standard_library, actual_stdlib):
    if type(standard_library) is not dict or set(standard_library) != {"roots"}:
        raise ValueError("StandardLibrary must contain exact key roots")
    roots = standard_library["roots"]
    if (
        type(roots) is not list
        or not roots
        or any(type(item) is not str for item in roots)
        or len(set(roots)) != len(roots)
    ):
        raise ValueError("StandardLibrary roots must be a non-empty list of unique strings")
    for item in roots:
        if PACKAGE_DIRECTORIES & set(item.split("/")):
            raise ValueError("StandardLibrary root may not name a package directory")
        _verify_real_directory(item)
    if roots != actual_stdlib:
        raise ValueError("StandardLibrary roots differ from the running interpreter")


def _verify_geometry_import_paths(
    import_paths, default_sys_path, wheel_roots, checkout, actual_stdlib
):
    from validation.v03_approvals import require_standard_zip

    if (
        type(import_paths) is not list
        or not import_paths
        or any(type(item) is not str for item in import_paths)
        or len(set(import_paths)) != len(import_paths)
    ):
        raise ValueError("Geometry import_paths must be a non-empty list of unique strings")
    for item in import_paths:
        if PACKAGE_DIRECTORIES & set(item.split("/")):
            raise ValueError("Geometry import_paths may not include a package directory")
    require_standard_zip(default_sys_path, actual_stdlib[0])
    zip_entry = require_standard_zip(import_paths, actual_stdlib[0])
    if type(wheel_roots) is str:
        roots = [wheel_roots]
    else:
        roots = list(wheel_roots)
    if (
        len(set(roots)) != len(roots)
        or checkout in roots
        or any(root in default_sys_path for root in roots)
    ):
        raise ValueError("Geometry wheel roots must be distinct from defaults and checkout")
    expected_len = len(default_sys_path) + len(roots) + 1
    if (
        len(import_paths) != expected_len
        or import_paths[: len(default_sys_path)] != list(default_sys_path)
        or import_paths[-1] != checkout
    ):
        raise ValueError(
            "Geometry import_paths must keep default paths first, wheel roots in the middle, and checkout last"
        )
    middle = import_paths[len(default_sys_path) : -1]
    if len(middle) != len(set(middle)) or set(middle) != set(roots):
        raise ValueError(
            "Geometry import_paths must include the core wheel root and every dependency root once each"
        )
    for item in import_paths:
        if item != zip_entry:
            _verify_real_directory(item)


def _verify_reviewed_sources(reviewed_sources, checkout, tag_blobs, allowed_paths):
    from validation.v03_approvals import read_checkout_file

    if type(reviewed_sources) is not list or not reviewed_sources:
        raise ValueError("Geometry reviewed_sources must be a non-empty list")
    by_module = {}
    by_path = {}
    seen_modules = []
    for entry in reviewed_sources:
        if type(entry) is not dict or set(entry) != {"module", "path", "sha256"}:
            raise ValueError("ReviewedSource must contain exact keys module, path, sha256")
        module = entry["module"]
        rel = entry["path"]
        digest = entry["sha256"]
        if (
            type(module) is not str
            or _MODULE_RE.fullmatch(module) is None
            or not _repo_relative_path(rel)
            or type(digest) is not str
            or _DIGEST_RE.fullmatch(digest) is None
        ):
            raise ValueError("ReviewedSource contains invalid module, path, or digest")
        if rel not in allowed_paths:
            raise ValueError("ReviewedSource path is outside the approved code closure")
        if rel not in tag_blobs:
            raise ValueError("ReviewedSource path is absent from the tagged revision")
        if hashlib.sha256(tag_blobs[rel]).hexdigest() != digest:
            raise ValueError("ReviewedSource digest differs from the tagged blob")
        working = read_checkout_file(checkout, rel)
        if hashlib.sha256(working).hexdigest() != digest:
            raise ValueError("ReviewedSource working tree file differs from the tagged blob")
        seen_modules.append(module)
        by_module[module] = (rel, digest)
        by_path[rel] = digest
    if seen_modules != sorted(set(seen_modules)):
        raise ValueError("ReviewedSources must be unique and sorted by module name")
    return by_module, by_path


def _is_verified_stdlib_typing_alias(name, module, modules, stdlib_paths):
    """Allow only Python's own deprecated typing.io / typing.re aliases bound to stdlib typing."""
    if name not in ("typing.io", "typing.re"):
        return False
    if getattr(module, "__spec__", None) is not None:
        return False
    parent = modules.get("typing")
    if parent is None:
        return False
    parent_file = getattr(parent, "__file__", None)
    if type(parent_file) is not str:
        return False
    parent_path = Path(parent_file)
    if (
        not parent_path.is_absolute()
        or parent_path.resolve() != parent_path
        or not parent_path.is_file()
        or PACKAGE_DIRECTORIES & set(parent_path.parts)
        or not any(parent_path.is_relative_to(root) for root in stdlib_paths)
    ):
        return False
    sub = name.partition(".")[2]
    return module is getattr(parent, sub, None)


def _verify_geometry_loaded_modules(
    modules,
    core_root,
    core_members,
    checkout,
    reviewed_by_module,
    reviewed_by_path,
    actual_stdlib,
    *,
    dependency_roots=None,
):
    from validation.v03_approvals import read_checkout_file

    core_root_path = Path(core_root)
    dep_root_pairs = (
        tuple((Path(root), members) for root, members in dependency_roots.items())
        if dependency_roots
        else ()
    )
    checkout_path = Path(checkout)
    stdlib_paths = tuple(Path(item) for item in actual_stdlib)
    for name, module in list(modules.items()):
        top = name.partition(".")[0]
        if top in FORBIDDEN_POST_LOAD_MODULES:
            raise ValueError(f"Forbidden package loaded in geometry process: {name}")
        origin = getattr(module, "__file__", None)
        if origin is None:
            spec_origin = getattr(getattr(module, "__spec__", None), "origin", None)
            if name == "validation" and spec_origin is None:
                if list(getattr(module, "__path__", ())) != [f"{checkout}/validation"]:
                    raise ValueError("Namespace package validation path differs from checkout")
                continue
            if spec_origin is None and _is_verified_stdlib_typing_alias(
                name, module, modules, stdlib_paths
            ):
                continue
            if spec_origin not in BUILTIN_ORIGINS:
                raise ValueError(f"Loaded module has no reviewed origin: {name}")
            continue
        if type(origin) is not str:
            raise ValueError(f"Loaded module has non-string __file__: {name}")
        path = Path(origin)
        if not path.is_absolute() or path.resolve() != path or not path.is_file():
            raise ValueError(f"Loaded module is not an ordinary absolute file: {name}")
        if top == "virtualgpu":
            if not path.is_relative_to(core_root_path):
                raise ValueError(
                    f"virtualgpu module was not loaded from the verified core wheel: {name}"
                )
            rel = path.relative_to(core_root_path).as_posix()
            if rel not in core_members:
                raise ValueError(f"virtualgpu module is absent from verified wheel members: {name}")
            continue
        if path.is_relative_to(core_root_path):
            rel = path.relative_to(core_root_path).as_posix()
            if rel not in core_members:
                raise ValueError(f"Wheel module is absent from verified members: {name}")
            continue
        matched_dep = False
        for dep_root_path, dep_members in dep_root_pairs:
            if path.is_relative_to(dep_root_path):
                rel = path.relative_to(dep_root_path).as_posix()
                if rel not in dep_members:
                    raise ValueError(
                        f"Dependency wheel module is absent from verified members: {name}"
                    )
                matched_dep = True
                break
        if matched_dep:
            continue
        if path.is_relative_to(checkout_path):
            rel = path.relative_to(checkout_path).as_posix()
            if rel not in reviewed_by_path:
                raise ValueError(f"Loaded repository module is not in reviewed_sources: {name}")
            if name == "__main__" or (name == "__mp_main__" and module is modules.get("__main__")):
                if rel != _ENTRY_RELATIVE_PATH:
                    raise ValueError(f"Entry {name} file differs from the geometry script")
            else:
                expected = reviewed_by_module.get(name)
                if expected != (rel, reviewed_by_path[rel]):
                    raise ValueError(f"Loaded repository module mapping mismatch: {name}")
            working = read_checkout_file(checkout, rel)
            if hashlib.sha256(working).hexdigest() != reviewed_by_path[rel]:
                raise ValueError(f"Loaded repository file changed from reviewed digest: {name}")
            continue
        if PACKAGE_DIRECTORIES & set(path.parts) or not any(
            path.is_relative_to(root) for root in stdlib_paths
        ):
            raise ValueError(f"Loaded module is outside the reviewed geometry environment: {name}")


def _verify_interpreter_and_environment(
    expectation, interpreter_sha, interpreter_path, actual_stdlib, stdlib_spec
):
    from validation.v03_artifacts import private_path as _private_path
    from validation.v03_artifacts import read_private_file as _read_private_file

    flags = {name: getattr(sys.flags, name) == 1 for name in STARTUP_FLAG_NAMES}
    if flags != expectation["startup_flags"]:
        raise ValueError("Geometry requires -I -S -B startup flags")
    py_actual = {
        "implementation": platform.python_implementation().lower(),
        "version": platform.python_version(),
    }
    if py_actual != expectation["python"]:
        raise ValueError("Interpreter implementation or version differs from expectation")
    for key, value in expectation["environment"].items():
        if os.environ.get(key) != value:
            raise ValueError(
                f"Environment variable differs from the fixed geometry expectation: {key}"
            )
    if not _private_path(interpreter_path) or sys.executable != interpreter_path:
        raise ValueError("Running interpreter differs from the geometry deployment")
    interp_bytes = _read_private_file(interpreter_path)
    if hashlib.sha256(interp_bytes).hexdigest() != interpreter_sha:
        raise ValueError("Interpreter binary SHA-256 differs from the tagged native pin")
    interp_stamp = _file_stamp(os.lstat(interpreter_path))
    _verify_standard_library_roots(stdlib_spec, actual_stdlib)
    return interp_stamp


def _wheel_tree_stamps(archive_path, root_path):
    root = Path(root_path)
    files = [Path(archive_path), *(p for p in root.rglob("*") if not p.is_dir())]
    return tuple(sorted((str(p), _file_stamp(p.lstat())) for p in files))


_FORMAL_DEVICES = {"gb10": "sm_121", "rtx4070": "sm_89"}
_FORMAL_INPUTS = {
    "history": "validation/v03-holdout-history.json",
    "aot": "validation/v03-holdout-aot-audit.json",
    "gemm": "validation/v03-gemm-holdout.json",
    "attention": "validation/v03-attention-holdout.json",
}
# Stdlib-only allowlist of geometry's reviewed repository modules (no NumPy/v03_plan import needed).
_GEOMETRY_REVIEWED_CLOSURE = frozenset(
    {
        "validation/holdout.py",
        "validation/provenance.py",
        "validation/v02_inputs.py",
        "validation/v03_approvals.py",
        "validation/v03_artifacts.py",
        "validation/v03_geometry.py",
        "validation/v03_ldmatrix.py",
        "validation/v03_near_l2_diagnostic.py",
    }
)


def _formal_build_stdlib(build, revision):
    """Require the three-field formal build identity of one commit without importing NumPy."""
    if (
        type(build) is not dict
        or build.keys() != {"commit", "dirty", "result_class"}
        or type(revision) is not str
        or _COMMIT_RE.fullmatch(revision) is None
        or build["commit"] != revision
        or build["dirty"] is not False
        or build["result_class"] != "formal"
    ):
        raise ValueError("Toolchain receipt: expected the formal build of the tagged revision")
    return build


def _wheel_member_name(name):
    path = PurePosixPath(name)
    if (
        not path.parts
        or name != path.as_posix()
        or path.is_absolute()
        or ".." in path.parts
        or "\\" in name
        or "\x00" in name
    ):
        raise ValueError("Noncanonical wheel entry")
    if (
        "__pycache__" in path.parts
        or path.suffix in (".pyc", ".pth", ".egg-link")
        or any(part.startswith("__editable__") or part.endswith(".data") for part in path.parts)
        or path.name == "direct_url.json"
    ):
        raise ValueError("Wheel entry requires an unregistered install or import mechanism")
    return name


def _wheel_members_stdlib(source, distribution, version):
    files = {}
    with ZipFile(source) as archive:
        for item in archive.infolist():
            name = _wheel_member_name(
                item.filename.removesuffix("/") if item.is_dir() else item.filename
            )
            mode = item.external_attr >> 16
            kind = stat.S_IFMT(mode)
            if kind not in (0, stat.S_IFDIR if item.is_dir() else stat.S_IFREG):
                raise ValueError("Wheel contains a special file")
            if item.is_dir():
                continue
            if name in files:
                raise ValueError("Duplicate wheel entry")
            with archive.open(item) as stream:
                files[name] = (
                    base64.urlsafe_b64encode(hashlib.file_digest(stream, "sha256").digest())
                    .rstrip(b"=")
                    .decode("ascii"),
                    item.file_size,
                    bool(mode & 0o111),
                )
        records = [name for name in files if name.endswith(".dist-info/RECORD")]
        if len(records) != 1 or len(PurePosixPath(records[0]).parts) != 2:
            raise ValueError("Wheel requires a unique RECORD")
        record = records[0]
        metadata_name = record.removesuffix("RECORD") + "METADATA"
        if metadata_name not in files:
            raise ValueError("Wheel METADATA is missing")
        metadata = BytesHeaderParser().parsebytes(archive.read(metadata_name))
        if metadata.get_all("Name") != [distribution] or metadata.get_all("Version") != [version]:
            raise ValueError("Wheel name or version differs from its audited identity")
        rows = archive.read(record).decode("utf-8")
    entries = {}
    for name, digest, size in csv.reader(io.StringIO(rows)):
        _wheel_member_name(name)
        if name in entries or name not in files:
            raise ValueError("Wheel RECORD contains a duplicate or absent entry")
        file_digest, length, executable = files[name]
        expected = ("", "") if name == record else ("sha256=" + file_digest, str(length))
        if (digest, size) != expected:
            raise ValueError("Wheel RECORD digest or size mismatch")
        entries[name] = (file_digest, executable)
    if entries.keys() != files.keys():
        raise ValueError("Wheel contains entries absent from RECORD")
    return entries


def _directory_files_stdlib(root):
    if not root.is_absolute() or root.resolve(strict=True) != root or not root.is_dir():
        raise ValueError("Wheel root must be an absolute ordinary directory")
    files = {}
    pending = [root]
    while pending:
        for path in pending.pop().iterdir():
            name = _wheel_member_name(path.relative_to(root).as_posix())
            mode = path.lstat().st_mode
            if stat.S_ISDIR(mode):
                pending.append(path)
            elif stat.S_ISREG(mode):
                with path.open("rb") as stream:
                    files[name] = (
                        base64.urlsafe_b64encode(hashlib.file_digest(stream, "sha256").digest())
                        .rstrip(b"=")
                        .decode("ascii"),
                        bool(mode & 0o111),
                    )
            else:
                raise ValueError("Unpacked wheel contains a link or special file")
    return files


def _verify_wheel_pin_stdlib(archive, expected_sha256, root, distribution, version, module_files):
    archive_path = Path(archive)
    root_path = Path(root)
    with archive_path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != expected_sha256:
            raise ValueError("Wheel archive SHA-256 mismatch")
        source.seek(0)
        members = _wheel_members_stdlib(source, distribution, version)
    if _directory_files_stdlib(root_path) != members:
        raise ValueError("Unpacked wheel file tree, mode or bytes differ from the reviewed wheel")
    for module, name in module_files:
        if not module or name not in members:
            raise ValueError("Invalid wheel module binding")
    return members


def _verify_wheel_imports_stdlib(root, module_files, modules, import_paths, expected_paths):
    if tuple(import_paths) != tuple(expected_paths):
        raise ValueError("Unreviewed Python import path")
    root_path = Path(root)
    bindings = {name: root_path / path for name, path in module_files}
    if len(bindings) != len(module_files):
        raise ValueError("Overlapping wheel module bindings")
    for name, path in bindings.items():
        module = modules.get(name)
        if module is None or getattr(module, "__file__", None) != str(path):
            raise ValueError(f"Package import origin differs from the reviewed wheel: {name}")
        if path.name == "__init__.py" and list(getattr(module, "__path__", ())) != [
            str(path.parent)
        ]:
            raise ValueError(f"Package import search path differs from the reviewed wheel: {name}")
    for name, module in modules.items():
        parents = [package for package in bindings if name.startswith(package + ".")]
        if parents and name not in bindings:
            parent = bindings[max(parents, key=len)].parent
            origin = getattr(module, "__file__", None)
            if (
                not origin
                or not Path(origin).is_relative_to(parent)
                or Path(origin).resolve() != Path(origin)
                or not Path(origin).is_file()
            ):
                raise ValueError(f"Nested module origin differs from the reviewed wheel: {name}")


def _checked_ir_bindings_stdlib(bindings, inventory):
    if bindings.keys() != inventory.keys():
        raise ValueError("Archive IR cohort coverage differs from the registered inventory")
    for cohort, cases in inventory.items():
        rows = bindings[cohort]
        if rows.keys() != cases.keys():
            raise ValueError(f"{cohort}: IR case coverage differs from the manifest")
        for case_id, case in cases.items():
            if set(rows[case_id]) != set(case["config_ids"]):
                raise ValueError(
                    f"{cohort}/{case_id}: IR candidate coverage differs from the manifest"
                )
            for row in rows[case_id].values():
                if row["status"] == "ok":
                    require_digest(row.get("sha256"), "Frozen IR")
                elif row["status"] not in ("failed", "unsupported"):
                    raise ValueError(f"{cohort}/{case_id}: unknown IR status")


def _load_post_auth_modules():
    """Import only stdlib-only geometry modules after authorization (zero NumPy dependency)."""
    from validation import v03_artifacts, v03_geometry
    from validation.holdout import sha256 as _sha256
    from validation.v02_inputs import TARGETS as _TARGETS
    from validation.v03_ldmatrix import canonical_ir as _canonical_ir

    globals().update(
        {
            "sha256": _sha256,
            "TARGETS": _TARGETS,
            "CACHES": v03_geometry.CACHES,
            "require_digest": v03_geometry.require_digest,
            "Releases": v03_artifacts.Releases,
            "canonical_json": v03_artifacts.canonical_json,
            "open_archive": v03_artifacts.open_archive,
            "open_directory": v03_artifacts.open_directory,
            "private_path": v03_artifacts.private_path,
            "publish_exclusive": v03_artifacts.publish_exclusive,
            "read_canonical": v03_artifacts.read_canonical,
            "read_private_file": v03_artifacts.read_private_file,
            "strict_json": v03_artifacts.strict_json,
            "DIAGNOSTIC_SOURCES": v03_geometry.DIAGNOSTIC_SOURCES,
            "FAMILIES": v03_geometry.FAMILIES,
            "GEOMETRY_ARTIFACT_NAME": v03_geometry.GEOMETRY_ARTIFACT_NAME,
            "HIGH_BYTES": v03_geometry.HIGH_BYTES,
            "LOW_BYTES": v03_geometry.LOW_BYTES,
            "NEAR_L2_29": v03_geometry.NEAR_L2_29,
            "OFFICIAL_PREDICTIONS_NAME": v03_geometry.OFFICIAL_PREDICTIONS_NAME,
            "UNCOMPUTABLE_REASON": v03_geometry.UNCOMPUTABLE_REASON,
            "diagnostic_source_digests": v03_geometry.diagnostic_source_digests,
            "official_ir_unavailable": v03_geometry.official_ir_unavailable,
            "publish_geometry_index": v03_geometry.publish_geometry_index,
            "reserve_geometry_marker": v03_geometry.reserve_geometry_marker,
            "resident_wave_triplet": v03_geometry.resident_wave_triplet,
            "verify_fit_prerequisites": v03_geometry.verify_fit_prerequisites,
            "verify_geometry": v03_geometry.verify_geometry,
            "verify_geometry_forecast_binding": v03_geometry.verify_geometry_forecast_binding,
            "canonical_ir": _canonical_ir,
            "DEVICES": _FORMAL_DEVICES,
            "INPUTS": _FORMAL_INPUTS,
        }
    )


def _strict_json_object(raw, label):
    record = strict_json(raw)
    if type(record) is not dict:
        raise ValueError(f"{label}: expected a JSON object")
    return record


def _urlsafe_sha256(raw):
    return base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).rstrip(b"=").decode("ascii")


def _checked_core_wheel_modules(rows):
    if (
        type(rows) is not list
        or not rows
        or any(
            type(row) is not list
            or len(row) != 2
            or not isinstance(row[0], str)
            or not row[0]
            or not isinstance(row[1], str)
            or not row[1]
            for row in rows
        )
    ):
        raise ValueError("Core wheel modules must be non-empty [import_name, member] pairs")
    names = [row[0] for row in rows]
    if len(set(names)) != len(names):
        raise ValueError("Core wheel module names must be unique")
    if "virtualgpu._core" not in names:
        raise ValueError("Core wheel modules must bind virtualgpu._core")
    return tuple((row[0], row[1]) for row in rows)


_PY_MINOR_TAG_RE = re.compile(r"py([0-9])([0-9]+)")
_CP_MINOR_TAG_RE = re.compile(r"cp([0-9])([0-9]+)")
_MANYLINUX_RE = re.compile(r"manylinux_([0-9]+)_([0-9]+)_(.+)")


def _host_glibc_version():
    try:
        raw = os.confstr("CS_GNU_LIBC_VERSION")
    except (AttributeError, ValueError, OSError):
        return None
    if not isinstance(raw, str):
        return None
    parts = raw.split()
    if len(parts) != 2 or parts[0] != "glibc":
        return None
    nums = parts[1].split(".")
    if len(nums) < 2 or not all(item.isdigit() for item in nums[:2]):
        return None
    return int(nums[0]), int(nums[1])


def _wheel_tag_compatible(
    tag,
    *,
    py_major=None,
    py_minor=None,
    is_cpython=None,
    plat_system=None,
    machine=None,
    glibc_version=None,
):
    """Check whether one PEP 425 wheel Tag fits the geometry interpreter."""
    if py_major is None:
        py_major = sys.version_info.major
    if py_minor is None:
        py_minor = sys.version_info.minor
    if is_cpython is None:
        is_cpython = platform.python_implementation().lower() == "cpython"
    if plat_system is None:
        plat_system = sys.platform
    if machine is None:
        machine = platform.machine()
    if glibc_version is None:
        glibc_version = _host_glibc_version()
    if type(tag) is not str or tag.count("-") != 2 or not is_cpython:
        return False
    py_tag, abi_tag, plat_tag = tag.split("-")
    cp_exact = f"cp{py_major}{py_minor}"

    if abi_tag == "none":
        py_match = _PY_MINOR_TAG_RE.fullmatch(py_tag)
        py_ok = (
            py_tag == f"py{py_major}"
            or py_tag == cp_exact
            or (
                py_match is not None
                and int(py_match.group(1)) == py_major
                and int(py_match.group(2)) <= py_minor
            )
        )
    elif abi_tag == cp_exact:
        py_ok = py_tag == cp_exact
    elif abi_tag == "abi3":
        cp_match = _CP_MINOR_TAG_RE.fullmatch(py_tag)
        py_ok = py_tag == f"cp{py_major}" or (
            cp_match is not None
            and int(cp_match.group(1)) == py_major
            and int(cp_match.group(2)) <= py_minor
        )
    else:
        py_ok = False
    if not py_ok:
        return False

    if plat_tag == "any":
        return True
    if plat_system != "linux" or not machine:
        return False
    if plat_tag == f"linux_{machine}":
        return True
    legacy = {
        f"manylinux1_{machine}": (2, 5),
        f"manylinux2010_{machine}": (2, 12),
        f"manylinux2014_{machine}": (2, 17),
    }
    if plat_tag in legacy:
        return glibc_version is not None and glibc_version >= legacy[plat_tag]
    ml_match = _MANYLINUX_RE.fullmatch(plat_tag)
    if ml_match is not None and ml_match.group(3) == machine:
        req = (int(ml_match.group(1)), int(ml_match.group(2)))
        return glibc_version is not None and glibc_version >= req
    return False


def _verify_wheel_interpreter_tag(
    archive_source,
    *,
    py_major=None,
    py_minor=None,
    is_cpython=None,
    plat_system=None,
    machine=None,
    glibc_version=None,
):
    """Require at least one Tag in .dist-info/WHEEL to fit the geometry interpreter."""
    zip_target = (
        io.BytesIO(archive_source)
        if isinstance(archive_source, (bytes, bytearray))
        else Path(archive_source)
    )
    with ZipFile(zip_target) as archive:
        names = [item.filename for item in archive.infolist() if not item.is_dir()]
        wheels = [name for name in names if name.endswith(".dist-info/WHEEL")]
        if len(wheels) != 1 or len(PurePosixPath(wheels[0]).parts) != 2:
            raise ValueError("Wheel requires a unique .dist-info/WHEEL file")
        meta = BytesHeaderParser().parsebytes(archive.read(wheels[0]))
    tags = meta.get_all("Tag")
    if not tags or not any(
        _wheel_tag_compatible(
            tag.strip(),
            py_major=py_major,
            py_minor=py_minor,
            is_cpython=is_cpython,
            plat_system=plat_system,
            machine=machine,
            glibc_version=glibc_version,
        )
        for tag in tags
    ):
        raise ValueError(
            "Wheel Python/ABI/platform tag is incompatible with the geometry interpreter"
        )


def _load_fit_dependency_wheel_pins(raw, expected_sha256):
    """Read dependency_wheels pins from tagged validation/v03-fit-environment.json (DECISIONS-29A/29B)."""
    from validation.v03_artifacts import read_canonical as _read_canonical

    require_digest(expected_sha256, "Fit environment expectation")
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError(
            "Tagged fit environment expectation digest differs from matrix authorization"
        )
    record = _read_canonical(raw)
    if type(record) is not dict or set(record) != FIT_ENVIRONMENT_KEYS:
        raise ValueError("Fit environment expectation has unexpected keys")
    dep_pins = record["dependency_wheels"]
    if type(dep_pins) is not list:
        raise ValueError("Fit environment expectation dependency_wheels must be a list")
    by_dist = {}
    seen_dists = []
    for row in dep_pins:
        if type(row) is not dict or set(row) != {
            "distribution",
            "version",
            "wheel_sha256",
            "roles",
        }:
            raise ValueError("Dependency wheel pin must contain exact four registered keys")
        dist = row["distribution"]
        ver = row["version"]
        digest = row["wheel_sha256"]
        roles = row["roles"]
        if (
            type(dist) is not str
            or not dist.strip()
            or type(ver) is not str
            or not ver.strip()
            or type(digest) is not str
            or _DIGEST_RE.fullmatch(digest) is None
            or type(roles) is not list
        ):
            raise ValueError(
                "Dependency wheel pin has invalid distribution, version, digest, or roles"
            )
        seen_members = set()
        for role in roles:
            if type(role) is not dict or set(role) != {"distribution", "member", "sha256"}:
                raise ValueError(
                    "Dependency wheel role must contain distribution, member, and sha256"
                )
            if (
                role["distribution"] != dist
                or type(role["member"]) is not str
                or not role["member"]
                or type(role["sha256"]) is not str
                or _DIGEST_RE.fullmatch(role["sha256"]) is None
            ):
                raise ValueError("Dependency wheel role has invalid fields")
            _wheel_member_name(role["member"])
            if role["member"] in seen_members:
                raise ValueError("Dependency wheel roles must have unique members")
            seen_members.add(role["member"])
        seen_dists.append(dist)
        by_dist[dist] = row
    if seen_dists != sorted(set(seen_dists)):
        raise ValueError(
            "Fit environment expectation dependency_wheels must be unique and sorted by distribution"
        )
    return by_dist


def _verify_dependency_wheels(private_deps, pinned_by_dist, core_root, checkout):
    """Verify every private dependency wheel against the single tagged fit-environment pin set."""
    if type(private_deps) is not list:
        raise ValueError("GeometryEnvironment dependency_wheels must be a list")
    seen_roots = []
    seen_dists = set()
    for entry in private_deps:
        if type(entry) is not dict or set(entry) != {"distribution", "wheel", "root"}:
            raise ValueError(
                "Dependency wheel entry must contain exact keys distribution, wheel, root"
            )
        dist = entry["distribution"]
        wheel = entry["wheel"]
        root = entry["root"]
        if (
            type(dist) is not str
            or not dist.strip()
            or not private_path(wheel)
            or not private_path(root)
        ):
            raise ValueError(
                "Dependency wheel entry has invalid distribution or non-canonical paths"
            )
        if root == core_root or root == checkout:
            raise ValueError("Dependency wheel root must be distinct from core wheel and checkout")
        if dist in seen_dists:
            raise ValueError("Dependency wheel distributions must be unique")
        seen_dists.add(dist)
        seen_roots.append(root)
    if seen_roots != sorted(set(seen_roots)):
        raise ValueError("GeometryEnvironment dependency_wheels must be unique and sorted by root")
    if seen_dists != set(pinned_by_dist):
        raise ValueError(
            "GeometryEnvironment dependency_wheels distribution set differs from the tagged pin set"
        )

    verified_roots = {}
    stamps = []
    for entry in private_deps:
        dist = entry["distribution"]
        wheel = entry["wheel"]
        root = entry["root"]
        pin = pinned_by_dist[dist]

        archive_raw = read_private_file(wheel)
        if sha256(archive_raw) != pin["wheel_sha256"]:
            raise ValueError(f"Dependency wheel archive SHA-256 mismatch: {dist}")
        with Releases(lambda: ValueError("Wheel directory descriptor could not be closed")) as held:
            held.acquire(open_directory, root)

        members = _verify_wheel_pin_stdlib(
            wheel,
            pin["wheel_sha256"],
            root,
            pin["distribution"],
            pin["version"],
            (),
        )
        _verify_wheel_interpreter_tag(archive_raw)

        for member in members:
            top = PurePosixPath(member).parts[0]
            if top == "validation" or top.startswith("validation."):
                raise ValueError(
                    "Approved dependency wheel must not contain a validation package or module"
                )
            if top == "virtualgpu" or top.startswith("virtualgpu."):
                raise ValueError(
                    "Approved dependency wheel must not contain a virtualgpu package or module"
                )
            if top in ("sitecustomize", "usercustomize") or top.startswith(
                ("sitecustomize.", "usercustomize.")
            ):
                raise ValueError(
                    "Approved dependency wheel must not contain sitecustomize or usercustomize"
                )

        native_members = {
            member
            for member in members
            if member.endswith(".so") or ".so." in PurePosixPath(member).name
        }
        pinned_roles = {role["member"]: role["sha256"] for role in pin["roles"]}
        if set(pinned_roles) != native_members:
            raise ValueError(f"Dependency wheel native members differ from pinned roles: {dist}")
        for member, expected_sha in sorted(pinned_roles.items()):
            if member not in members:
                raise ValueError(f"Pinned dependency wheel role absent from wheel: {member}")
            with open_archive(root, member) as (stream, _):
                raw = stream.read()
            if sha256(raw) != expected_sha or _urlsafe_sha256(raw) != members[member][0]:
                raise ValueError(f"Dependency wheel native member digest mismatch: {member}")

        verified_roots[root] = members
        stamps.append(_wheel_tree_stamps(wheel, root))
    return verified_roots, tuple(stamps)


def _verify_core_wheel_archive_and_tree(
    core_wheel,
    expected_wheel_sha256,
    revision,
    read_tagged_file,
):
    """Verify core wheel archive, RECORD, unpacked tree, DECISIONS-17B #2, and tag Python sources.

    Runs BEFORE the wheel root is added to sys.path or virtualgpu is imported.
    """
    require_digest(expected_wheel_sha256, "Core wheel")
    if type(core_wheel) is not dict or set(core_wheel) != CORE_WHEEL_KEYS:
        raise ValueError("Core wheel binding must contain the exact five registered keys")
    distribution = core_wheel["distribution"]
    version = core_wheel["version"]
    archive = core_wheel["archive"]
    root = core_wheel["root"]
    if (
        not isinstance(distribution, str)
        or not distribution.strip()
        or not isinstance(version, str)
        or not version.strip()
    ):
        raise ValueError("Core wheel distribution and version must be non-empty strings")
    if not private_path(archive) or not private_path(root):
        raise ValueError("Core wheel archive and root must be canonical private paths")
    module_files = _checked_core_wheel_modules(core_wheel["modules"])

    archive_raw = read_private_file(archive)
    if sha256(archive_raw) != expected_wheel_sha256:
        raise ValueError("Wheel archive SHA-256 mismatch")
    with Releases(lambda: ValueError("Wheel directory descriptor could not be closed")) as held:
        held.acquire(open_directory, root)

    members = _verify_wheel_pin_stdlib(
        archive,
        expected_wheel_sha256,
        root,
        distribution,
        version,
        module_files,
    )
    _verify_wheel_interpreter_tag(archive_raw)

    for member in members:
        top = PurePosixPath(member).parts[0]
        if top == "validation" or top.startswith("validation."):
            raise ValueError("Approved core wheel must not contain a validation package or module")

    if "virtualgpu/__init__.py" not in members:
        raise ValueError("Approved core wheel must include virtualgpu/__init__.py")
    virtualgpu_py = sorted(
        member
        for member in members
        if PurePosixPath(member).parts[0] == "virtualgpu" and member.endswith(".py")
    )
    for member in virtualgpu_py:
        tagged_bytes = read_tagged_file(revision, f"python/{member}")
        if members[member][0] != _urlsafe_sha256(tagged_bytes):
            raise ValueError(f"Wheel Python source differs from tagged python/{member}")

    core_member = dict(module_files)["virtualgpu._core"]
    if PurePosixPath(core_member).parts[0] != "virtualgpu":
        raise ValueError("Core wheel virtualgpu._core must reside under virtualgpu/")
    return module_files, members, core_member


def verify_geometry_core_wheel(
    core_wheel,
    expected_wheel_sha256,
    core,
    revision,
    read_tagged_file,
    *,
    modules=None,
    import_paths=None,
    expected_import_paths=None,
):
    """Verify the approved core wheel archive, members, RECORD, unpacked tree, and loaded _core."""
    module_files, members, core_member = _verify_core_wheel_archive_and_tree(
        core_wheel,
        expected_wheel_sha256,
        revision,
        read_tagged_file,
    )
    root = core_wheel["root"]
    expected_core_file = str(Path(root) / core_member)
    if getattr(core, "__file__", None) != expected_core_file:
        raise ValueError("Loaded virtualgpu._core file differs from the verified core wheel")
    with open_archive(root, core_member) as (stream, _):
        core_bytes = stream.read()
    if _urlsafe_sha256(core_bytes) != members[core_member][0]:
        raise ValueError("Loaded virtualgpu._core bytes differ from the verified core wheel")

    build_info = getattr(core, "build_info", None)
    if not callable(build_info):
        raise ValueError("Loaded virtualgpu._core lacks callable build_info()")
    build = _formal_build_stdlib(build_info(), revision)

    if modules is not None or import_paths is not None or expected_import_paths is not None:
        if modules is None or import_paths is None or expected_import_paths is None:
            raise ValueError(
                "Import verification requires modules, import_paths, and expected_import_paths"
            )
        if modules.get("virtualgpu._core") is not core:
            raise ValueError("Loaded virtualgpu._core module differs from sys.modules binding")
        _verify_wheel_imports_stdlib(
            root, module_files, modules, import_paths, expected_import_paths
        )

    return {
        "distribution": core_wheel["distribution"],
        "version": core_wheel["version"],
        "wheel_sha256": expected_wheel_sha256,
        "core_member": core_member,
        "core_file": expected_core_file,
        "core_sha256": sha256(core_bytes),
        "build": build,
        "members": members,
    }


def read_canonical_ir_file(root, digest):
    """Read root/ir/<sha256>.json without symlinks, verifying digest and canonical bytes."""
    require_digest(digest, "Official IR")
    relative = f"ir/{digest}.json"
    with open_archive(root, relative) as (stream, _):
        raw = stream.read()
    if sha256(raw) != digest:
        raise ValueError(f"{relative}: official IR SHA-256 mismatch")
    parsed = _strict_json_object(raw, relative)
    if canonical_ir(parsed) != raw:
        raise ValueError(f"{relative}: official IR bytes are not canonical")
    return raw.decode()


def read_official_archive(root, relative, expected_sha256, *, canonical=False):
    """Open the official forecast archive once, verify its digest, and parse strictly."""
    require_digest(expected_sha256, "Official predictions")
    with open_archive(root, relative) as (stream, _):
        raw = stream.read()
    if sha256(raw) != expected_sha256:
        raise ValueError("Official predictions archive SHA-256 mismatch")
    if canonical:
        record = read_canonical(raw)
        if type(record) is not dict:
            raise ValueError(f"{relative}: expected a JSON object")
        return record
    return _strict_json_object(raw, relative)


def verify_diagnostic_sources(revision, read_tagged_file, repo_root=None):
    """Hash DIAGNOSTIC_SOURCES at the tag and verify identical bytes in the checkout."""
    if repo_root is None:
        repo_root = REPO_ROOT
    tagged = diagnostic_source_digests(revision, read_tagged_file)
    if set(tagged) != set(DIAGNOSTIC_SOURCES):
        raise ValueError("Incomplete tagged near-L2 diagnostic sources")
    for path, digest in tagged.items():
        require_digest(digest, "Near-L2 source")
        with open_archive(repo_root, path) as (stream, _):
            working = stream.read()
        if sha256(working) != digest:
            raise ValueError(f"{path}: working tree source differs from tagged {revision}")
    return tagged


def verify_diagnostic_checkout(
    main,
    release,
    release_sha,
    core,
    core_wheel,
    wheel_sha256,
    repo_root=None,
):
    """Verify tag, approval, core wheel and build identity, GB10 profile, and diagnostic sources."""
    if repo_root is None:
        repo_root = REPO_ROOT
    revision = published_tag_revision()
    approval, approval_sha = read_published(main, SCORE_APPROVAL, "score_approved")
    identity = {
        "score_approval_sha256": approval_sha,
        "score_code_commit": approval["score_code_commit"],
        "profiles": approval["profiles"],
    }
    score_commit = verify_score_approval(main, identity, release, release_sha, revision)
    if require_reviewed_code(score_commit, capture=False) != revision:
        raise ValueError("Generate geometry only from the clean published v0.3-final checkout")
    verify_prediction_profiles(revision, identity["profiles"])

    def read_tagged(commit, path):
        return git("show", f"{commit}:{path}")

    wheel_check = verify_geometry_core_wheel(
        core_wheel,
        wheel_sha256,
        core,
        revision,
        read_tagged,
    )
    build = wheel_check["build"]
    tag_object = git("rev-parse", f"refs/tags/{TAG}").decode().strip()

    profile_path, profile_sha = PREDICTION_PROFILES["gb10"]
    profile_raw = read_tagged(revision, profile_path)
    if sha256(profile_raw) != profile_sha:
        raise ValueError("gb10: tagged prediction profile digest mismatch")
    _strict_json_object(profile_raw, profile_path)

    sources = verify_diagnostic_sources(revision, read_tagged, repo_root=repo_root)
    return {
        "revision": revision,
        "tag_object": tag_object,
        "build": build,
        "wheel_sha256": wheel_sha256,
        "score_approval_sha256": approval_sha,
        "score_code_commit": score_commit,
        "profiles": identity["profiles"],
        "gb10_profile_text": profile_raw.decode(),
        "gb10_profile_sha256": profile_sha,
        "diagnostic_sources_sha256": sources,
    }


def _inventory(inputs):
    return {
        f"{device}-{family}": {
            case["case_id"]: case for case in inputs[family]["devices"][device]["cases"]
        }
        for device in DEVICES
        for family in FAMILIES
    }


def verify_official_archive_bindings(official, checkout, inputs, release_inputs):
    """Check official archive identity and full IR index coverage against the plan."""
    expected = {
        "role": "official",
        "id": "official",
        "revision": checkout["revision"],
        "tag_object": checkout["tag_object"],
        "build": checkout["build"],
        "prediction_code_commit": checkout["score_code_commit"],
        "profiles": checkout["profiles"],
        "inputs": release_inputs,
    }
    for key, value in expected.items():
        if official.get(key) != value:
            raise ValueError(f"Official archive {key} differs from the checked freeze inputs")
    _formal_build_stdlib(official.get("build"), checkout["revision"])
    ir_index = official.get("ir")
    if not isinstance(ir_index, dict):
        raise ValueError("Official archive lacks an IR index")
    _checked_ir_bindings_stdlib(ir_index, _inventory(inputs))


def _validate_diagnostic_output(result, expected_cache):
    if not isinstance(result, dict):
        raise ValueError("Diagnostic entry point must return a dict")
    if result.get("l2_state") != expected_cache:
        raise ValueError(
            f"Diagnostic cache state mismatch: expected {expected_cache!r}, "
            f"got {result.get('l2_state')!r}"
        )
    status = result.get("status")
    if status == "ok":
        if set(result) != {"l2_state", "status", "w1_peak_bytes", "w2_total_read_bytes"}:
            raise ValueError("Unexpected keys in ok L2 geometry diagnostic output")
        metrics = {}
        for key, field in (("w1", "w1_peak_bytes"), ("w2", "w2_total_read_bytes")):
            value = result[field]
            if type(value) is not int or not 0 <= value <= U64_MAX:
                raise ValueError(f"Invalid {field} byte count in L2 geometry diagnostic output")
            metrics[key] = {"status": "ok", "bytes": value}
        return metrics
    if status == "unsupported":
        if set(result) != {"l2_state", "status", "reason"}:
            raise ValueError("Unexpected keys in unsupported L2 geometry diagnostic output")
        reason = result["reason"]
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Diagnostic unsupported output requires a non-empty reason")
        mapped = "uncomputable" if reason == UNCOMPUTABLE_REASON else "unsupported"
        return {
            "w1": {"status": mapped, "reason": reason},
            "w2": {"status": mapped, "reason": reason},
        }
    raise ValueError(f"Unknown L2 geometry diagnostic status: {status!r}")


def _resident_wave_summary(inputs):
    return resident_wave_triplet(inputs)


def build_geometry_artifact(
    root,
    official,
    official_predictions_sha256,
    inputs,
    release_inputs,
    checkout,
    diagnose_fn,
):
    """Compute the full GB10 near-L2 geometry artifact from official archived IR files."""
    require_digest(official_predictions_sha256, "Official predictions")
    sources = checkout["diagnostic_sources_sha256"]
    if set(sources) != set(DIAGNOSTIC_SOURCES):
        raise ValueError("Incomplete tagged near-L2 diagnostic sources")
    for digest in sources.values():
        require_digest(digest, "Near-L2 source")
    verify_official_archive_bindings(official, checkout, inputs, release_inputs)

    profile_text = checkout["gb10_profile_text"]
    profile_sha = checkout["gb10_profile_sha256"]
    if sha256(profile_text.encode()) != profile_sha:
        raise ValueError("gb10: profile text does not match its bound SHA-256")
    if checkout["profiles"]["gb10"]["sha256"] != profile_sha:
        raise ValueError("gb10: profile SHA-256 differs from approved profile bindings")

    triplet = _resident_wave_summary(inputs)
    rows = {}
    hits = []

    for family in FAMILIES:
        cohort = f"gb10-{family}"
        family_rows = {}
        for case in inputs[family]["devices"]["gb10"]["cases"]:
            case_id = case["case_id"]
            case_rows = {}
            official_case_ir = official["ir"][cohort][case_id]
            for config_id in sorted(case["config_ids"]):
                ir_record = official_case_ir[config_id]
                if ir_record["status"] != "ok":
                    unavailable = official_ir_unavailable(ir_record)
                    config_rows = {
                        cache: {"w1": dict(unavailable), "w2": dict(unavailable)}
                        for cache in CACHES
                    }
                else:
                    ir_text = read_canonical_ir_file(root, ir_record["sha256"])
                    config_rows = {}
                    for cache in CACHES:
                        raw_result = diagnose_fn(ir_text, profile_text, cache)
                        config_rows[cache] = _validate_diagnostic_output(raw_result, cache)
                for cache in CACHES:
                    for metric in ("w1", "w2"):
                        entry = config_rows[cache][metric]
                        if entry["status"] == "ok" and LOW_BYTES <= entry["bytes"] <= HIGH_BYTES:
                            hits.append(
                                {
                                    "family": family,
                                    "case_id": case_id,
                                    "config_id": config_id,
                                    "cache": cache,
                                    "metric": metric,
                                }
                            )
                case_rows[config_id] = config_rows
            family_rows[case_id] = case_rows
        rows[family] = family_rows

    artifact = {
        "inputs": {
            "revision": checkout["revision"],
            "target": TARGETS["gb10"],
            "diagnostic_sources_sha256": dict(sources),
            "manifests": {family: release_inputs[family] for family in FAMILIES},
            "aot_sha256": release_inputs["aot"],
            "ir_index_sha256": sha256(canonical_ir(official["ir"])),
            "profile_sha256": profile_sha,
            "official_predictions_sha256": official_predictions_sha256,
        },
        "rows": rows,
        "result_sha256": sha256(canonical_ir(rows)),
        "configuration_counts": {
            family: sum(map(len, cases.values())) for family, cases in rows.items()
        },
        "w1_w2_hits": hits,
        "resident_wave": triplet,
        "near_l2_issue_29": NEAR_L2_29,
    }
    freeze_view = {
        "revision": checkout["revision"],
        "profiles": checkout["profiles"],
        "predictions": {"sha256": official_predictions_sha256},
    }
    return verify_geometry(artifact, freeze_view, inputs, release_inputs, official, sources)


def publish_geometry_artifact(root, artifact, filename=None):
    """Publish a canonical geometry artifact exclusively inside a verified output root."""
    if filename is None:
        filename = GEOMETRY_ARTIFACT_NAME
    raw = canonical_json(artifact)
    root.recheck()
    publish_exclusive(root.descriptor, filename, raw)
    return {"path": filename, "sha256": sha256(raw)}


def write_geometry_artifact(destination, artifact):
    """Write a canonical JSON geometry payload once via no-follow descriptors and publish_exclusive."""
    dest = os.fspath(destination)
    if not private_path(dest):
        raise ValueError("Geometry destination must be a canonical private path")
    parent, _, name = dest.rpartition("/")
    if not parent:
        raise ValueError("Geometry destination must be inside a directory")
    raw = canonical_json(artifact)
    with Releases(lambda: ValueError("Destination directory could not be closed")) as held:
        directory = held.acquire(open_directory, parent)
        publish_exclusive(directory, name, raw)


def _derive_checkout(entry_file):
    if not isinstance(entry_file, str) or not os.path.isabs(entry_file):
        raise ValueError("Geometry entry must be launched by an absolute file path")
    path = Path(entry_file)
    if path.name != "v03_near_l2_diagnostic.py" or path.parent.name != "validation":
        raise ValueError("Geometry entry must run from validation/v03_near_l2_diagnostic.py")
    return str(path.parent.parent)


def _enumerate_checkout_python_paths(checkout):
    """Collect candidate repository-relative Python paths under validation/ and python/virtualgpu/."""
    candidates = set()
    root = Path(checkout)
    for base in (root / "validation", root / "python" / "virtualgpu"):
        if not base.is_dir():
            continue
        for item in base.rglob("*.py"):
            if item.is_symlink() or not item.is_file():
                continue
            rel = item.relative_to(root).as_posix()
            if _repo_relative_path(rel):
                candidates.add(rel)
    return sorted(candidates)


def _collect_tag_inputs(history, tag_object, revision, checkout):
    """Read all required tagged repository blobs through the verified strict Git reader."""
    release_raw = history.blob(history.pin, "validation/v03-manifest-release.json")
    score_approval_raw = history.blob(revision, "validation/v03-score-approval.json")
    fit_environment_raw = history.blob(revision, "validation/v03-fit-environment.json")
    input_blobs = {
        "gemm": history.blob(revision, "validation/v03-gemm-holdout.json"),
        "attention": history.blob(revision, "validation/v03-attention-holdout.json"),
        "aot": history.blob(revision, "validation/v03-holdout-aot-audit.json"),
        "history": history.blob(revision, "validation/v03-holdout-history.json"),
    }
    gb10_profile_raw = history.blob(revision, "profiles/gb10-0.23.0.json")
    diag_sources = (
        "crates/vgpu-core/src/from_ir.rs",
        "crates/vgpu-core/src/l2/mod.rs",
        "crates/vgpu-core/src/python.rs",
        "validation/v03_near_l2_diagnostic.py",
    )
    tag_blobs = {path: history.blob(revision, path) for path in diag_sources}
    for rel in _enumerate_checkout_python_paths(checkout):
        if rel not in tag_blobs and history.entry(revision, rel) is not None:
            tag_blobs[rel] = history.blob(revision, rel)
    return {
        "release_raw": release_raw,
        "score_approval_raw": score_approval_raw,
        "fit_environment_raw": fit_environment_raw,
        "input_blobs": input_blobs,
        "gb10_profile_raw": gb10_profile_raw,
        "tag_blobs": tag_blobs,
    }


def _parse_tagged_plan_and_profile(authority):
    """Validate tagged release, manifests, AOT audit, score approval, and GB10 profile bytes."""
    extra = authority.extra
    pred_record = authority.record
    release_raw = extra["release_raw"]
    if sha256(release_raw) != pred_record["release_sha256"]:
        raise ValueError("Manifest release digest differs from prediction authorization")
    release = _strict_json_object(release_raw, "validation/v03-manifest-release.json")
    if release.get("status") != "released":
        raise ValueError("Manifest release status mismatch")
    release_inputs = release.get("inputs")
    if type(release_inputs) is not dict or set(release_inputs) != set(INPUTS):
        raise ValueError("Manifest release inputs are incomplete")

    parsed_inputs = {}
    for key in ("gemm", "attention", "aot", "history"):
        raw = extra["input_blobs"][key]
        if sha256(raw) != release_inputs[key]:
            raise ValueError(f"Tagged {key} input digest differs from release")
        parsed_inputs[key] = _strict_json_object(raw, INPUTS[key])
    aot = parsed_inputs["aot"]
    if aot.get("history_sha256") != release_inputs["history"] or aot.get("manifests") != {
        family: release_inputs[family] for family in FAMILIES
    }:
        raise ValueError("Tagged AOT audit differs from release inputs")

    score_raw = extra["score_approval_raw"]
    if sha256(score_raw) != pred_record["score_approval_sha256"]:
        raise ValueError("Score approval digest differs from prediction authorization")
    score_approval = _strict_json_object(score_raw, "validation/v03-score-approval.json")
    score_code_commit = score_approval.get("score_code_commit")
    if type(score_code_commit) is not str or _COMMIT_RE.fullmatch(score_code_commit) is None:
        raise ValueError("Score approval lacks a valid score_code_commit")

    profile_raw = extra["gb10_profile_raw"]
    profile_sha = authority.identity["profiles"]["gb10"]["sha256"]
    if sha256(profile_raw) != profile_sha:
        raise ValueError("Tagged GB10 profile digest differs from identity")
    _strict_json_object(profile_raw, "profiles/gb10-0.23.0.json")
    return release, parsed_inputs, score_code_commit, profile_raw.decode("utf-8"), profile_sha


def run_formal_geometry(deployment_path, *, entry_file=__file__):
    """Execute the full formal geometry workflow with strict pre-/post-marker ordering."""

    # 1. Bootstrap under -I -S -B: derive checkout from __file__, keep stdlib ahead of checkout.
    def _bootstrap():
        if not (
            sys.flags.isolated == 1
            and sys.flags.no_site == 1
            and sys.flags.dont_write_bytecode == 1
        ):
            raise ValueError("Formal geometry requires python -I -S -B")
        checkout = _derive_checkout(entry_file)
        default_sys_path = list(sys.path)
        if checkout in default_sys_path:
            raise ValueError("Checkout root must not appear in default sys.path before bootstrap")
        sys.path.append(checkout)
        from validation import v03_approvals, v03_artifacts

        if not v03_artifacts.private_path(checkout):
            raise ValueError("Checkout path is not written canonically")
        _verify_real_directory(checkout)
        v03_approvals.read_checkout_file(checkout, _ENTRY_RELATIVE_PATH)
        actual_stdlib = _actual_standard_library()
        v03_approvals.require_standard_zip(default_sys_path, actual_stdlib[0])
        _require_pre_auth_isolation(checkout, sys.modules)
        return checkout, default_sys_path, actual_stdlib, v03_approvals, v03_artifacts

    checkout, default_sys_path, actual_stdlib, v03_approvals, v03_artifacts = _step(
        "bootstrap", _bootstrap
    )

    # 2. Strict Git authority verification (before touching deployment or any third-party module).
    def _read_auth():
        _require_pre_auth_isolation(checkout, sys.modules)
        authority = v03_approvals.read_authority(
            checkout,
            "geometry",
            reader=lambda history, tag_object, revision: _collect_tag_inputs(
                history, tag_object, revision, checkout
            ),
        )
        if authority.head != authority.revision or authority.status != b"":
            raise ValueError("Formal geometry requires a clean checkout at the tagged revision")
        _require_pre_auth_isolation(checkout, sys.modules)
        return authority

    authority = _step("authority", _read_auth)

    # 3. Private geometry deployment verification (fixed filename, SHA match before using paths).
    deployment = _step(
        "deployment",
        lambda: v03_approvals.load_deployment(
            deployment_path, "geometry", authority.deployment_sha256, checkout
        ),
    )

    # 4. Pre-marker environment and core wheel verification, then load virtualgpu._core from wheel.
    def _verify_env_before():
        expectation, interpreter_sha = _load_geometry_toolchain_expectation(authority.expectation)
        env = deployment["environment"]
        if type(env) is not dict or set(env) != GEOMETRY_ENVIRONMENT_KEYS:
            raise ValueError("GeometryEnvironment must contain exact seven registered keys")
        repo = env["repository"]
        if (
            type(repo) is not dict
            or set(repo) != {"root", "revision"}
            or repo["root"] != checkout
            or repo["revision"] != authority.revision
        ):
            raise ValueError("GeometryEnvironment repository differs from checkout or tag revision")
        interp = env["interpreter"]
        if type(interp) is not dict or set(interp) != {"path"}:
            raise ValueError("GeometryEnvironment interpreter must contain exact key path")
        interpreter_path = interp["path"]
        _verify_interpreter_and_environment(
            expectation, interpreter_sha, interpreter_path, actual_stdlib, env["standard_library"]
        )

        # Load only stdlib-only geometry modules after authority and before setting wheel sys.path.
        _load_post_auth_modules()
        tag_blobs = authority.extra["tag_blobs"]
        allowed_paths = _GEOMETRY_REVIEWED_CLOSURE | {
            rel for rel in tag_blobs if rel.startswith("python/virtualgpu/")
        }
        reviewed_by_module, reviewed_by_path = _verify_reviewed_sources(
            env["reviewed_sources"], checkout, tag_blobs, allowed_paths
        )

        matrix_record, _ = authority.authorizations["matrix"]
        dep_pins = _load_fit_dependency_wheel_pins(
            authority.extra["fit_environment_raw"],
            matrix_record["environment_expectation"]["sha256"],
        )

        core_wheel = env["core"]
        wheel_sha = authority.identity["build"]["wheel_sha256"]
        dep_wheels = env["dependency_wheels"]

        def read_tag_blob(commit, path):
            if commit != authority.revision or path not in tag_blobs:
                raise ValueError(f"Missing tagged blob: {path}")
            return tag_blobs[path]

        # Verify core wheel and all dependency wheels (RECORD, tags, native roles, DECISIONS-17B #2)
        # BEFORE modifying sys.path or importing virtualgpu.
        _verify_core_wheel_archive_and_tree(
            core_wheel, wheel_sha, authority.revision, read_tag_blob
        )
        dep_roots, _ = _verify_dependency_wheels(dep_wheels, dep_pins, core_wheel["root"], checkout)
        _verify_geometry_import_paths(
            env["import_paths"],
            default_sys_path,
            [core_wheel["root"], *dep_roots.keys()],
            checkout,
            actual_stdlib,
        )

        # Set exact approved sys.path and load virtualgpu._core from the verified formal wheel.
        sys.path[:] = list(env["import_paths"])
        from virtualgpu import _core as loaded_core

        if not callable(getattr(loaded_core, "diagnose_l2_geometry", None)):
            raise ValueError("Loaded virtualgpu._core lacks diagnose_l2_geometry")

        def observe_boundary():
            interp_stamp = _verify_interpreter_and_environment(
                expectation,
                interpreter_sha,
                interpreter_path,
                actual_stdlib,
                env["standard_library"],
            )
            if list(sys.path) != env["import_paths"]:
                raise ValueError("Runtime sys.path differs from approved geometry import_paths")
            v03_approvals.require_standard_zip(sys.path, actual_stdlib[0])
            wheel_check = verify_geometry_core_wheel(
                core_wheel,
                wheel_sha,
                loaded_core,
                authority.revision,
                read_tag_blob,
                modules=sys.modules,
                import_paths=sys.path,
                expected_import_paths=env["import_paths"],
            )
            verified_dep_roots, dep_stamps = _verify_dependency_wheels(
                dep_wheels, dep_pins, core_wheel["root"], checkout
            )
            _verify_geometry_loaded_modules(
                sys.modules,
                core_wheel["root"],
                wheel_check["members"],
                checkout,
                reviewed_by_module,
                reviewed_by_path,
                actual_stdlib,
                dependency_roots=verified_dep_roots,
            )
            stamps = (
                interp_stamp,
                _wheel_tree_stamps(core_wheel["archive"], core_wheel["root"]),
                dep_stamps,
            )
            return wheel_check, stamps

        wheel_check, before_stamps = observe_boundary()
        return loaded_core, wheel_check, before_stamps, observe_boundary, read_tag_blob

    loaded_core, wheel_check, before_stamps, observe_boundary, read_tag_blob = _step(
        "environment_before", _verify_env_before
    )

    # 5. Open public output root O under Releases and check prerequisites BEFORE marking.
    with v03_artifacts.Releases(lambda: GeometryRuleError("cleanup")) as held:
        root = _step(
            "prerequisites",
            lambda: v03_approvals.open_root(deployment["output_root"], "public_output"),
        )
        held.hold("public_output", root.close)

        def _verify_prereqs():
            release, parsed_inputs, score_code_commit, profile_text, profile_sha = (
                _parse_tagged_plan_and_profile(authority)
            )
            sources = verify_diagnostic_sources(
                authority.revision, read_tag_blob, repo_root=Path(checkout)
            )
            verify_fit_prerequisites(root, authority)
            forecast_run = v03_approvals.read_run(root, "forecast")
            verify_geometry_forecast_binding(
                forecast_run,
                authorization=authority.authorization,
                identity=authority.identity,
                geometry_deployment_sha256=authority.deployment_sha256,
                prediction_authorization=authority.record,
            )
            checkout_info = {
                "revision": authority.revision,
                "tag_object": authority.tag_object,
                "build": wheel_check["build"],
                "wheel_sha256": authority.identity["build"]["wheel_sha256"],
                "score_approval_sha256": authority.record["score_approval_sha256"],
                "score_code_commit": score_code_commit,
                "profiles": authority.identity["profiles"],
                "gb10_profile_text": profile_text,
                "gb10_profile_sha256": profile_sha,
                "diagnostic_sources_sha256": sources,
            }
            return release, parsed_inputs, forecast_run, checkout_info

        release, parsed_inputs, forecast_run, checkout_info = _step(
            "prerequisites", _verify_prereqs
        )

        # 6. Exclusive attempt marker BEFORE opening official forecast payload or IR bodies.
        marker = _step(
            "marker",
            lambda: reserve_geometry_marker(
                root,
                authority.identity,
                authority.deployment_sha256,
                authority.authorization,
                forecast_run,
                prediction_authorization=authority.record,
            ),
        )

        # 7. Post-marker: parse canonical official forecast archive from verified run bytes.
        def _parse_official():
            if OFFICIAL_PREDICTIONS_NAME not in forecast_run.outputs:
                raise ValueError("Forecast run is missing official predictions bytes")
            official_raw = forecast_run.outputs[OFFICIAL_PREDICTIONS_NAME]
            official = read_canonical(official_raw)
            if type(official) is not dict:
                raise ValueError("Official predictions archive must be a JSON object")
            return official, sha256(official_raw)

        official, official_sha = _step("official_archive", _parse_official)

        # 8. Post-marker: read canonical IR files and run virtualgpu._core.diagnose_l2_geometry.
        artifact = _step(
            "diagnostic",
            lambda: build_geometry_artifact(
                Path(deployment["output_root"]["path"]),
                official,
                official_sha,
                parsed_inputs,
                release["inputs"],
                checkout_info,
                loaded_core.diagnose_l2_geometry,
            ),
        )

        # 9. Second boundary check of environment and wheel BEFORE publishing any output.
        def _verify_env_after():
            _, after_stamps = observe_boundary()
            if after_stamps != before_stamps:
                raise ValueError("Geometry interpreter or wheel file identities changed during run")

        _step("environment_after", _verify_env_after)

        # 10. Publish canonical geometry artifact, then completion index last.
        def _publish():
            artifact_ref = publish_geometry_artifact(root, artifact)
            index_ref = publish_geometry_index(
                root, marker, prediction_authorization=authority.record
            )
            return artifact_ref, index_ref

        artifact_ref, index_ref = _step("publication", _publish)
        return {"marker": marker, "artifact": artifact_ref, "index": index_ref}


def main(argv=None):
    """CLI entry point: emits only fixed public failure text to stderr on error."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--deployment", required=True)
    try:
        args, extra = parser.parse_known_args(argv)
        if extra:
            raise GeometryRuleError("usage")
    except SystemExit:
        sys.stderr.write("Formal geometry failed: usage\n")
        return 2
    except GeometryRuleError as error:
        sys.stderr.write(f"{error}\n")
        return 2

    try:
        run_formal_geometry(args.deployment, entry_file=__file__)
    except GeometryRuleError as error:
        sys.stderr.write(f"{error}\n")
        return 1
    except Exception:
        sys.stderr.write("Formal geometry failed: unexpected\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

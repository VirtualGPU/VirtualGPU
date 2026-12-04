"""Verify the private, directly unpacked prediction toolchain before and after use."""

import base64
import csv
import hashlib
import io
import json
import os
import re
import stat
from dataclasses import dataclass
from email.parser import BytesHeaderParser
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from validation.provenance import REPO_ROOT
from validation.v03_artifacts import strict_json
from validation.v03_ptxas import TARGETS as PTXAS_TARGETS
from validation.v03_ptxas import PtxasPin
from validation.v03_score_code import SCORE_CODE

# Empty private directories, the in-wheel backend, and ordinary process settings.
# An explicit freeze must still supply and match each value used by the runner.
ENVIRONMENT_KEYS = frozenset(
    {
        "CUDA_VISIBLE_DEVICES",
        "HOME",
        "LANG",
        "LC_ALL",
        "PATH",
        "TMPDIR",
        "TZ",
        "TRITON_BACKENDS_IN_TREE",
        "TRITON_CACHE_DIR",
    }
)


@dataclass(frozen=True)
class WheelPin:
    archive: Path
    sha256: str
    root: Path
    distribution: str
    version: str
    # Distribution and import names can differ, and native modules may be nested.
    module_files: tuple[tuple[str, str], ...]

    def verify(self):
        with self.archive.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != self.sha256:
                raise ValueError("Wheel archive SHA-256 mismatch")
            source.seek(0)
            members = wheel_members(source, self.distribution, self.version)
        if _directory_files(self.root) != members:
            raise ValueError(
                "Unpacked wheel file tree, mode or bytes differ from the reviewed wheel"
            )
        for module, name in self.module_files:
            if not module or name not in members:
                raise ValueError("Invalid wheel module binding")
        return members


def _encoded(digest):
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def _member_name(name):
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


def wheel_members(source, distribution, version):
    files = {}
    with ZipFile(source) as archive:
        for item in archive.infolist():
            name = _member_name(item.filename.removesuffix("/") if item.is_dir() else item.filename)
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
                    _encoded(hashlib.file_digest(stream, "sha256").digest()),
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
        _member_name(name)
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


def _directory_files(root):
    if not root.is_absolute() or root.resolve(strict=True) != root or not root.is_dir():
        raise ValueError("Wheel root must be an absolute ordinary directory")
    files = {}
    pending = [root]
    while pending:
        for path in pending.pop().iterdir():
            name = _member_name(path.relative_to(root).as_posix())
            mode = path.lstat().st_mode
            if stat.S_ISDIR(mode):
                pending.append(path)
            elif stat.S_ISREG(mode):
                with path.open("rb") as stream:
                    files[name] = (
                        _encoded(hashlib.file_digest(stream, "sha256").digest()),
                        bool(mode & 0o111),
                    )
            else:
                raise ValueError("Unpacked wheel contains a link or special file")
    return files


def verify_imports(wheels, modules, import_paths, expected_paths):
    if tuple(import_paths) != tuple(expected_paths):
        raise ValueError("Unreviewed Python import path")
    bindings = {name: wheel.root / path for wheel in wheels for name, path in wheel.module_files}
    if len(bindings) != sum(len(wheel.module_files) for wheel in wheels):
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


def verify_environment(environment, frozen_environment):
    # The dedicated process gets an exact allowlist, including loader variables.
    if set(frozen_environment) - ENVIRONMENT_KEYS:
        raise ValueError("The toolchain environment admits an unreviewed override")
    if frozen_environment.get("TRITON_BACKENDS_IN_TREE") != "1":
        raise ValueError("Prediction requires the reviewed in-wheel backend")
    if frozen_environment.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Prediction requires an empty CUDA_VISIBLE_DEVICES")
    if dict(environment) != dict(frozen_environment):
        raise ValueError("The prediction environment differs from its freeze")


def verify_startup(flags, environment, frozen_environment, import_paths, expected_paths):
    if not (flags.isolated and flags.no_site and flags.dont_write_bytecode):
        raise ValueError("Use a dedicated Python process with -I -S -B")
    verify_environment(environment, frozen_environment)
    if tuple(import_paths) != tuple(expected_paths):
        raise ValueError("Unreviewed Python import path")
    roots = []
    for key in ("HOME", "TMPDIR", "TRITON_CACHE_DIR"):
        value = environment.get(key)
        if not value:
            raise ValueError(f"Missing private prediction directory: {key}")
        path = Path(value)
        if (
            not path.is_absolute()
            or path.resolve() != path
            or not path.is_dir()
            or path.stat().st_mode & 0o077
            or any(path.iterdir())
        ):
            raise ValueError(f"Prediction directory must be empty and private: {key}")
        roots.append(path)
    if len(set(roots)) != len(roots):
        raise ValueError("Prediction HOME, temporary files and cache need distinct directories")


@dataclass(frozen=True)
class NativePin:
    """Private identity for a reviewed interpreter, loader or library outside a wheel."""

    path: Path
    sha256: str

    def verify(self):
        if not self.path.is_absolute() or self.path.resolve(strict=True) != self.path:
            raise ValueError("A native toolchain path must name an ordinary absolute file")
        fd = os.open(self.path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode):
                raise ValueError("Invalid native toolchain file")
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            after = self.path.stat(follow_symlinks=False)
            identity = _file_stamp(before)
            if (
                _file_stamp(after) != identity
                or _file_stamp(os.fstat(stream.fileno())) != identity
                or digest != self.sha256
            ):
                raise ValueError("Native toolchain file changed or digest mismatch")
        return identity


def _file_stamp(info):
    return info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def observe_ptxas(pin, triton_path, bundled_path):
    if any(Path(path) != pin.path for path in (triton_path, bundled_path)):
        raise ValueError("Triton and the verbose assembler must select the same frozen ptxas")
    return pin.probe_version()


def verify_toolchain(
    wheels,
    modules,
    import_paths,
    expected_paths,
    environment,
    frozen_environment,
    assemblers,
    native_files,
):
    """Observe the verified toolchain at one boundary of the dedicated process."""
    verify_environment(environment, frozen_environment)
    for wheel in wheels:
        wheel.verify()
    verify_imports(wheels, modules, import_paths, expected_paths)
    return (
        tuple(observe_ptxas(*assembler) for assembler in assemblers),
        tuple(pin.verify() for pin in native_files),
    )


def require_unchanged_toolchain(before, after):
    if before != after:
        raise ValueError("Prediction toolchain file identities changed during the run")


# Tagged public expectation, private local binding and published receipt.
EXPECTATION = "validation/v03-prediction-toolchain.json"
EXPECTATION_STATUS = "prediction_toolchain_expected"
RECEIPT_STATUS = "prediction_toolchain_observed"
STARTUP_FLAGS = ("isolated", "no_site", "dont_write_bytecode")
# Fixed values keep the receipt free of locale, time zone and directory names.
PUBLIC_ENVIRONMENT = {
    "CUDA_VISIBLE_DEVICES": "",
    "LANG": "C.UTF-8",
    "LC_ALL": "C.UTF-8",
    "TRITON_BACKENDS_IN_TREE": "1",
    "TZ": "UTC",
}
PRIVATE_ENVIRONMENT = ENVIRONMENT_KEYS - PUBLIC_ENVIRONMENT.keys()
OBSERVED_FIELDS = ("python", "startup_flags", "wheels", "assemblers", "native_files", "environment")
RECEIPT_SCOPE = "Public projection. Private paths were verified only by the forecast process."
BOUNDARY_CHECKS = {"before": "matched", "after": "matched"}
# Roles are fixed names. A further role needs its own registered name here first.
NATIVE_ROLES = frozenset({"interpreter"})
CORE_MODULE = "virtualgpu._core"
DISTRIBUTION = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]{0,62}[A-Za-z0-9])?")
VERSION = re.compile(r"[0-9]+(?:\.[0-9]+){0,3}[a-z0-9.+-]{0,24}")
PYTHON_VERSION = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+")
MODULE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")
COMMIT = re.compile(r"[0-9a-f]{40}")
DIGEST = re.compile(r"[0-9a-f]{64}")
BUILTIN_ORIGINS = ("built-in", "frozen")


SAFE_PATH = re.compile(r"(?:/[A-Za-z0-9._][A-Za-z0-9._+-]*)+")
PACKAGE_DIRECTORIES = frozenset({"site-packages", "dist-packages"})


def safe_path(value):
    """A bound private path as written: ASCII, absolute, normalized, unambiguous.

    Each component holds letters, digits, dot, underscore, plus or hyphen and does not
    start with plus or hyphen, so the end of such a path is certain wherever a tool
    quotes it and it cannot be read as an option. Check the text before any Path is built,
    because a Path silently drops repeated slashes, dot components and a final slash.
    """
    return (
        type(value) is str
        and SAFE_PATH.fullmatch(value) is not None
        and not {".", ".."} & set(value.split("/"))
    )


def _path(value):
    if not safe_path(value):
        raise ValueError("Private toolchain binding: a bound path is not written canonically")
    return Path(value)


def _real_directory(value):
    """Require an existing directory that no symlink leads to at any level."""
    if not safe_path(value):
        raise ValueError("Directory is not written canonically")
    current = "/"
    for part in value.split("/")[1:]:
        current = os.path.join(current, part)
        if not stat.S_ISDIR(os.lstat(current).st_mode):
            raise ValueError("Directory path passes through a link or a file")


class ToolchainMismatch(ValueError):
    """Names only the failed rule. The cause is kept in `detail` for private evidence."""

    def __init__(self, rule, detail=None):
        super().__init__(f"Prediction toolchain check failed: {rule}")
        self.rule = rule
        self.detail = detail


def _checked(rule, check):
    # Operating system and tool errors quote private paths and raw tool output.
    try:
        return check()
    except Exception as error:
        raise ToolchainMismatch(rule, error) from None


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _text(pattern, value):
    return isinstance(value, str) and pattern.fullmatch(value) is not None


def _json_object(raw, keys, label):
    record = strict_json(raw)
    if not isinstance(record, dict) or record.keys() != set(keys):
        raise ValueError(f"{label}: unexpected fields")
    return record


def _rows(rows, fields, key, label):
    """Require a nonempty list of text records in ascending order of a unique key."""
    if (
        not isinstance(rows, list)
        or not rows
        or any(
            not isinstance(row, dict)
            or row.keys() != set(fields)
            or any(not isinstance(value, str) or not value for value in row.values())
            for row in rows
        )
    ):
        raise ValueError(f"{label}: unexpected records")
    names = [row[key] for row in rows]
    if names != sorted(set(names)):
        raise ValueError(f"{label}: records must be unique and sorted by {key}")
    return rows


def formal_build(build, revision):
    """Require the three-field formal build identity of one commit, with exact types."""
    if (
        not isinstance(build, dict)
        or build.keys() != {"commit", "dirty", "result_class"}
        or not _text(COMMIT, revision)
        or build["commit"] != revision
        or build["dirty"] is not False
        or build["result_class"] != "formal"
    ):
        raise ValueError("Toolchain receipt: expected the formal build of the tagged revision")
    return build


def load_expectation(raw):
    """Parse the tagged public expectation. It names no path, host or processor."""
    fields = ("status", *OBSERVED_FIELDS)
    record = _json_object(raw, fields, "Toolchain expectation")
    python, flags = record["python"], record["startup_flags"]
    if (
        record["status"] != EXPECTATION_STATUS
        or record["environment"] != PUBLIC_ENVIRONMENT
        or not isinstance(flags, dict)
        or flags.keys() != set(STARTUP_FLAGS)
        or any(value is not True for value in flags.values())
        or not isinstance(python, dict)
        or python.keys() != {"implementation", "version"}
        or python["implementation"] != "cpython"
        or not _text(PYTHON_VERSION, python["version"])
    ):
        raise ValueError("Toolchain expectation: unexpected status, interpreter or settings")
    wheels = _rows(record["wheels"], ("distribution", "version", "sha256"), "distribution", "Wheels")
    assemblers = _rows(
        record["assemblers"],
        ("target", "basename", "sha256", "version_output_sha256"),
        "target",
        "Assemblers",
    )
    natives = _rows(record["native_files"], ("role", "sha256"), "role", "Native files")
    if any(
        not _text(DISTRIBUTION, row["distribution"]) or not _text(VERSION, row["version"])
        for row in wheels
    ):
        raise ValueError("Toolchain expectation: invalid distribution name or version")
    digests = [row["sha256"] for row in (*wheels, *assemblers, *natives)]
    digests += [row["version_output_sha256"] for row in assemblers]
    if not all(_text(DIGEST, digest) for digest in digests):
        raise ValueError("Toolchain expectation: expected SHA-256 digests")
    if [(row["target"], row["basename"]) for row in assemblers] != sorted(
        (target, basename) for target, (basename, _) in PTXAS_TARGETS.items()
    ):
        raise ValueError("Toolchain expectation: expected one assembler for each registered target")
    roles = {row["role"] for row in natives}
    if not roles <= NATIVE_ROLES or "interpreter" not in roles:
        raise ValueError("Toolchain expectation: native files need registered roles")
    return record


@dataclass(frozen=True)
class PrivateToolchain:
    wheels: tuple
    core: dict
    import_paths: tuple
    assemblers: tuple
    native_files: tuple
    interpreter: Path
    environment: dict
    standard_library: tuple


def _modules(rows):
    """A wheel must name the modules that the forecast loads from it."""
    if (
        not isinstance(rows, list)
        or not rows
        or any(
            not isinstance(row, list)
            or len(row) != 2
            or not _text(MODULE, row[0])
            or not isinstance(row[1], str)
            or not row[1]
            for row in rows
        )
        or len({row[0] for row in rows}) != len(rows)
    ):
        raise ValueError("Private toolchain binding: expected registered module files")
    return tuple(map(tuple, rows))


def _directories(paths):
    if (
        not isinstance(paths, list)
        or not paths
        or not all(map(safe_path, paths))
        or len(set(paths)) != len(paths)
    ):
        raise ValueError("Private toolchain binding: expected distinct canonical directories")
    return tuple(paths)


def load_private_binding(raw, expectation):
    """Attach local paths to the public expectation. The binding itself is never published."""
    fields = (
        "nonce",
        "wheels",
        "core",
        "import_paths",
        "assemblers",
        "native_files",
        "environment",
        "standard_library",
    )
    record = _json_object(raw, fields, "Private toolchain binding")
    nonce, environment = record["nonce"], record["environment"]
    if not isinstance(nonce, str) or len(nonce) < 32 or set(nonce) - set("0123456789abcdef"):
        raise ValueError("Private toolchain binding: expected a nonce of at least 128 bits")
    if (
        not isinstance(environment, dict)
        or environment.keys() != PRIVATE_ENVIRONMENT
        or not all(isinstance(value, str) for value in environment.values())
    ):
        raise ValueError("Private toolchain binding: unexpected private environment")

    def local(name, fields, key):
        rows, public = record[name], expectation[name]
        if (
            not isinstance(rows, list)
            or any(not isinstance(row, dict) or row.keys() != set(fields) for row in rows)
            or [row[key] for row in rows] != [row[key] for row in public]
            or any(not isinstance(row[f], str) for row in rows for f in fields if f != "modules")
        ):
            raise ValueError(f"Private toolchain binding: {name} differ from the expectation")
        return zip(public, rows, strict=True)

    wheels = tuple(
        WheelPin(
            _path(row["archive"]),
            public["sha256"],
            _path(row["root"]),
            public["distribution"],
            public["version"],
            _modules(row["modules"]),
        )
        for public, row in local(
            "wheels", ("distribution", "archive", "root", "modules"), "distribution"
        )
    )
    assemblers = []
    for public, row in local("assemblers", ("target", "path", "version_output"), "target"):
        try:
            output = base64.b64decode(row["version_output"], validate=True)
        except ValueError:
            raise ValueError("Private toolchain binding: invalid version output") from None
        if hashlib.sha256(output).hexdigest() != public["version_output_sha256"]:
            raise ValueError("Private toolchain binding: assembler version output differs")
        assemblers.append(PtxasPin(_path(row["path"]), public["sha256"], output, public["target"]))
    natives = {
        public["role"]: NativePin(_path(row["path"]), public["sha256"])
        for public, row in local("native_files", ("role", "path"), "role")
    }
    core = record["core"]
    core_fields = {"distribution", "version", "archive", "root", "modules"}
    if (
        not isinstance(core, dict)
        or core.keys() != core_fields
        or any(not isinstance(core[f], str) for f in core_fields - {"modules"})
        or not _text(DISTRIBUTION, core["distribution"])
        or not _text(VERSION, core["version"])
    ):
        raise ValueError("Private toolchain binding: unexpected core wheel record")
    core = dict(core, modules=_modules(core["modules"]))
    if CORE_MODULE not in dict(core["modules"]):
        raise ValueError("Private toolchain binding: the core wheel must bind the native core")
    # Every remaining path is checked as written, before it is used anywhere.
    for value in (core["archive"], core["root"], *environment["PATH"].split(":")):
        _path(value)
    for key in PRIVATE_ENVIRONMENT - {"PATH"}:
        _path(environment[key])
    library = _directories(record["standard_library"])
    if any(PACKAGE_DIRECTORIES & set(path.split("/")) for path in library):
        raise ValueError("Private toolchain binding: a package directory is not a standard library")
    return PrivateToolchain(
        wheels,
        core,
        _directories(record["import_paths"]),
        tuple(assemblers),
        tuple(natives.values()),
        natives["interpreter"].path,
        {**PUBLIC_ENVIRONMENT, **environment},
        library,
    )


def verify_loaded_modules(modules, wheels, repository, reviewed_sources, standard_library):
    """Attribute every loaded module to a verified wheel, reviewed source or the standard library.

    `wheels` maps each unpacked root to its verified member names. Modules without a
    file must be built in or frozen. Namespace packages are rejected. Standard library
    files are located, not hashed, and shared libraries opened by native code are not seen.
    """
    for name, module in modules.items():
        origin = getattr(module, "__file__", None)
        if origin is None:
            source = getattr(getattr(module, "__spec__", None), "origin", None)
            if source not in BUILTIN_ORIGINS:
                raise ValueError(f"Loaded module has no reviewed origin: {name}")
            continue
        path = Path(origin) if isinstance(origin, str) else None
        if path is None or not path.is_absolute() or path.resolve() != path or not path.is_file():
            raise ValueError(f"Loaded module is not an ordinary absolute file: {name}")
        for root, members in wheels.items():
            if path.is_relative_to(root):
                found = path.relative_to(root).as_posix() in members
                break
        else:
            if path.is_relative_to(repository):
                found = path.relative_to(repository).as_posix() in reviewed_sources
            else:
                found = not PACKAGE_DIRECTORIES & set(path.parts) and any(
                    path.is_relative_to(root) for root in standard_library
                )
        if not found:
            raise ValueError(f"Loaded module is outside the reviewed toolchain: {name}")


def _tree_stamps(pin):
    files = [pin.archive, *(path for path in pin.root.rglob("*") if not path.is_dir())]
    return tuple(sorted((str(path), _file_stamp(path.lstat())) for path in files))


def observe_boundary(expectation, toolchain, runtime):
    """Verify the running process against both records at one boundary of the forecast.

    The runtime supplies flags, environment, import_paths, every loaded module,
    implementation, version, executable, the interpreter's own standard library
    directories and the assembler paths selected for each target. Repository modules
    must be reviewed scoring code in this checkout.
    Returns file identities to compare across the run and the core wheel SHA-256.
    A failure names its rule only. Bytes are rechecked at each boundary, so a change
    between two boundaries that is undone before the second one is not detected.
    """

    def interpreter():
        flags = {name: getattr(runtime.flags, name) == 1 for name in STARTUP_FLAGS}
        python = {"implementation": runtime.implementation, "version": runtime.version}
        if (
            flags != expectation["startup_flags"]
            or python != expectation["python"]
            or runtime.executable != str(toolchain.interpreter)
            # The exact list as the interpreter reports it. No set or Path hides a difference.
            or type(runtime.standard_library) is not list
            or runtime.standard_library != list(toolchain.standard_library)
        ):
            raise ValueError("Interpreter differs")
        for directory in toolchain.standard_library:
            _real_directory(directory)

    def wheels():
        core = toolchain.core
        with open(core["archive"], "rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        pin = WheelPin(
            Path(core["archive"]),
            digest,
            Path(core["root"]),
            core["distribution"],
            core["version"],
            core["modules"],
        )
        pins = (*toolchain.wheels, pin)
        roots = {pin.root: pin.verify() for pin in pins}
        if len(roots) != len(pins):
            raise ValueError("Wheel roots overlap")
        return pins, roots, digest

    _checked("interpreter", interpreter)
    _checked(
        "environment", lambda: verify_environment(runtime.environment, toolchain.environment)
    )
    pins, roots, core_sha256 = _checked("wheels", wheels)
    _checked(
        "wheel-modules",
        lambda: verify_imports(pins, runtime.modules, runtime.import_paths, toolchain.import_paths),
    )
    _checked(
        "loaded-modules",
        lambda: verify_loaded_modules(
            runtime.modules,
            roots,
            REPO_ROOT,
            SCORE_CODE,
            toolchain.standard_library,
        ),
    )
    stamps = (
        _checked("wheel-files", lambda: tuple(map(_tree_stamps, pins))),
        _checked(
            "assemblers",
            lambda: tuple(
                observe_ptxas(pin, *runtime.assemblers[pin.target]) for pin in toolchain.assemblers
            ),
        ),
        _checked("native-files", lambda: tuple(pin.verify() for pin in toolchain.native_files)),
    )
    return stamps, core_sha256


def toolchain_receipt(expectation_raw, binding_raw, authorization_sha256, identity, core_sha256):
    """Describe a toolchain that matched its expectation before and after the forecast."""
    expectation = load_expectation(expectation_raw)
    receipt = {
        "status": RECEIPT_STATUS,
        "scope": RECEIPT_SCOPE,
        "revision": identity["revision"],
        "tag_object": identity["tag_object"],
        "build": formal_build(identity["build"], identity["revision"]),
        "authorization_sha256": authorization_sha256,
        "expectation_sha256": hashlib.sha256(expectation_raw).hexdigest(),
        "private_binding_sha256": hashlib.sha256(binding_raw).hexdigest(),
        "core_wheel_sha256": core_sha256,
        "observed": {field: expectation[field] for field in OBSERVED_FIELDS},
        "boundary_checks": BOUNDARY_CHECKS,
    }
    return verify_receipt(receipt, expectation_raw, identity)


RECEIPT_FIELDS = frozenset(
    {
        "status",
        "scope",
        "revision",
        "tag_object",
        "build",
        "authorization_sha256",
        "expectation_sha256",
        "private_binding_sha256",
        "core_wheel_sha256",
        "observed",
        "boundary_checks",
    }
)


def verify_receipt(receipt, expectation_raw, identity):
    """Check the published projection. Readers cannot reverify the private paths."""
    expectation = load_expectation(expectation_raw)
    if not isinstance(receipt, dict) or receipt.keys() != RECEIPT_FIELDS:
        raise ValueError("Toolchain receipt: unexpected fields")
    if not _text(COMMIT, identity["tag_object"]):
        raise ValueError("Toolchain receipt: expected the published tag object")
    expected = {
        "status": RECEIPT_STATUS,
        "scope": RECEIPT_SCOPE,
        "revision": identity["revision"],
        "tag_object": identity["tag_object"],
        "expectation_sha256": hashlib.sha256(expectation_raw).hexdigest(),
        "boundary_checks": BOUNDARY_CHECKS,
    }
    observed = {field: expectation[field] for field in OBSERVED_FIELDS}
    # Compare serialized values so that 1 cannot stand in for true.
    if _canonical(receipt["observed"]) != _canonical(observed):
        raise ValueError("Toolchain receipt differs from the tagged expectation or the freeze")
    formal_build(identity["build"], identity["revision"])
    formal_build(receipt["build"], identity["revision"])
    if any(receipt[key] != value for key, value in expected.items()):
        raise ValueError("Toolchain receipt differs from the tagged expectation or the freeze")
    for key in ("authorization_sha256", "private_binding_sha256", "core_wheel_sha256"):
        if not _text(DIGEST, receipt[key]):
            raise ValueError(f"Toolchain receipt: expected a SHA-256 digest for {key}")
    return receipt

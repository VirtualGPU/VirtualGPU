"""Verify the private, directly unpacked prediction toolchain before and after use."""

import base64
import csv
import hashlib
import io
import os
import stat
from dataclasses import dataclass
from email.parser import BytesHeaderParser
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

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

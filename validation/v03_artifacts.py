"""Keep v0.3 forecast inputs and the one-time publication separate."""

import json
import math
import os
import re
import stat
from contextlib import ExitStack, contextmanager
from pathlib import PurePosixPath
from tempfile import NamedTemporaryFile

from validation.holdout import sha256


@contextmanager
def open_archive(root, relative):
    """Open a canonical archive path under root without following symlinks."""
    if not isinstance(relative, str):
        raise ValueError("An archive needs a relative path")
    path = PurePosixPath(relative)
    if path.is_absolute() or not path.parts or ".." in path.parts or path.as_posix() != relative:
        raise ValueError(f"Noncanonical archive path: {relative!r}")

    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    directory = os.open(root, directory_flags)
    try:
        for part in path.parts[:-1]:
            child = os.open(part, directory_flags, dir_fd=directory)
            os.close(directory)
            directory = child
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        fd = os.open(path.name, flags, dir_fd=directory)
        with os.fdopen(fd, "rb") as stream:
            identity = os.fstat(stream.fileno())
            if not stat.S_ISREG(identity.st_mode):
                raise ValueError(f"Archive is not a regular file: {relative}")
            yield stream, (identity.st_dev, identity.st_ino)
    finally:
        os.close(directory)


def load_archives(root, references):
    """Verify each archive's bytes from the same file used to obtain its identity."""
    identities = set()
    paths = set()
    archives = {}
    with ExitStack() as opened:
        for role, reference in references.items():
            if not isinstance(reference, dict) or reference.keys() != {"path", "sha256"}:
                raise ValueError(f"{role}: expected an archive path and SHA-256")
            path = reference["path"]
            stream, identity = opened.enter_context(open_archive(root, path))
            if path in paths or identity in identities:
                raise ValueError("Multiple archive roles refer to the same path or file")
            paths.add(path)
            identities.add(identity)
            raw = stream.read()
            if sha256(raw) != reference["sha256"]:
                raise ValueError(f"{role}: archive SHA-256 mismatch")
            archives[role] = strict_json(raw)
    return archives


class _Rejected(ValueError):
    pass


def _unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise _Rejected("Duplicate JSON field")
    return result


def _finite(text):
    value = float(text)
    if not math.isfinite(value):
        raise _Rejected("Non-finite JSON number")
    return value


def _constant(_name):
    raise _Rejected("Non-finite JSON number")


def strict_json(raw):
    """Parse UTF-8 JSON bytes, rejecting duplicate fields and every number that is not finite.

    Number literals such as 1e999 overflow to infinity in the standard parser, which
    also detects UTF-16 and UTF-32 and decodes lone surrogate bytes when given bytes.
    Decode strictly first. A byte order mark is rejected. An escape such as \\ud800 is
    valid JSON text and is kept. The errors never quote the input. Callers check their
    own schema and bytes.
    """
    try:
        if type(raw) is not bytes:
            raise ValueError
        return json.loads(
            raw.decode("utf-8", errors="strict"),
            object_pairs_hook=_unique,
            parse_float=_finite,
            parse_constant=_constant,
        )
    except _Rejected as error:
        raise ValueError(str(error)) from None
    except (ValueError, RecursionError):
        # Includes malformed text, invalid UTF-8 and integers over the interpreter's digit limit.
        raise ValueError("Invalid JSON") from None


def unique_object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def sync_directory(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def require_hard_links(directory):
    """Probe the official output directory before any label parsing."""
    with NamedTemporaryFile(dir=directory, prefix=".v03-link-check-") as probe:
        alias = probe.name + ".link"
        os.link(probe.name, alias)
        os.unlink(alias)


def _record_bytes(record):
    return (json.dumps(record, indent=2, allow_nan=False) + "\n").encode()


def reserve_attempt(marker, record):
    fd = os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(_record_bytes(record))
        stream.flush()
        os.fsync(stream.fileno())
    sync_directory(marker.parent)


def publish_result(destination, record):
    """Publish durably without replacing an existing result or cleaning failed attempts."""
    with NamedTemporaryFile(
        dir=destination.parent, prefix=f".{destination.name}.", suffix=".partial", delete=False
    ) as stream:
        stream.write(_record_bytes(record))
        stream.flush()
        os.fsync(stream.fileno())
        os.link(stream.name, destination)
        os.unlink(stream.name)
        os.fsync(stream.fileno())
    sync_directory(destination.parent)


# Canonical records, descriptor-relative reads and write-once publication for new v0.3 files.
# The functions above keep the byte layout of the records they already write.
PRIVATE_PATH = re.compile(r"(?:/[A-Za-z0-9._][A-Za-z0-9._+-]*)+")
NAME = re.compile(r"[A-Za-z0-9._][A-Za-z0-9._+-]*")


class PublicationInterrupted(RuntimeError):
    """A write did not finish. The target, a temporary file or neither may exist."""

    def __init__(self):
        super().__init__(
            "Publication was interrupted. Existing files are kept and nothing is retried."
        )


def canonical_json(value):
    """Serialize a new v0.3 record: sorted keys, compact separators, ASCII, one final LF."""
    text = json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return (text + "\n").encode("utf-8")


def read_canonical(raw):
    """Parse strictly, then require the bytes to be exactly the canonical serialization."""
    value = strict_json(raw)
    try:
        canonical = canonical_json(value)
    except (ValueError, RecursionError):
        raise ValueError("Invalid JSON") from None
    if canonical != raw:
        raise ValueError("JSON bytes are not canonical")
    return value


def private_path(value):
    """Whether text is a bound private path: absolute, normalized, unambiguous ASCII.

    Check the text as written. Each component holds letters, digits, dot, underscore,
    plus or hyphen, starts with none of plus and hyphen, and is not a dot component.
    """
    return (
        type(value) is str
        and PRIVATE_PATH.fullmatch(value) is not None
        and not {".", ".."} & set(value.split("/"))
        and os.path.normpath(value) == value
    )


def open_directory(path):
    """Open a private directory by walking each component without following a link."""
    if not private_path(path):
        raise ValueError("A private path is not written canonically")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    try:
        descriptor = os.open("/", flags)
    except OSError:
        raise ValueError("A private directory is missing or reached through a link") from None
    for part in path.split("/")[1:]:
        try:
            child = os.open(part, flags, dir_fd=descriptor)
        except OSError:
            raise ValueError("A private directory is missing or reached through a link") from None
        finally:
            # The parent is closed whether or not the next component opened.
            os.close(descriptor)
        descriptor = child
    return descriptor


def open_child(directory, name):
    """Open one subdirectory of an open directory without following a link."""
    if type(name) is not str or not NAME.fullmatch(name) or name in (".", ".."):
        raise ValueError("A directory name is not written canonically")
    try:
        return os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
    except OSError:
        raise ValueError("A private directory is missing or reached through a link") from None


def read_regular(directory, name):
    """Read a regular file by name inside an open directory. Return bytes and file identity."""
    if type(name) is not str or not NAME.fullmatch(name) or name in (".", ".."):
        raise ValueError("A file name is not written canonically")
    try:
        descriptor = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    except OSError:
        raise ValueError("A required file is missing or is a link") from None
    try:
        details = os.fstat(descriptor)
        if not stat.S_ISREG(details.st_mode):
            raise ValueError("A required file is not a regular file")
        with os.fdopen(os.dup(descriptor), "rb") as stream:
            return stream.read(), (details.st_dev, details.st_ino)
    except OSError:
        raise ValueError("A required file could not be read") from None
    finally:
        os.close(descriptor)


def read_private_file(path):
    """Read a regular file at a canonical private path through no-follow descriptors."""
    if not private_path(path):
        raise ValueError("A private path is not written canonically")
    parent, _, name = path.rpartition("/")
    if not parent:
        raise ValueError("A private file must be inside a directory")
    directory = open_directory(parent)
    try:
        return read_regular(directory, name)[0]
    finally:
        os.close(directory)


def _write_new(directory, name, raw):
    descriptor = os.open(
        name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o444, dir_fd=directory
    )
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def _require_absent(directory, name):
    if type(name) is not str or not NAME.fullmatch(name):
        raise ValueError("A file name is not written canonically")
    try:
        os.stat(name, dir_fd=directory, follow_symlinks=False)
    except FileNotFoundError:
        return
    except OSError:
        raise PublicationInterrupted() from None
    raise FileExistsError("The file already exists")


def create_exclusive(directory, name, raw):
    """Create a file that must not exist, such as an attempt marker, and sync it.

    An existing name raises FileExistsError before anything is written. A later
    failure raises PublicationInterrupted and leaves what was written.
    """
    _require_absent(directory, name)
    try:
        _write_new(directory, name, raw)
        os.fsync(directory)
    except FileExistsError:
        raise FileExistsError("The file already exists") from None
    except OSError:
        raise PublicationInterrupted() from None


def publish_exclusive(directory, name, raw):
    """Publish complete bytes under a name that must not exist, without replacement.

    Write and sync a temporary file, link it to the target, remove the temporary
    name and sync the directory. An existing target raises FileExistsError. Any
    other failure raises PublicationInterrupted: the target may already be linked,
    only the temporary file may remain, or neither. Nothing is removed or retried.
    """
    _require_absent(directory, name)
    temporary = f".{name}.{os.urandom(8).hex()}.partial"
    try:
        _write_new(directory, temporary, raw)
    except OSError:
        raise PublicationInterrupted() from None
    try:
        os.link(temporary, name, src_dir_fd=directory, dst_dir_fd=directory)
    except FileExistsError:
        # The target appeared after the first check. This call wrote only its own temporary file.
        try:
            os.unlink(temporary, dir_fd=directory)
        except OSError:
            raise PublicationInterrupted() from None
        raise FileExistsError("The file already exists") from None
    except OSError:
        raise PublicationInterrupted() from None
    try:
        os.unlink(temporary, dir_fd=directory)
        os.fsync(directory)
    except OSError:
        raise PublicationInterrupted() from None

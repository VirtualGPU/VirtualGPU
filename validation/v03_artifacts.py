"""Keep v0.3 forecast inputs and the one-time publication separate."""

import json
import os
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
            archives[role] = json.loads(raw, object_pairs_hook=unique_object)
    return archives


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

"""Formal v0.3 forecast entry: verified inputs in, write-once outputs out."""

import os
import stat

from validation.holdout import sha256
from validation.v02_score import require_digest
from validation.v03_artifacts import strict_json, sync_directory
from validation.v03_ldmatrix import canonical_ir

IR_DIRECTORY = "ir"


def store_ir(root, bodies):
    """Write each matched official IR once as ir/<sha256>.json with its canonical bytes."""
    for digest, raw in bodies.items():
        require_digest(digest, "Official IR")
        if sha256(raw) != digest or not _canonical_object(raw):
            raise ValueError("Official IR is not a canonical object with its archived SHA-256")
    try:
        os.mkdir(root / IR_DIRECTORY, 0o700)
    except FileExistsError:
        pass
    directory = os.open(root / IR_DIRECTORY, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for digest, raw in sorted(bodies.items()):
            name = f"{digest}.json"
            try:
                fd = os.open(
                    name,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                    0o444,
                    dir_fd=directory,
                )
            except FileExistsError:
                _require_same_ir(directory, name, raw)
                continue
            with os.fdopen(fd, "wb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
        os.fsync(directory)
    finally:
        os.close(directory)
    sync_directory(root)


def _canonical_object(raw):
    # Bytes and digest only. The frontend builds the IR and the core validates its schema.
    record = strict_json(raw)
    return isinstance(record, dict) and canonical_ir(record) == raw


def _require_same_ir(directory, name, raw):
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode) or stream.read() != raw:
            raise ValueError(f"Stored official IR differs from the forecast: {name}")


def verify_ir_store(root, official_ir):
    """Require exactly the IR files that the official archive indexes, with matching bytes."""
    indexed = {
        binding["sha256"]
        for cases in official_ir.values()
        for bindings in cases.values()
        for binding in bindings.values()
        if binding["status"] == "ok"
    }
    directory = os.open(root / IR_DIRECTORY, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        if set(os.listdir(directory)) != {f"{digest}.json" for digest in indexed}:
            raise ValueError("Stored IR files differ from the official archive index")
        for digest in sorted(indexed):
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
            fd = os.open(f"{digest}.json", flags, dir_fd=directory)
            with os.fdopen(fd, "rb") as stream:
                if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                    raise ValueError("Stored official IR is not a regular file")
                raw = stream.read()
            if sha256(raw) != digest or not _canonical_object(raw):
                raise ValueError(f"Stored official IR differs from its digest: {digest}")
    finally:
        os.close(directory)

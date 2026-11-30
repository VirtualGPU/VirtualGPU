"""Formal v0.3 forecast entry: verified inputs in, write-once outputs out."""

import os
import stat

from validation.holdout import sha256
from validation.v02_score import require_digest
from validation.v03_artifacts import sync_directory

IR_DIRECTORY = "ir"


def store_ir(root, bodies):
    """Write each matched official IR once as ir/<sha256>.json with its canonical bytes."""
    try:
        os.mkdir(root / IR_DIRECTORY, 0o700)
    except FileExistsError:
        pass
    directory = os.open(root / IR_DIRECTORY, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for digest, raw in sorted(bodies.items()):
            require_digest(digest, "Official IR")
            if sha256(raw) != digest:
                raise ValueError("Official IR bytes differ from their archived SHA-256")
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


def _require_same_ir(directory, name, raw):
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode) or stream.read() != raw:
            raise ValueError(f"Stored official IR differs from the forecast: {name}")

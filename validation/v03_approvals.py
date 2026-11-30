"""Read the stage approvals that are published once after the v0.3 tag."""

import re
from datetime import datetime

from validation.holdout import sha256
from validation.v03_artifacts import strict_json
from validation.v03_plan import git, require_ancestor

STAGE_TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}\+00:00")


def require_stage_timestamp(value, label):
    """Require the one UTC form of new stage records. Git ancestry, not this text, orders them."""
    if not isinstance(value, str) or not STAGE_TIMESTAMP.fullmatch(value):
        raise ValueError(f"{label}: expected UTC as YYYY-MM-DDTHH:MM:SS.ffffff+00:00")
    try:
        datetime.fromisoformat(value)
    except ValueError:
        raise ValueError(f"{label}: expected a valid UTC date and time") from None


def read_added_once(main, path, status, after):
    """Read a record that first-parent main added once, in a commit after the given one."""
    if git("rev-parse", "--is-shallow-repository").strip() != b"false":
        raise ValueError(f"{path}: verification requires complete Git history")
    raw = git("show", f"{main}:{path}")
    record = strict_json(raw)
    if not isinstance(record, dict) or record.get("status") != status:
        raise ValueError(f"{path}: expected {status}")
    require_stage_timestamp(record.get("timestamp_utc"), path)
    changes = git("log", "--first-parent", "--format=%H", main, "--", path).decode().splitlines()
    if len(changes) != 1:
        raise ValueError(f"{path}: must be added once and never changed")
    added = changes[0]
    names = git("diff", "--name-status", "--find-renames", f"{added}^1", added).decode()
    if f"A\t{path}" not in names.splitlines():
        raise ValueError(f"{path}: history must record an addition")
    require_ancestor(after, added)
    if added == after:
        raise ValueError(f"{path}: must be added in a later commit")
    return record, sha256(raw), added

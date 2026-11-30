"""Shared authority layer for the formal v0.3 stages after the tag.

Everything here runs before a stage is authorized, so it imports the standard
library and standard-library-only helpers. It never imports the capture plan.

Call order for a producer:

1. ``admit_repository(checkout)`` and ``verify_git_pin(expectation_bytes)``. No Git yet.
2. ``StrictGit(checkout, expectation_bytes)``, then ``pin_published_main()`` once.
3. ``History(git, pin)``, ``tagged_revision``, ``read_authorizations``.
4. ``load_deployment`` with the digest from the authorization, then ``open_root``.
5. ``reserve_marker`` before real inputs are read, ``publish_index`` last.

The checks detect inconsistency. They do not defend against a controlled host,
a copied output root that is run elsewhere, or a marker that someone deleted.
"""

import hashlib
import os
import re
import subprocess
import threading
from datetime import datetime, timezone

from validation.v03_artifacts import (
    canonical_json,
    create_exclusive,
    open_directory,
    private_path,
    publish_exclusive,
    read_canonical,
    read_private_file,
    read_regular,
)

GIT = "/usr/bin/git"
# Search path of the Git processes started here. Not taken from the environment or a deployment.
GIT_PATH = "/usr/bin:/bin"
ORIGIN_URL = "https://github.com/VirtualGPU/VirtualGPU.git"
GIT_CONFIG = (
    "[core]\n"
    "\trepositoryformatversion = 0\n"
    "\tfilemode = true\n"
    "\tbare = false\n"
    "\tlogallrefupdates = true\n"
    '[remote "origin"]\n'
    f"\turl = {ORIGIN_URL}\n"
    "\tfetch = +refs/heads/*:refs/remotes/origin/*\n"
    '[branch "main"]\n'
    "\tremote = origin\n"
    "\tmerge = refs/heads/main\n"
).encode()
MAIN_REF = "refs/remotes/origin/main"
TAG_REF = "refs/tags/v0.3-final"
LEGACY_TAG_REF = "refs/tags/v0.2-final"
STDOUT_LIMIT = 64 * 1024 * 1024
STDERR_LIMIT = 64 * 1024

COMMIT = re.compile(r"[0-9a-f]{40}")
DIGEST = re.compile(r"[0-9a-f]{64}")
NONCE = re.compile(r"[0-9a-f]{32}")
STAGE_TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}\+00:00")
REGULAR_MODES = (b"100644", b"100755")

STAGES = ("matrix", "fit", "forecast", "geometry")
APPROVALS = {
    "matrix": ("validation/v03-approvals/matrix.json", "matrix_approved"),
    "fit": ("validation/v03-approvals/fit.json", "fit_approved"),
    "prediction": ("validation/v03-approvals/prediction.json", "prediction_approved"),
}
STAGE_APPROVAL = {
    "matrix": "matrix",
    "fit": "fit",
    "forecast": "prediction",
    "geometry": "prediction",
}
STAGE_OUTPUTS = {
    "matrix": (
        "v03-fit-matrix.json",
        "v03-fit-row-inventory.json",
        "v03-matrix-environment-receipt.json",
    ),
    "fit": ("v03-fit-bundle.json", "v03-fit-environment-receipt.json"),
    "forecast": (
        "v03-ldmatrix-control.json",
        "v03-prediction-toolchain-receipt.json",
        "v03-predictions.json",
        "v03-sensitivity.json",
    ),
    "geometry": ("v03-near-l2-geometry.json",),
}
INPUT_ROLES = {
    "matrix": {"historical_inputs", "historical_ir", "build"},
    "fit": {"historical_inputs", "historical_ir", "build"},
    "forecast": {"aot"},
    "geometry": set(),
}
STAGE_PRIVATE_KEY = {
    "matrix": "runtime",
    "fit": "runtime",
    "forecast": "toolchain",
    "geometry": "environment",
}
ROOT_ID = ".v03-root-id.json"
ROOT_SCHEMA = "v03-root-id-v1"
ROOT_PURPOSES = ("public_output", "private_evidence")

REGISTRATION_PATHS = {
    "scope": "validation/v03-training-profile-amendment.md",
    "execution": "validation/v03-training-execution-amendment.md",
}
# The execution registration is not merged. Until its introduction is pinned, no identity passes.
REGISTRATIONS = {
    "scope": {
        "commit": "df3bb765aa50a23d767a5d4ea985d182c584ddd7",
        "path": REGISTRATION_PATHS["scope"],
        "sha256": "c28b92dafabcf34da8fd551a2f33c0ca7ca21c06752ac6c5a2ea689f9a29b9e3",
    },
    "execution": None,
}
PROFILES = {
    "gb10": {
        "path": "profiles/gb10-0.23.0.json",
        "sha256": "f5fa8ecccc7900bf409a2c06f6119fd57c1c915c5d97d537d152335612ab0006",
    },
    "rtx4070": {
        "path": "validation/v03-prediction-profiles/rtx4070-carry-over.json",
        "sha256": "507149c3f2a56d38eff34eba1561a7a445eb9a35b0b3f1e17c22ab874a84d021",
    },
}


class AuthorityError(ValueError):
    """A fixed description of a failed authority check. It never quotes input or a path."""


def _sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def _is(pattern, value):
    return type(value) is str and pattern.fullmatch(value) is not None


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def require_stage_timestamp(value, label):
    """Require the one UTC form of new records. Git ancestry, not this text, orders them."""
    if not _is(STAGE_TIMESTAMP, value):
        raise AuthorityError(f"{label}: expected UTC as YYYY-MM-DDTHH:MM:SS.ffffff+00:00")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        raise AuthorityError(f"{label}: expected a valid UTC date and time") from None
    if parsed.isoformat(timespec="microseconds") != value:
        raise AuthorityError(f"{label}: expected a valid UTC date and time")


def _exact(record, keys, label):
    if type(record) is not dict or record.keys() != set(keys):
        raise AuthorityError(f"{label}: unexpected fields")
    return record


def _ref(value, label):
    _exact(value, ("path", "sha256"), label)
    if type(value["path"]) is not str or not value["path"] or not _is(DIGEST, value["sha256"]):
        raise AuthorityError(f"{label}: expected a path and a SHA-256")
    return value


# Repository admission. Nothing here runs Git.


def _absent(directory, name):
    try:
        os.stat(name, dir_fd=directory, follow_symlinks=False)
    except FileNotFoundError:
        return True
    except OSError:
        return False
    return False


def _subdirectory(directory, name):
    """Open a real subdirectory, or return None when the name does not exist."""
    try:
        return os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
    except FileNotFoundError:
        return None
    except OSError:
        raise AuthorityError("Repository metadata is reached through a link") from None


def admit_repository(checkout):
    """Check the clone's configuration bytes and reject repository features, before any Git.

    The checkout must be an ordinary clone of the public repository whose
    configuration was never edited. Alternates, grafts, shallow history, promisor
    packs, replacement refs and per-worktree configuration are refused.
    """
    try:
        root = open_directory(checkout)
    except ValueError:
        raise AuthorityError("The checkout is not a canonical real directory") from None
    opened = [root]
    try:
        git = _subdirectory(root, ".git")
        if git is None:
            raise AuthorityError("The checkout has no ordinary .git directory")
        opened.append(git)
        try:
            config, _ = read_regular(git, "config")
        except ValueError:
            raise AuthorityError("The repository configuration is not a regular file") from None
        if config != GIT_CONFIG:
            raise AuthorityError("The repository configuration differs from an ordinary clone")
        for name in ("config.worktree", "shallow", "commondir", "gitdir"):
            if not _absent(git, name):
                raise AuthorityError("The repository uses a disallowed feature")
        info = _subdirectory(git, "info")
        if info is not None:
            opened.append(info)
            if not _absent(info, "grafts"):
                raise AuthorityError("The repository uses a disallowed feature")
        objects = _subdirectory(git, "objects")
        if objects is None:
            raise AuthorityError("The repository has no object directory")
        opened.append(objects)
        object_info = _subdirectory(objects, "info")
        if object_info is not None:
            opened.append(object_info)
            for name in ("alternates", "http-alternates"):
                if not _absent(object_info, name):
                    raise AuthorityError("The repository uses a disallowed feature")
        pack = _subdirectory(objects, "pack")
        if pack is not None:
            opened.append(pack)
            if any(name.endswith(".promisor") for name in os.listdir(pack)):
                raise AuthorityError("The repository uses a disallowed feature")
        refs = _subdirectory(git, "refs")
        if refs is None:
            raise AuthorityError("The repository has no reference directory")
        opened.append(refs)
        if not _absent(refs, "replace"):
            raise AuthorityError("The repository uses a disallowed feature")
        if not _absent(git, "packed-refs"):
            try:
                packed, _ = read_regular(git, "packed-refs")
            except ValueError:
                raise AuthorityError("The packed references are not a regular file") from None
            if any(b" refs/replace/" in line for line in packed.split(b"\n")):
                raise AuthorityError("The repository uses a disallowed feature")
    finally:
        for descriptor in opened:
            os.close(descriptor)


def read_checkout_file(checkout, relative):
    """Read a tracked file from the checkout by its fixed repository path, without links."""
    parts = relative.split("/") if type(relative) is str else []
    if not parts or not private_path("/" + relative):
        raise AuthorityError("A repository path is not written canonically")
    try:
        directory = open_directory(checkout)
    except ValueError:
        raise AuthorityError("The checkout is not a canonical real directory") from None
    try:
        for part in parts[:-1]:
            child = _subdirectory(directory, part)
            if child is None:
                raise AuthorityError("A required repository file is missing")
            os.close(directory)
            directory = child
        return read_regular(directory, parts[-1])[0]
    except ValueError as error:
        if isinstance(error, AuthorityError):
            raise
        raise AuthorityError("A required repository file is missing") from None
    finally:
        os.close(directory)


def verify_git_pin(expectation_raw):
    """Check the installed Git against the checkout's tagged expectation, before running it.

    The expectation is still untrusted here. Authenticate its bytes against the tag
    and the approved chain with ``authenticate_expectation`` once history is read.
    """
    try:
        record = read_canonical(expectation_raw)
    except ValueError:
        raise AuthorityError("The tagged expectation is not canonical JSON") from None
    pin = record.get("git") if type(record) is dict else None
    _exact(pin, ("executable", "sha256"), "Git pin")
    if pin["executable"] != GIT or not _is(DIGEST, pin["sha256"]):
        raise AuthorityError("Git pin: expected the fixed executable and its SHA-256")
    try:
        actual = _sha256(read_private_file(GIT))
    except ValueError:
        raise AuthorityError("The pinned Git executable is not a regular file") from None
    if actual != pin["sha256"]:
        raise AuthorityError("The installed Git differs from the pinned executable")
    return pin["sha256"]


# Strict Git reader.


def _drain(stream, limit, sink):
    data = stream.read(limit + 1)
    sink.append(len(data) > limit)
    if sink[-1]:
        while stream.read(65536):
            pass


class StrictGit:
    """Run the six local history commands and the one remote query in a fixed environment.

    Git starts only after the repository is admitted and the installed executable
    matches the pin in the checkout's expectation. The search path of these Git
    processes is a constant. It is separate from the path a stage verifies after
    authorization, and neither stands in for the other.
    """

    def __init__(self, checkout, expectation_raw):
        if not private_path(checkout):
            raise AuthorityError("The checkout is not written canonically")
        if GIT != GIT_PATH.split(":")[0] + "/git":
            raise AuthorityError("The fixed search path does not resolve Git first")
        admit_repository(checkout)
        verify_git_pin(expectation_raw)
        path = GIT_PATH
        self._checkout = checkout
        self._environment = {
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": "/dev/null",
            "GIT_CONFIG_SYSTEM": "/dev/null",
            "GIT_NO_LAZY_FETCH": "1",
            "GIT_NO_REPLACE_OBJECTS": "1",
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_OPTIONAL_LOCKS": "0",
            "LC_ALL": "C",
            "PATH": path,
        }
        self._batch = None
        self._batch_bytes = 0
        self._batch_overflow = []
        self._pinned = False

    def _run(self, *arguments):
        process = subprocess.Popen(
            [
                "/usr/bin/git",
                "--no-pager",
                "-C",
                self._checkout,
                "-c",
                "core.commitGraph=false",
                *arguments,
            ],
            env=self._environment,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        overflow = []
        errors = threading.Thread(target=_drain, args=(process.stderr, STDERR_LIMIT, overflow))
        errors.start()
        output = process.stdout.read(STDOUT_LIMIT + 1)
        if len(output) > STDOUT_LIMIT:
            process.kill()
        errors.join()
        status = process.wait()
        process.stdout.close()
        process.stderr.close()
        if len(output) > STDOUT_LIMIT or overflow[0]:
            raise AuthorityError("A Git command exceeded its output limit")
        if status:
            raise AuthorityError("A Git command failed")
        return output

    def is_complete(self):
        if self._run("rev-parse", "--is-shallow-repository") != b"false\n":
            raise AuthorityError("The repository history is shallow")

    def _identifier(self, output):
        text = output.decode("ascii", errors="replace")
        if not text.endswith("\n") or not _is(COMMIT, text[:-1]):
            raise AuthorityError("A Git command returned an unexpected identifier")
        return text[:-1]

    def reference(self, name):
        """Resolve one of the three fixed references to its object ID."""
        if name not in (MAIN_REF, TAG_REF, LEGACY_TAG_REF):
            raise AuthorityError("Only the fixed references may be resolved")
        return self._identifier(self._run("rev-parse", "--verify", name))

    def head(self):
        return self._identifier(self._run("rev-parse", "HEAD"))

    def status(self):
        """Porcelain status including untracked and ignored files. Empty means clean."""
        return self._run(
            "status", "--porcelain=v1", "-z", "--untracked-files=all", "--ignored=matching"
        )

    def first_parent(self, pin):
        if not _is(COMMIT, pin):
            raise AuthorityError("Expected a pinned commit")
        chain = self._run("rev-list", "--first-parent", pin).decode("ascii", "replace").split("\n")
        if chain[-1] != "" or not chain[:-1] or not all(_is(COMMIT, item) for item in chain[:-1]):
            raise AuthorityError("The first-parent history is malformed")
        chain.pop()
        if chain[0] != pin or len(set(chain)) != len(chain):
            raise AuthorityError("The first-parent history is malformed")
        return chain

    def pin_published_main(self):
        """Pin main once: the local remote-tracking ref must equal the remote branch now."""
        if self._pinned:
            raise AuthorityError("Published main is pinned once per run")
        self._pinned = True
        pin = self.reference(MAIN_REF)
        remote = self._run("ls-remote", "--exit-code", "origin", "refs/heads/main")
        if remote != f"{pin}\trefs/heads/main\n".encode():
            raise AuthorityError("Fetch origin. The cached main differs from published main.")
        return pin

    def _read(self, size):
        self._batch_bytes += size
        if self._batch_bytes > STDOUT_LIMIT:
            self.close()
            raise AuthorityError("A Git command exceeded its output limit")
        data = self._batch.stdout.read(size)
        if len(data) != size:
            raise AuthorityError("A Git object is missing or truncated")
        return data

    def object(self, identifier):
        """Read one object through the persistent batch reader and recompute its Git SHA-1."""
        if not _is(COMMIT, identifier):
            raise AuthorityError("Expected a 40-character lowercase object ID")
        if self._batch is None:
            self._batch = subprocess.Popen(
                [
                    "/usr/bin/git",
                    "--no-pager",
                    "-C",
                    self._checkout,
                    "-c",
                    "core.commitGraph=false",
                    "cat-file",
                    "--batch",
                ],
                env=self._environment,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            threading.Thread(
                target=_drain,
                args=(self._batch.stderr, STDERR_LIMIT, self._batch_overflow),
                daemon=True,
            ).start()
        try:
            self._batch.stdin.write(identifier.encode() + b"\n")
            self._batch.stdin.flush()
        except OSError:
            raise AuthorityError("A Git object is missing or truncated") from None
        header = b""
        while not header.endswith(b"\n"):
            if len(header) > 128:
                raise AuthorityError("A Git object is missing or truncated")
            header += self._read(1)
        fields = header[:-1].split(b" ")
        if len(fields) != 3 or fields[0] != identifier.encode() or not fields[2].isdigit():
            raise AuthorityError("A Git object is missing or truncated")
        kind, size = fields[1], int(fields[2])
        if kind not in (b"commit", b"tree", b"blob", b"tag"):
            raise AuthorityError("A Git object has an unexpected type")
        payload = self._read(size)
        if self._read(1) != b"\n":
            raise AuthorityError("A Git object is missing or truncated")
        digest = hashlib.sha1(kind + b" " + fields[2] + b"\0" + payload, usedforsecurity=False)
        if digest.hexdigest() != identifier or (self._batch_overflow and self._batch_overflow[0]):
            raise AuthorityError("A Git object does not match its ID")
        return kind.decode(), payload

    def close(self):
        if self._batch is not None:
            process, self._batch = self._batch, None
            for stream in (process.stdin, process.stdout):
                try:
                    stream.close()
                except OSError:
                    pass
            process.kill()
            process.wait()
            process.stderr.close()


# History.


def _commit_links(payload):
    """Return the tree and parents named in a commit object's header."""
    header = payload.split(b"\n\n", 1)[0].split(b"\n")
    tree, parents = None, []
    for line in header:
        key, _, value = line.partition(b" ")
        text = value.decode("ascii", "replace")
        if key == b"tree":
            if tree is not None or not _is(COMMIT, text):
                raise AuthorityError("A commit object is malformed")
            tree = text
        elif key == b"parent":
            if not _is(COMMIT, text):
                raise AuthorityError("A commit object is malformed")
            parents.append(text)
    if tree is None:
        raise AuthorityError("A commit object is malformed")
    return tree, tuple(parents)


def _tree_entries(payload):
    entries, position = {}, 0
    while position < len(payload):
        space = payload.find(b" ", position)
        end = payload.find(b"\0", space)
        if space < 0 or end < 0 or end + 20 > len(payload):
            raise AuthorityError("A tree object is malformed")
        name = payload[space + 1 : end]
        if name in entries:
            raise AuthorityError("A tree object is malformed")
        entries[name] = payload[position:space], payload[end + 1 : end + 21].hex()
        position = end + 21
    return entries


class History:
    """All commits reachable from pinned main, with the validated first-parent chain."""

    def __init__(self, git, pin):
        git.is_complete()
        self._git = git
        self.pin = pin
        self.chain = git.first_parent(pin)
        self._commits = {}
        self._trees = {}
        pending = [pin]
        while pending:
            identifier = pending.pop()
            if identifier in self._commits:
                continue
            kind, payload = git.object(identifier)
            if kind != "commit":
                raise AuthorityError("A parent is not a commit")
            self._commits[identifier] = _commit_links(payload)
            pending.extend(self._commits[identifier][1])
        for position, identifier in enumerate(self.chain):
            parents = self._commits[identifier][1]
            following = self.chain[position + 1 : position + 2]
            if list(parents[:1]) != following:
                raise AuthorityError("The first-parent history does not match the commits")
        self._index = {identifier: position for position, identifier in enumerate(self.chain)}

    def reaches(self, descendant, ancestor):
        """Whether ancestor is reachable from descendant through any parents."""
        if descendant not in self._commits or ancestor not in self._commits:
            raise AuthorityError("A commit is absent from pinned main history")
        seen, pending = set(), [descendant]
        while pending:
            identifier = pending.pop()
            if identifier == ancestor:
                return True
            if identifier not in seen:
                seen.add(identifier)
                pending.extend(self._commits[identifier][1])
        return False

    def require_before(self, earlier, later, label):
        """A strict ancestry edge: distinct commits, the earlier reachable from the later."""
        if earlier == later or not self.reaches(later, earlier):
            raise AuthorityError(f"{label}: required Git order does not hold")

    def entry(self, commit, path):
        """Mode and blob of an exact path in a commit, or None when it is absent."""
        if commit not in self._commits:
            raise AuthorityError("A commit is absent from pinned main history")
        identifier, found = self._commits[commit][0], None
        parts = path.encode().split(b"/")
        for depth, part in enumerate(parts):
            if identifier not in self._trees:
                kind, payload = self._git.object(identifier)
                if kind != "tree":
                    raise AuthorityError("A tree entry does not name a tree")
                self._trees[identifier] = _tree_entries(payload)
            found = self._trees[identifier].get(part)
            if found is None:
                return None
            if depth + 1 < len(parts):
                if found[0] != b"40000":
                    return None
                identifier = found[1]
        return found

    def blob(self, commit, path):
        """Bytes of a regular file at an exact path in a commit."""
        found = self.entry(commit, path)
        if found is None or found[0] not in REGULAR_MODES:
            raise AuthorityError("A required file is absent from the commit")
        kind, payload = self._git.object(found[1])
        if kind != "blob":
            raise AuthorityError("A tree entry does not name a file")
        return payload

    def introduction(self, path):
        """The one first-parent main commit that added a path which never changed afterwards.

        Compare every main commit with its first parent only. A later edit, removal,
        rename away, type or mode change counts even when the final bytes match.
        """
        previous, added = None, None
        for commit in reversed(self.chain):
            current = self.entry(commit, path)
            if current != previous:
                if added is not None or previous is not None or current[0] not in REGULAR_MODES:
                    raise AuthorityError("A published record was not added exactly once")
                added = commit
            previous = current
        if added is None:
            raise AuthorityError("A published record is absent from main")
        return added


def tagged_revision(git, history):
    """Resolve the fixed v0.3 tag to its object and commit, which main must contain."""
    tag_object = git.reference(TAG_REF)
    kind, payload = git.object(tag_object)
    revision = tag_object
    if kind == "tag":
        lines = payload.split(b"\n\n", 1)[0].split(b"\n")
        target = lines[0].partition(b" ")
        if target[0] != b"object" or lines[1:2] != [b"type commit"]:
            raise AuthorityError("The tag does not name a commit")
        revision = target[2].decode("ascii", "replace")
    elif kind != "commit":
        raise AuthorityError("The tag does not name a commit")
    if not _is(COMMIT, revision) or not history.reaches(history.pin, revision):
        raise AuthorityError("The tagged commit is absent from pinned main history")
    return tag_object, revision


def authenticate_expectation(history, revision, path, raw, bound_sha256):
    """Require the checkout's expectation to equal the tag blob and the approved digest."""
    if history.blob(revision, path) != raw or _sha256(raw) != bound_sha256:
        raise AuthorityError("The tagged expectation differs from its approved bytes")


# Identity and the three authorizations.


def checked_identity(identity):
    """Validate the exact common identity shape and types."""
    _exact(identity, ("revision", "tag_object", "build", "profiles", "registrations"), "Identity")
    build = _exact(
        identity["build"], ("commit", "dirty", "result_class", "wheel_sha256"), "Identity build"
    )
    if (
        not _is(COMMIT, identity["revision"])
        or not _is(COMMIT, identity["tag_object"])
        or build["commit"] != identity["revision"]
        or build["dirty"] is not False
        or build["result_class"] != "formal"
        or not _is(DIGEST, build["wheel_sha256"])
    ):
        raise AuthorityError("Identity: expected the formal build of the tagged revision")
    if identity["profiles"] != PROFILES:
        raise AuthorityError("Identity: profiles differ from the approved pair")
    registrations = _exact(identity["registrations"], REGISTRATION_PATHS, "Identity registrations")
    for name, path in REGISTRATION_PATHS.items():
        record = _exact(registrations[name], ("commit", "path", "sha256"), "Registration")
        if (
            not _is(COMMIT, record["commit"])
            or record["path"] != path
            or not _is(DIGEST, record["sha256"])
        ):
            raise AuthorityError("Registration: expected a commit, the fixed path and a SHA-256")
    return identity


def verify_identity(history, identity, tag_object, revision):
    """Check an identity against the tag, the pinned registrations and the tagged profiles."""
    checked_identity(identity)
    if identity["revision"] != revision or identity["tag_object"] != tag_object:
        raise AuthorityError("Identity: differs from the published tag")
    for name, path in REGISTRATION_PATHS.items():
        record = identity["registrations"][name]
        if REGISTRATIONS[name] is None or record != REGISTRATIONS[name]:
            raise AuthorityError("Identity: a registration is not the approved one")
        if history.introduction(path) != record["commit"]:
            raise AuthorityError("Identity: a registration was not added once at its pin")
        tagged = history.blob(revision, path)
        if tagged != history.blob(record["commit"], path) or _sha256(tagged) != record["sha256"]:
            raise AuthorityError("Identity: a tagged registration differs from its pin")
    for profile in PROFILES.values():
        if _sha256(history.blob(revision, profile["path"])) != profile["sha256"]:
            raise AuthorityError("Identity: a tagged profile differs from its approved bytes")


IDENTITY_KEYS = ("revision", "tag_object", "build", "profiles", "registrations")
APPROVAL_KEYS = {
    "matrix": (
        "output_names",
        "historical_inputs_sha256",
        "fit_code_sha256",
        "comparison_code_sha256",
        "environment_expectation",
        "build_receipt",
        "deployment_sha256",
    ),
    "fit": (
        "output_names",
        "matrix_run",
        "matrix",
        "row_inventory",
        "stage1_receipt",
        "deployment_sha256",
    ),
    "prediction": (
        "outputs",
        "release_sha256",
        "score_approval_sha256",
        "fit_run",
        "fits",
        "stage2_receipt",
        "toolchain_expectation_sha256",
        "deployments",
    ),
}


def index_name(stage):
    return f"v03-{stage}-run.json"


def output_names(stage):
    """The sorted fixed JSON names and completion index that a stage is authorized to write."""
    return sorted((*STAGE_OUTPUTS[stage], index_name(stage)))


def _code_map(value, label):
    if (
        type(value) is not dict
        or not value
        or any(type(k) is not str or not k or not _is(DIGEST, v) for k, v in value.items())
    ):
        raise AuthorityError(f"{label}: expected a map from paths to SHA-256")


def _checked_approval(name, record):
    path, status = APPROVALS[name]
    _exact(record, ("status", "timestamp_utc", *IDENTITY_KEYS, *APPROVAL_KEYS[name]), path)
    if record["status"] != status:
        raise AuthorityError(f"{path}: unexpected status")
    require_stage_timestamp(record["timestamp_utc"], path)
    checked_identity({key: record[key] for key in IDENTITY_KEYS})
    digests = {
        "matrix": ("historical_inputs_sha256", "deployment_sha256"),
        "fit": ("deployment_sha256",),
        "prediction": ("release_sha256", "score_approval_sha256", "toolchain_expectation_sha256"),
    }[name]
    references = {
        "matrix": ("environment_expectation", "build_receipt"),
        "fit": ("matrix_run", "matrix", "row_inventory", "stage1_receipt"),
        "prediction": ("fit_run", "fits", "stage2_receipt"),
    }[name]
    if not all(_is(DIGEST, record[key]) for key in digests):
        raise AuthorityError(f"{path}: expected SHA-256 digests")
    for key in references:
        _ref(record[key], path)
    if name == "matrix":
        _code_map(record["fit_code_sha256"], path)
        _code_map(record["comparison_code_sha256"], path)
    if name == "prediction":
        _exact(record["outputs"], ("forecast", "geometry"), path)
        _exact(record["deployments"], ("forecast", "geometry"), path)
        named = record["outputs"]
        if any(named[stage] != output_names(stage) for stage in ("forecast", "geometry")):
            raise AuthorityError(f"{path}: outputs differ from the fixed stage names")
        if not all(_is(DIGEST, value) for value in record["deployments"].values()):
            raise AuthorityError(f"{path}: expected SHA-256 digests")
    elif record["output_names"] != output_names(name):
        raise AuthorityError(f"{path}: outputs differ from the fixed stage names")
    return record


def read_authorizations(history, tag_object, revision, through):
    """Read the published approvals up to one stage and check their order and identity.

    ``through`` is ``matrix``, ``fit`` or ``prediction``. Each record must be canonical,
    added exactly once on first-parent main in a commit after the tag, and never
    changed. Additions follow the order matrix, fit, prediction, and every record
    carries the same identity. Returns ``{name: (record, AuthorizationRef)}``.
    """
    names = list(APPROVALS)
    if through not in names:
        raise AuthorityError("Unknown authorization")
    result, previous, identity = {}, None, None
    for name in names[: names.index(through) + 1]:
        path, _ = APPROVALS[name]
        added = history.introduction(path)
        raw = history.blob(history.pin, path)
        try:
            record = _checked_approval(name, read_canonical(raw))
        except AuthorityError:
            raise
        except ValueError:
            raise AuthorityError(f"{path}: not canonical JSON") from None
        history.require_before(revision, added, path)
        if previous is not None:
            history.require_before(previous, added, path)
        current = {key: record[key] for key in IDENTITY_KEYS}
        if identity is None:
            verify_identity(history, current, tag_object, revision)
            identity = current
        elif current != identity:
            raise AuthorityError(f"{path}: identity differs from the earlier authorization")
        result[name] = record, {"path": path, "commit": added, "sha256": _sha256(raw)}
        previous = added
    return result


RELEASE = "validation/v03-manifest-release.json"
SCORE_APPROVAL = "validation/v03-score-approval.json"
TOOLCHAIN_EXPECTATION = "validation/v03-prediction-toolchain.json"


def verify_prediction_bindings(history, revision, record):
    """Match the prediction authorization to the published release, score approval and tool pins.

    Only bytes are compared here. The registered readers of those earlier records keep
    their own format and order checks.
    """
    score_approval = history.blob(history.pin, SCORE_APPROVAL)
    if (
        _sha256(history.blob(history.pin, RELEASE)) != record["release_sha256"]
        or _sha256(score_approval) != record["score_approval_sha256"]
        or history.blob(revision, SCORE_APPROVAL) != score_approval
        or _sha256(history.blob(revision, TOOLCHAIN_EXPECTATION))
        != record["toolchain_expectation_sha256"]
    ):
        raise AuthorityError(
            "Prediction authorization differs from the published release or tagged pins"
        )


def stage_deployment_sha256(stage, record):
    """The deployment digest that an authorization binds for one stage."""
    if stage in ("forecast", "geometry"):
        return record["deployments"][stage]
    return record["deployment_sha256"]


# Private deployments and root identities.


def _directory_identity(value, label):
    _exact(value, ("path", "root_id_sha256"), label)
    if not private_path(value["path"]) or not _is(DIGEST, value["root_id_sha256"]):
        raise AuthorityError(f"{label}: expected a canonical path and a SHA-256")
    return value


def _inside(path, parent):
    return path == parent or path.startswith(parent + "/")


def load_deployment(path, stage, expected_sha256, checkout):
    """Read a private deployment after matching its digest to the published authorization.

    The stage-specific object (``runtime``, ``toolchain`` or ``environment``) is returned
    as written. Its owner validates it. No embedded path is used before the digest matches.
    """
    if stage not in STAGES or not _is(DIGEST, expected_sha256):
        raise AuthorityError("Deployment: unknown stage or digest")
    try:
        raw = read_private_file(path)
    except ValueError:
        raise AuthorityError("Deployment: not a regular file at a canonical path") from None
    if _sha256(raw) != expected_sha256:
        raise AuthorityError("Deployment: bytes differ from the authorized digest")
    try:
        record = read_canonical(raw)
    except ValueError:
        raise AuthorityError("Deployment: not canonical JSON") from None
    keys = ["stage", "nonce", "output_root", "checkout", "input_roots", STAGE_PRIVATE_KEY[stage]]
    if stage != "geometry":
        keys.append("private_evidence_root")
    _exact(record, keys, "Deployment")
    if record["stage"] != stage or not _is(NONCE, record["nonce"]):
        raise AuthorityError("Deployment: unexpected stage or nonce")
    if record["checkout"] != checkout or not private_path(checkout):
        raise AuthorityError("Deployment: checkout differs from the running code")
    roots = [_directory_identity(record["output_root"], "Deployment output root")["path"]]
    if stage != "geometry":
        evidence = _directory_identity(record["private_evidence_root"], "Deployment evidence root")
        roots.append(evidence["path"])
    inputs = record["input_roots"]
    if type(inputs) is not dict or inputs.keys() != INPUT_ROLES[stage]:
        raise AuthorityError("Deployment: unexpected input roots")
    for source in inputs.values():
        _exact(source, ("path",), "Deployment input root")
        if not private_path(source["path"]):
            raise AuthorityError("Deployment: an input root is not written canonically")
    # Outputs, evidence and the deployment itself stay outside the checkout and each other.
    if _inside(path, checkout) or any(_inside(root, checkout) for root in roots):
        raise AuthorityError("Deployment: private files and outputs must be outside the checkout")
    if len(roots) == 2 and (_inside(roots[0], roots[1]) or _inside(roots[1], roots[0])):
        raise AuthorityError("Deployment: the evidence root must be outside the public root")
    if any(_inside(path, root) for root in roots[:1]):
        raise AuthorityError("Deployment: the record must be outside the public root")
    return record


def provision_root(path, purpose):
    """Create the identity file of a new output root exclusively. Return its SHA-256."""
    if purpose not in ROOT_PURPOSES:
        raise AuthorityError("Root identity: unexpected purpose")
    nonce = os.urandom(16).hex()
    try:
        directory = open_directory(path)
    except ValueError:
        raise AuthorityError("Root identity: not a canonical real directory") from None
    try:
        raw = canonical_json({"schema": ROOT_SCHEMA, "purpose": purpose, "nonce": nonce})
        create_exclusive(directory, ROOT_ID, raw)
    finally:
        os.close(directory)
    return _sha256(raw)


class Root:
    """An output root held open by descriptor, with its verified identity file."""

    def __init__(self, identity, purpose):
        _directory_identity(identity, "Root identity")
        if purpose not in ROOT_PURPOSES:
            raise AuthorityError("Root identity: unexpected purpose")
        self._identity, self._purpose = identity, purpose
        try:
            self.descriptor = open_directory(identity["path"])
        except ValueError:
            raise AuthorityError("Root identity: not a canonical real directory") from None
        try:
            self._seen = self._observe(self.descriptor)
        except BaseException:
            self.close()
            raise

    def _observe(self, descriptor):
        details = os.fstat(descriptor)
        try:
            raw, file_identity = read_regular(descriptor, ROOT_ID)
            record = read_canonical(raw)
        except ValueError:
            raise AuthorityError("Root identity: missing or not canonical") from None
        if _sha256(raw) != self._identity["root_id_sha256"]:
            raise AuthorityError("Root identity: differs from the approved digest")
        _exact(record, ("schema", "purpose", "nonce"), "Root identity")
        if (
            record["schema"] != ROOT_SCHEMA
            or record["purpose"] != self._purpose
            or not _is(NONCE, record["nonce"])
        ):
            raise AuthorityError("Root identity: unexpected schema, purpose or nonce")
        return (details.st_dev, details.st_ino), file_identity

    def recheck(self):
        """Reopen the approved path and require the same directory and identity file."""
        try:
            again = open_directory(self._identity["path"])
        except ValueError:
            raise AuthorityError("Root identity: the directory was replaced") from None
        try:
            if self._observe(again) != self._seen or self._observe(self.descriptor) != self._seen:
                raise AuthorityError("Root identity: the directory was replaced")
        finally:
            os.close(again)

    def close(self):
        if self.descriptor is not None:
            os.close(self.descriptor)
            self.descriptor = None


def open_root(identity, purpose):
    return Root(identity, purpose)


# Attempt markers and completion indexes.


def marker_name(stage, authorization_sha256):
    if stage not in STAGES or not _is(DIGEST, authorization_sha256):
        raise AuthorityError("Marker: unknown stage or digest")
    return f".v03-{stage}-{authorization_sha256}.started.json"


def reserve_marker(root, stage, identity, deployment_sha256, authorization, forecast_run=None):
    """Create the attempt marker before any real input is read.

    Refuse when any fixed output of this stage, its index or any marker of this stage
    already exists. Another stage's files do not block. Returns the marker ref.
    """
    if stage not in STAGES:
        raise AuthorityError("Marker: unknown stage or digest")
    checked_identity(identity)
    _exact(authorization, ("path", "commit", "sha256"), "Marker authorization")
    if (
        authorization["path"] != APPROVALS[STAGE_APPROVAL[stage]][0]
        or not _is(COMMIT, authorization["commit"])
        or not _is(DIGEST, authorization["sha256"])
        or not _is(DIGEST, deployment_sha256)
    ):
        raise AuthorityError("Marker: unexpected authorization or deployment digest")
    if (stage == "geometry") != (forecast_run is not None):
        raise AuthorityError("Marker: only geometry binds the forecast index")
    pattern = re.compile(rf"\.v03-{stage}-[0-9a-f]{{64}}\.started\.json")
    names = set(os.listdir(root.descriptor))
    if names & set(output_names(stage)) or any(pattern.fullmatch(name) for name in names):
        raise FileExistsError("This stage already has a marker or outputs")
    if stage == "forecast" and "ir" in names:
        raise FileExistsError("This stage already has a marker or outputs")
    record = {
        "status": "started",
        "stage": stage,
        "timestamp_utc": utc_now(),
        "identity": identity,
        "deployment_sha256": deployment_sha256,
        "authorization": authorization,
    }
    if stage == "geometry":
        record["forecast_run"] = _ref(forecast_run, "Marker forecast index")
    name = marker_name(stage, authorization["sha256"])
    raw = canonical_json(record)
    root.recheck()
    create_exclusive(root.descriptor, name, raw)
    return {"path": name, "sha256": _sha256(raw)}


def _artifacts(root, names):
    references = []
    for name in sorted(names):
        try:
            raw, _ = read_regular(root.descriptor, name)
        except ValueError:
            raise AuthorityError("Index: a stage output is missing") from None
        references.append({"path": name, "sha256": _sha256(raw)})
    return references


def publish_index(root, stage, marker):
    """Publish the completion index last, after every fixed output of the stage is synced.

    The index repeats the marker's identity, authorization and deployment digest and
    lists the marker and the fixed outputs by name and SHA-256. Returns the index ref.
    """
    _ref(marker, "Index marker")
    try:
        started = read_canonical(read_regular(root.descriptor, marker["path"])[0])
    except ValueError:
        raise AuthorityError("Index: the attempt marker is missing") from None
    keys = ["status", "stage", "timestamp_utc", "identity", "deployment_sha256", "authorization"]
    if stage == "geometry":
        keys.append("forecast_run")
    _exact(started, keys, "Marker")
    _exact(started["authorization"], ("path", "commit", "sha256"), "Marker authorization")
    if started["stage"] != stage or marker["path"] != marker_name(
        stage, started["authorization"]["sha256"]
    ):
        raise AuthorityError("Index: the attempt marker belongs to another attempt")
    record = {
        "status": "complete",
        "stage": stage,
        "timestamp_utc": utc_now(),
        "identity": started["identity"],
        "authorization": started["authorization"],
        "deployment_sha256": started["deployment_sha256"],
        "artifacts": _artifacts(root, (marker["path"], *STAGE_OUTPUTS[stage])),
    }
    if next(row for row in record["artifacts"] if row["path"] == marker["path"]) != marker:
        raise AuthorityError("Index: the attempt marker changed")
    raw = canonical_json(record)
    root.recheck()
    publish_exclusive(root.descriptor, index_name(stage), raw)
    return {"path": index_name(stage), "sha256": _sha256(raw)}


def read_index(root, stage, expected_sha256=None):
    """Read a complete stage: the index, its marker and every listed output by digest.

    Returns ``(index, marker, ref)``. Without the index a run is incomplete and
    nothing in the root is a result.
    """
    try:
        raw, _ = read_regular(root.descriptor, index_name(stage))
        index = read_canonical(raw)
    except ValueError:
        raise AuthorityError("Index: missing or not canonical") from None
    if expected_sha256 is not None and _sha256(raw) != expected_sha256:
        raise AuthorityError("Index: bytes differ from the bound digest")
    _exact(
        index,
        (
            "status",
            "stage",
            "timestamp_utc",
            "identity",
            "authorization",
            "deployment_sha256",
            "artifacts",
        ),
        "Index",
    )
    if index["status"] != "complete" or index["stage"] != stage:
        raise AuthorityError("Index: unexpected status or stage")
    require_stage_timestamp(index["timestamp_utc"], "Index")
    checked_identity(index["identity"])
    authorization = _exact(index["authorization"], ("path", "commit", "sha256"), "Index")
    if (
        authorization["path"] != APPROVALS[STAGE_APPROVAL[stage]][0]
        or not _is(COMMIT, authorization["commit"])
        or not _is(DIGEST, authorization["sha256"])
        or not _is(DIGEST, index["deployment_sha256"])
    ):
        raise AuthorityError("Index: unexpected authorization or deployment digest")
    marker = marker_name(stage, authorization["sha256"])
    names = sorted((marker, *STAGE_OUTPUTS[stage]))
    if type(index["artifacts"]) is not list or index["artifacts"] != _artifacts(root, names):
        raise AuthorityError("Index: listed outputs differ from the files in the root")
    try:
        started = read_canonical(read_regular(root.descriptor, marker)[0])
    except ValueError:
        raise AuthorityError("Index: the attempt marker is not canonical") from None
    keys = ["status", "stage", "timestamp_utc", "identity", "deployment_sha256", "authorization"]
    if stage == "geometry":
        keys.append("forecast_run")
    _exact(started, keys, "Marker")
    if (
        started["status"] != "started"
        or started["stage"] != stage
        or any(
            started[key] != index[key] for key in ("identity", "deployment_sha256", "authorization")
        )
    ):
        raise AuthorityError("Index: the attempt marker differs from the index")
    require_stage_timestamp(started["timestamp_utc"], "Marker")
    return index, started, {"path": index_name(stage), "sha256": _sha256(raw)}


def require_bound_run(index, authorization, deployment_sha256, identity):
    """Require a verified index to belong to one authorization, deployment and identity."""
    if (
        index["authorization"] != authorization
        or index["deployment_sha256"] != deployment_sha256
        or index["identity"] != identity
    ):
        raise AuthorityError("Index: bound to another authorization, deployment or identity")


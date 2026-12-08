"""Durable revision pins for Hub components and op collections, one record per repository and pin set.

The trust posture tells users to pin a revision "so trusted code cannot change under you". A revision-pinned pull
writes the pin here, and resolution (components) and discovery (op collections) read it BEFORE any ref, so a republish
cannot change what a pinned environment executes.

**A pin belongs to the environment that recorded it, not to the cache.** The caches default to one directory per user,
so a pin stored once per cache was moved for every environment on the host by any one of them: a job that pinned
revision A executed B after another environment pinned B. Records are therefore grouped by PIN SET: the environment's
own (``sys.prefix``), or the one :data:`IT_HUB_PIN_SET_ENV_VAR` names, for environments that should share pins (the
hosts of one cluster job) or jobs of one environment that should not.

Records live in an interpretune-owned sidecar directory beside the HF-layout cache (``<cache>_pins/<pin set>/``) rather
than inside it:

- A ``refs/it-pinned`` marker inside the HF cache layout parses for free via ``scan_cache_dir``, but the moment its
  snapshot is evicted the orphaned ref makes the scanner drop the ENTIRE repo as corrupted ("Reference(s) refer to
  missing commit hashes", measured against huggingface_hub 1.28.0), and huggingface_hub's own GC deletes ref files.
- A stray file or directory at the scanned cache ROOT survives scanning but pollutes every scan with a per-entry
  warning.

The sidecar follows any cache override automatically and is invisible to the HF scanner. One JSON file per repo,
written atomically, so concurrent pins of different repos cannot clobber each other.

Pin SEMANTICS (enforced by the consumers, recorded here):

- A pin binds strictly: a pinned-but-evicted revision is refused, never silently substituted with ``main``.
- ``revision=None`` and ``revision="main"`` are not pins: both mean "the moving default", and
  freezing a user who explicitly asked for ``main`` would be the opposite surprise.
- A pin names the RESOLVED commit, not the requested spec: pinning a tag or branch freezes what
  it pointed at when trust was granted, which is what "audited once" means. The requested spec is
  kept alongside for reporting.
- A pin recorded for the whole cache, before pins had sets, is the default of every set with no record of its own. It
  is only read: pinning or releasing a repo writes to the current set.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

_PINS_DIR_SUFFIX = "_pins"

#: Names the pin set to use in place of the environment's own.
IT_HUB_PIN_SET_ENV_VAR = "IT_HUB_PIN_SET"


class PinError(ValueError):
    """A pin record is malformed or a pin operation received an invalid argument."""


def pin_set() -> str:
    """The pin set this process reads and writes: ``IT_HUB_PIN_SET``, else one derived from the environment."""
    named = os.environ.get(IT_HUB_PIN_SET_ENV_VAR)
    if not named:
        return f"env-{hashlib.sha256(os.path.realpath(sys.prefix).encode()).hexdigest()[:12]}"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", named):
        raise PinError(
            f"{IT_HUB_PIN_SET_ENV_VAR}={named!r} is not a pin set name: use letters, digits, `.`, `_` and `-`, "
            "starting with a letter or digit."
        )
    return named


def pins_dir(cache_root: Path | str) -> Path:
    """The sidecar directory holding the pin records of one Hub cache."""
    root = Path(cache_root)
    return root.parent / f"{root.name}{_PINS_DIR_SUFFIX}"


def _record_name(repo_id: str) -> str:
    user, _, repo = repo_id.partition("/")
    if not user or not repo or "/" in repo:
        raise PinError(f"expected a `user/repo` repo id, got {repo_id!r}")
    # mirror the HF cache dir naming so a pin record is greppable next to the repo it governs
    return f"models--{user}--{repo}.json"


def _write_record(repo_id: str, cache_root: Path | str, commit: str | None, requested_revision: str | None) -> Path:
    path = pins_dir(cache_root) / pin_set() / _record_name(repo_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "repo_id": repo_id,
        "commit": commit,  # None: released, which a set needs to say when the cache has a default pin
        "requested_revision": requested_revision,
        "pinned_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": sys.prefix,
    }
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def _read_record(path: Path) -> dict | None:
    """One record file, or ``None`` when it is absent or malformed.

    A malformed record warns rather than raising: discovery consults pins on every load, and a corrupted sidecar file
    must not deny a session its ops.
    """
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError:
        return None
    try:
        record = json.loads(raw)
        if not isinstance(record, dict) or not record.get("repo_id") or "commit" not in record:
            raise ValueError("pin record is not a dict with a `repo_id` and a `commit`")
    except ValueError as err:
        from interpretune.utils.logging import rank_zero_warn

        rank_zero_warn(
            f"Ignoring malformed pin record {path}: {err}. The repo behaves as unpinned until re-pinned (pull with "
            "an explicit revision) or the file is removed."
        )
        return None
    return record


def _default_record(repo_id: str, cache_root: Path | str, default_ref: str | None) -> dict | None:
    """The cache-wide pin an earlier interpretune recorded: a sidecar file, or a ref inside the repo's cache layout."""
    record = _read_record(pins_dir(cache_root) / _record_name(repo_id))
    if record is None and default_ref is not None:
        ref = Path(cache_root) / f"models--{repo_id.replace('/', '--')}" / "refs" / default_ref
        commit = ref.read_text(encoding="utf-8").strip() if ref.is_file() else ""
        record = {"repo_id": repo_id, "commit": commit, "requested_revision": commit} if commit else None
    return record if record is not None and record["commit"] else None


def record_pin(
    repo_id: str, commit: str, requested_revision: str, cache_root: Path | str, *, default_ref: str | None = None
) -> Path:
    """Pin one repo in the current pin set; returns the record path.

    Called by revision-pinned pulls with the commit the manifest resolved to. Overwriting IS the update verb: re-pulling
    at a new revision moves the pin to it, with a warning naming both commits, since another job of the same set may be
    running on the old one.
    """
    if not commit:
        raise PinError(f"refusing to record an empty commit for {repo_id!r}")
    previous = read_pin(repo_id, cache_root, default_ref=default_ref)
    path = _write_record(repo_id, cache_root, commit, requested_revision)
    if previous is not None and previous["commit"] != commit:
        from interpretune.utils.logging import rank_zero_warn

        rank_zero_warn(
            f"The pin of {repo_id!r} in pin set {pin_set()!r} moved from {previous['commit'][:12]} to {commit[:12]}: "
            f"every later load in this set resolves the new revision. Set {IT_HUB_PIN_SET_ENV_VAR} to keep a job's "
            "pins apart from this environment's."
        )
    return path


def read_pin(repo_id: str, cache_root: Path | str, *, default_ref: str | None = None) -> dict | None:
    """The pin record governing one repo in the current pin set, or ``None`` when the repo is unpinned."""
    record = _read_record(pins_dir(cache_root) / pin_set() / _record_name(repo_id))
    if record is None:
        return _default_record(repo_id, cache_root, default_ref)
    return record if record["commit"] else None


def clear_pin(repo_id: str, cache_root: Path | str, *, default_ref: str | None = None) -> bool:
    """Release one repo's pin in the current pin set; ``True`` when the repo was pinned.

    Other sets keep theirs. A cache-wide default is left for the sets that still read it, and this one records that it
    released the repo.
    """
    pinned = read_pin(repo_id, cache_root, default_ref=default_ref) is not None
    if _default_record(repo_id, cache_root, default_ref) is not None:
        _write_record(repo_id, cache_root, None, None)
    else:
        (pins_dir(cache_root) / pin_set() / _record_name(repo_id)).unlink(missing_ok=True)
    return pinned


def list_pins(cache_root: Path | str) -> dict[str, dict]:
    """Every pin record governing the current pin set, keyed by repo id.

    Includes pins whose repo is no longer cached at all: an inert record, flagged by the caller
    (``it.hub.op_pins`` annotates cached-ness) rather than silently dropped here.
    """
    directory = pins_dir(cache_root)
    pins: dict[str, dict] = {}
    for folder in (directory, directory / pin_set()):  # the cache-wide defaults, then this set's own records
        for path in sorted(folder.glob("models--*.json")):
            record = _read_record(path)
            if record is not None:
                pins[record["repo_id"]] = record
    return {repo_id: record for repo_id, record in pins.items() if record["commit"]}


__all__ = [
    "IT_HUB_PIN_SET_ENV_VAR",
    "PinError",
    "clear_pin",
    "list_pins",
    "pin_set",
    "pins_dir",
    "read_pin",
    "record_pin",
]

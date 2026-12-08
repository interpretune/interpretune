"""Manifest-first fetch of interpretune component repos.

The standard resolution path fetches ``it_component.yaml`` (a few KB), reads its ``configs:`` index, then
fetches only the requested configuration file — pinning every follow-up fetch to the commit the manifest came
from, so a repo updated mid-resolution cannot hand back files from two different revisions. This also makes
``countDownloads: path:"it_component.yaml"`` correct by construction: every resolution starts at the manifest.

No function here is called implicitly by registry lookups — local resolution never touches the network; Hub
components are fetched only by these explicit calls.
"""

from __future__ import annotations

from dataclasses import dataclass

from pathlib import Path

import yaml
from huggingface_hub import hf_hub_download

from interpretune.hub.cache import (
    IT_COMPONENTS_HUB_CACHE,
    IT_COMPONENTS_HUB_CACHE_SETTING,
    ensure_writable_cache_root,
)
from interpretune.hub.manifest import (
    IT_COMPONENT_MANIFEST,
    ComponentManifestError,
    check_config_key_parity,
    check_experiment_key_parity,
    validate_component_manifest,
)
from interpretune.hub.pins import clear_pin, read_pin, record_pin


# The predicate lives in `interpretune.utils.requirements`, NOT here: it is shared by the hub and bundled
# paths, and a predicate shared by both cannot sit inside one of them. The bundled registration pass
# imports only the standard library, so reaching into the hub subsystem to answer "is this available here"
# would invert the layering. (Layering, not import cost -- huggingface_hub and yaml are already resident
# after `import interpretune`, via transformers and jsonargparse.)
from interpretune.utils.requirements import (
    UnmetRequirement as UnmetRequirement,
    installed_version as _installed_version,
    requirement_status as requirement_status,
)


# version telemetry for hf_hub_download (design §8); interpretune may be running from a raw checkout
_TELEMETRY = {"library_name": "interpretune", "library_version": _installed_version("interpretune")}


def _download_root(cache_dir: Path | str | None) -> str:
    """The components cache a download writes into: a caller's ``cache_dir`` as given, the default proven writable."""
    if cache_dir:
        return str(cache_dir)
    return str(ensure_writable_cache_root(IT_COMPONENTS_HUB_CACHE, IT_COMPONENTS_HUB_CACHE_SETTING))


class ComponentRequirementError(ImportError):
    """The current environment cannot satisfy a component manifest's ``requires:`` block."""


def enforce_component_requires(manifest: dict, source: str = "<component>") -> None:
    """Enforce a manifest's ``requires:`` block against the current environment (fail informatively).

    Three failure modes, each with its own message: an unsatisfied ``interpretune`` version specifier,
    an adapter name this interpretune does not know (usually means a newer interpretune is required —
    NOT that every listed adapter's backend must be importable, since configs compose subsets), and a
    ``pip`` requirement that is not installed / does not satisfy its specifier.

    Disposition only — :func:`requirement_status` evaluates, and raising ``unmet[0]`` preserves this
    function's pre-split behaviour exactly.
    """
    if unmet := requirement_status(manifest.get("requires") or {}, source):
        raise ComponentRequirementError(unmet[0].message)


def _snapshot_revision(downloaded_path: Path) -> str:
    """Extract the resolved commit hash from an hf-cache download path (``.../snapshots/<commit>/...``)."""
    parts = Path(downloaded_path).parts
    return parts[parts.index("snapshots") + 1]


#: Revisions written by :func:`local_publish` carry this prefix; Hub commits are bare hex.
LOCAL_REVISION_PREFIX = "local"


def is_local_revision(revision: str | None) -> bool:
    """Whether a cached revision came from the local-publish bridge rather than the Hub."""
    return bool(revision) and str(revision).startswith(LOCAL_REVISION_PREFIX)


def describe_revision(revision: str | None) -> str:
    """A cached revision as a reader should see it: ``local publish 2931c895...`` or ``f13f4770...``.

    A local-publish pseudo-revision is 40 characters and sha-shaped, so printed bare it reads as a commit; the
    prefix does its job only for a reader who knows to look for it. Every place a revision is rendered for a
    person goes through this, so the origin travels with the identifier.
    """
    if revision is None:
        return "none"
    short = revision[:12]
    return f"local publish {short[len(LOCAL_REVISION_PREFIX) :] or short}" if is_local_revision(revision) else short


class HubUnreachableError(LookupError):
    """The Hub answered 404 for a repo: absent, OR not visible to the token in use.

    HF returns 404 rather than 403 for a private repo a token cannot see, and ``whoami`` naming the repo's owner
    is not evidence either way (a token scoped to a subset of the owner's repos still answers ``whoami`` with the
    owner). So "404 while authenticated as the owner" reads as conclusive absence and is not. The message says
    both readings, because acting on the wrong one once republished a live component as though into a fresh repo.
    """


def _explain_404(repo_id: str, exc: BaseException | None = None) -> HubUnreachableError:
    return HubUnreachableError(
        f"The Hub returned 404 for {repo_id!r}: the repo is absent, OR it is private and not visible to the token "
        "in use. HF answers 404 (not 403) for a private repo a token cannot see, and `whoami` naming the owner does "
        "not distinguish the two. Check the token's repo scope before treating this as absence; a cached snapshot "
        "of this repo, if any, is not evidence of Hub presence either (interpretune.hub.hub_presence)."
    )


def pull_component_manifest(
    repo_id: str,
    revision: str | None = None,
    cache_dir: Path | None = None,
    token: str | None = None,
    *,
    pin: bool = True,
) -> tuple[dict, str]:
    """Fetch and validate a component repo's manifest; returns ``(manifest, resolved_commit)``.

    A ``revision`` other than ``main`` is recorded as this environment's pin, unless ``pin`` is False: the follow-up
    fetches of a pull name the commit the first one resolved to, which the caller did not ask to pin.

    A 404 is re-raised as :class:`HubUnreachableError`, whose message carries both readings (absent, or not
    visible to this token), since the bare error reads as conclusive absence and is not.
    """
    from huggingface_hub.errors import RepositoryNotFoundError

    try:
        path = hf_hub_download(
            repo_id,
            IT_COMPONENT_MANIFEST,
            revision=revision,
            cache_dir=_download_root(cache_dir),
            token=token,
            **_TELEMETRY,
        )
    except RepositoryNotFoundError as exc:
        raise _explain_404(repo_id, exc) from exc
    manifest = validate_component_manifest(
        yaml.safe_load(Path(path).read_text(encoding="utf-8")), source=f"{repo_id}@{revision}"
    )
    commit = _snapshot_revision(Path(path))
    _resolved_in_process.pop(_process_key(repo_id, cache_dir), None)  # a pull is this process asking for a revision
    if revision and revision != "main":
        if not pin:
            return manifest, commit
        # A pinned fetch writes a complete snapshot that nothing could address: hf_hub_download writes
        # `refs/main` only for an unpinned fetch, and resolution read nothing else, so following the trust
        # posture's own advice (pin a revision) on a clean machine produced a component the loader reported as
        # never cached while the snapshot sat beside the message. The pin is recorded where resolution looks.
        record_component_pin(repo_id, commit, requested_revision=revision, cache_dir=cache_dir)
    elif (pinned := read_component_pin(repo_id, cache_dir)) and pinned != commit:
        from interpretune.utils.logging import rank_zero_warn

        rank_zero_warn(
            f"{repo_id!r} resolved `main` to {commit[:12]}, but this environment pins it to {pinned[:12]} and "
            f"loads keep resolving the pin. Move the pin with interpretune.hub.pull({repo_id!r}, "
            f"revision={commit!r}) or release it with interpretune.hub.unpin({repo_id!r})."
        )
    return manifest, commit


def pull_component_config(
    repo_id: str, key: str, revision: str | None = None, cache_dir: Path | None = None, token: str | None = None
) -> tuple[str, dict]:
    """Manifest-first fetch of ONE configuration by key; returns ``(canonical_key, config_body)``.

    The configuration fetch is pinned to the commit the manifest resolved to, and the loader parity-check (filename ==
    manifest key == derived-from-fields) runs on the fetched file before it is returned.
    """
    manifest, commit = pull_component_manifest(repo_id, revision=revision, cache_dir=cache_dir, token=token)
    enforce_component_requires(manifest, source=f"{repo_id}@{commit[:12]}")
    if "module" not in (manifest.get("kinds") or []):
        raise KeyError(
            f"{repo_id} carries kinds {manifest.get('kinds')}, not `module`: a module-configuration "
            "request cannot resolve against an experiment, promptconfigs, or ops component. "
            f"(manifest revision {commit[:12]})"
        )
    configs = (manifest.get("module") or {}).get("configs") or {}
    if key not in configs:
        raise KeyError(
            f"{repo_id} declares no configuration {key!r}. Available: {sorted(configs)} "
            f"(manifest revision {commit[:12]})"
        )
    cfg_path = Path(
        hf_hub_download(
            repo_id,
            configs[key],
            revision=commit,  # pinned: partial materialization stays single-revision coherent
            cache_dir=_download_root(cache_dir),
            token=token,
            **_TELEMETRY,
        )
    )
    body = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    return check_config_key_parity(cfg_path, body, expected_key=key), body


def pull_experiment_config(
    repo_id: str,
    key: str,
    revision: str | None = None,
    cache_dir: Path | None = None,
    token: str | None = None,
    *,
    pin: bool = True,
) -> tuple[str, dict]:
    """Manifest-first fetch of ONE experiment definition by key; returns ``(canonical_key, config_body)``.

    The experiment parity-check (filename == manifest key == the config's own ``EXPERIMENT_NAME``)
    runs on the fetched file before it is returned, the same derived-from-fields discipline as the
    module kind. A request against a component whose kinds carry no `experiment` names what it found
    rather than guessing. ``pin`` is as for :func:`pull_component_manifest`.
    """
    manifest, commit = pull_component_manifest(repo_id, revision=revision, cache_dir=cache_dir, token=token, pin=pin)
    enforce_component_requires(manifest, source=f"{repo_id}@{commit[:12]}")
    if "experiment" not in (manifest.get("kinds") or []):
        raise KeyError(
            f"{repo_id} carries kinds {manifest.get('kinds')}, not `experiment`: an experiment "
            "definition cannot resolve against a module, promptconfigs, or ops component. "
            f"(manifest revision {commit[:12]})"
        )
    entries = manifest.get("experiments") or {}
    if key not in entries:
        raise KeyError(
            f"{repo_id} declares no experiment {key!r}. Available: {sorted(entries)} (manifest revision {commit[:12]})"
        )
    cfg_path = Path(
        hf_hub_download(
            repo_id,
            entries[key]["config"],
            revision=commit,  # pinned: partial materialization stays single-revision coherent
            cache_dir=_download_root(cache_dir),
            token=token,
            **_TELEMETRY,
        )
    )
    body = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    return check_experiment_key_parity(cfg_path, body, expected_key=key), body


def declared_component_payloads(manifest: dict) -> list[str]:
    """The repo-relative files a cached component needs beyond its manifest for its NON-configuration kinds.

    ``pull_component_config`` fetches one configuration by key and op collections have their own cache and
    verb, so those are not listed. What IS listed is every payload a cache-only loader reads whole: the
    adapters entrypoint (``load_hub_adapter``), the promptconfigs entrypoint (``import_cached_entrypoint``),
    the module and datamodule entrypoints (snapshot class resolution), the datamodule standalone configs
    (``resolve_datamodule_config``), the hookmaps documents (``load_hub_hookmaps``) and the helper modules
    (``load_helpers``). A manifest-only pull of such a component used to leave a snapshot those loaders could
    not complete, with an error blaming a partial download.
    """
    rels: list[str] = []
    for section in ("adapters", "promptconfigs"):
        entrypoint = (manifest.get(section) or {}).get("entrypoint")
        if entrypoint and entrypoint not in rels:
            rels.append(entrypoint)
    module_section = manifest.get("module") or {}
    if module_section.get("entrypoint") and module_section["entrypoint"] not in rels:
        rels.append(module_section["entrypoint"])
    for entry in (manifest.get("datamodules") or {}).values():
        if not isinstance(entry, dict):
            continue
        if entry.get("entrypoint") and entry["entrypoint"] not in rels:
            rels.append(entry["entrypoint"])
        if entry.get("config") and entry["config"] not in rels:
            rels.append(entry["config"])
    for rel in (manifest.get("hookmaps") or {}).get("files") or []:
        if rel not in rels:
            rels.append(rel)
    for rel in ((manifest.get("helpers") or {}).get("modules") or {}).values():
        if rel not in rels:
            rels.append(rel)
    return rels


def pull_component_payloads(
    repo_id: str, manifest: dict, commit: str, cache_dir: Path | None = None, token: str | None = None
) -> list[Path]:
    """Materialize a validated manifest's declared payloads into the same snapshot, pinned to ``commit``."""
    paths = []
    for rel in declared_component_payloads(manifest):
        paths.append(
            Path(
                hf_hub_download(
                    repo_id,
                    rel,
                    revision=commit,  # pinned: the snapshot stays single-revision coherent
                    cache_dir=_download_root(cache_dir),
                    token=token,
                    **_TELEMETRY,
                )
            )
        )
    return paths


def pull_component_extra_files(
    repo_id: str, manifest: dict, commit: str, cache_dir: Path | None = None, token: str | None = None
) -> list[Path]:
    """Materialize a manifest's declared ``extra_files`` (files or directories) into the snapshot, pinned to
    ``commit``.

    These are files a component ships for its users rather than for a loader (a fine-tuning schedule, a CLI run
    configuration), which configurations and runs reference as ``hub://<repo_id>/<path>``.
    """
    rels = [str(rel).rstrip("/") for rel in manifest.get("extra_files") or []]
    if not rels:
        return []
    from huggingface_hub import snapshot_download

    snapshot = Path(
        snapshot_download(
            repo_id,
            revision=commit,  # pinned: the snapshot stays single-revision coherent
            allow_patterns=[p for rel in rels for p in (rel, f"{rel}/**")],
            cache_dir=_download_root(cache_dir),
            token=token,
            **_TELEMETRY,
        )
    )
    return [snapshot / rel for rel in rels if (snapshot / rel).exists()]


#: The scheme of a reference to a file inside a cached component: ``hub://<org>/<repo>[@<revision>]/<path>``.
HUB_FILE_SCHEME = "hub://"


def parse_hub_file_ref(ref: str) -> tuple[str, str | None, str]:
    """Split ``hub://<org>/<repo>[@<revision>]/<path>`` into ``(repo_id, revision, path)``."""
    if not ref.startswith(HUB_FILE_SCHEME):
        raise ValueError(f"{ref!r} is not a {HUB_FILE_SCHEME}<org>/<repo>[@<revision>]/<path> reference.")
    parts = ref[len(HUB_FILE_SCHEME) :].split("/", 2)
    if len(parts) != 3 or not all(parts):
        raise ValueError(f"{ref!r} is not a {HUB_FILE_SCHEME}<org>/<repo>[@<revision>]/<path> reference.")
    org, repo, rel = parts
    repo, _, revision = repo.partition("@")
    return f"{org}/{repo}", revision or None, rel


def resolve_component_file(ref: str, cache_dir: Path | None = None) -> Path:
    """CACHE-ONLY resolution of a ``hub://`` reference to the cached snapshot's file; never touches the network.

    The revision is the reference's own, else the component's recorded pin, else ``refs/main``, as for a configuration.
    A path that leaves the snapshot is refused.
    """
    import os

    repo_id, revision, rel = parse_hub_file_ref(ref)
    _, snapshot, _ = resolve_component_manifest(repo_id, cache_dir=cache_dir, revision=revision)
    # normalize lexically: a snapshot's files are links into the cache's blobs, so resolving them would leave it
    snapshot = Path(os.path.normpath(snapshot))
    path = Path(os.path.normpath(snapshot / rel))
    if snapshot not in path.parents:
        raise ValueError(f"{ref!r} resolves outside the {repo_id} snapshot; refusing it.")
    if not path.is_file():
        raise ComponentFileNotCachedError(
            f"{repo_id}: {rel!r} is not in the cached snapshot (revision {describe_revision(snapshot.name)}). Loading "
            f"never downloads; fetch the component's files first: interpretune.hub.pull({repo_id!r})"
        )
    return path


def pull_experiment_payloads(
    repo_id: str, manifest: dict, key: str, commit: str, cache_dir: Path | None = None, token: str | None = None
) -> Path:
    """Materialize ONE experiment entry's config, pipeline, and owned files, pinned to ``commit``.

    Returns the snapshot dir: every relative EXTENDS the harness launcher resolves stays inside it,
    which is what makes the revision pin a confinement boundary rather than a label.
    """
    entry = (manifest.get("experiments") or {})[key]
    rels = [entry["config"], entry.get("pipeline"), *(entry.get("files") or [])]
    snapshot: Path | None = None
    for rel in rels:
        if not rel:
            continue
        downloaded = Path(
            hf_hub_download(
                repo_id,
                rel,
                revision=commit,  # pinned: partial materialization stays single-revision coherent
                cache_dir=_download_root(cache_dir),
                token=token,
                **_TELEMETRY,
            )
        )
        # Anchor on the `snapshots/<sha>` segment, not on a part count: counting parts from the
        # leaf returns the `snapshots/` directory itself, which would confine EXTENDS to every
        # cached revision of the repo instead of this one.
        parts = downloaded.parts
        snapshot = Path(*parts[: parts.index("snapshots") + 2])
    assert snapshot is not None
    return snapshot


def register_component_config(
    repo_id: str,
    key: str,
    target_registry=None,
    revision: str | None = None,
    cache_dir: Path | None = None,
    token: str | None = None,
    alias_bare_key: bool = True,
) -> str:
    """Fetch one configuration and register it under its hub-namespaced key ``<org>.<repo>.<key>``.

    Returns the namespaced registry key — always registered, always unambiguous. With ``alias_bare_key``
    (default), the bare canonical key is additionally registered as a collision-aware alias: an existing
    bare-key entry is KEPT (never silently overridden) with a warning pointing at the namespaced form.
    """
    import copy
    from functools import partial

    from interpretune.registry import MODULE_REGISTRY, instantiate_and_register
    from interpretune.utils.logging import rank_zero_warn

    if target_registry is None:
        target_registry = MODULE_REGISTRY
    canonical_key, body = pull_component_config(repo_id, key, revision=revision, cache_dir=cache_dir, token=token)
    namespaced = f"{repo_id.replace('/', '.')}.{canonical_key}"
    register = partial(instantiate_and_register, target_registry=target_registry)
    register(namespaced, copy.deepcopy(body))
    if alias_bare_key:
        if canonical_key in target_registry:
            rank_zero_warn(
                f"Bare key {canonical_key!r} is already registered; keeping the existing entry. "
                f"Use the namespaced key {namespaced!r} to address this component unambiguously."
            )
        else:
            register(canonical_key, copy.deepcopy(body))
    return namespaced


class LocalSnapshotWarning(UserWarning):
    """A local-publish snapshot resolved for a repo whose cache also holds a Hub revision, so the Hub is
    shadowed."""


class ComponentFileNotCachedError(FileNotFoundError):
    """A file the cached manifest declares is not in the cached snapshot.

    Loading is cache-only, and the fetches are deliberately partial: a key-less ``pull`` materializes the manifest and
    the payloads its non-configuration kinds read whole, while a module configuration or an experiment is fetched only
    by key. A snapshot can therefore be complete for one caller and missing exactly the file another needs. Reading the
    missing path raised a bare ``FileNotFoundError`` on an internal cache path, which names neither what was missing
    nor the fetch that supplies it; this error names both.
    """


def _cached_declared_file(snapshot: Path, rel: str, *, repo_id: str, what: str, fetch: str) -> Path:
    """The cached copy of a manifest-declared file, or a refusal naming the fetch that supplies it."""
    path = snapshot / rel
    if not path.is_file():
        raise ComponentFileNotCachedError(
            f"{repo_id}: the cached manifest (revision {describe_revision(snapshot.name)}) declares {what} at {rel!r}, "
            f"but that file is not in the cache. Loading never downloads; fetch it first: {fetch}"
        )
    return path


class LocalSnapshotShadowsHubError(LookupError):
    """``require_hub=True`` and the cached ``refs/main`` is a local-publish snapshot."""


def _hub_snapshots(repo_dir: Path) -> list[str]:
    snapshots = repo_dir / "snapshots"
    if not snapshots.is_dir():
        return []
    return sorted(p.name for p in snapshots.iterdir() if p.is_dir() and not is_local_revision(p.name))


#: The ref that held a component's pin for the whole cache, before pins belonged to an environment
#: (`interpretune.hub.pins`). It is read as the default of an environment with no pin of its own, and never written.
COMPONENT_PIN_REF = "it-pinned"

#: The commit each component first resolved to in this process without a named revision, by cache and repo. A process
#: keeps it when another one moves the ref or the pin underneath it, so a long job runs one snapshot of a component.
_resolved_in_process: dict[tuple[str, str], str] = {}


def _repo_dir(repo_id: str, cache_dir: Path | None) -> Path:
    return Path(cache_dir or IT_COMPONENTS_HUB_CACHE) / f"models--{repo_id.replace('/', '--')}"


def _process_key(repo_id: str, cache_dir: Path | None) -> tuple[str, str]:
    return str(Path(cache_dir or IT_COMPONENTS_HUB_CACHE).absolute()), repo_id


def record_component_pin(repo_id: str, commit: str, *, requested_revision: str, cache_dir: Path | None = None) -> Path:
    """Pin one component repo for this environment; re-pulling at another revision moves the pin."""
    _resolved_in_process.pop(_process_key(repo_id, cache_dir), None)
    root = Path(cache_dir or IT_COMPONENTS_HUB_CACHE)
    return record_pin(repo_id, commit, requested_revision, root, default_ref=COMPONENT_PIN_REF)


def read_component_pin(repo_id: str, cache_dir: Path | None = None) -> str | None:
    """The commit this environment pins a component repo to, or ``None`` when unpinned."""
    pin = read_pin(repo_id, Path(cache_dir or IT_COMPONENTS_HUB_CACHE), default_ref=COMPONENT_PIN_REF)
    return pin["commit"] if pin else None


def clear_component_pin(repo_id: str, cache_dir: Path | None = None) -> bool:
    """Release this environment's pin of a component; returns whether one existed.

    Resolution then reads ``refs/main`` again.
    """
    _resolved_in_process.pop(_process_key(repo_id, cache_dir), None)
    return clear_pin(repo_id, Path(cache_dir or IT_COMPONENTS_HUB_CACHE), default_ref=COMPONENT_PIN_REF)


class ComponentPinEvictedError(KeyError):
    """The revision this environment pins a component to is no longer in the cache."""


def _bound_in_process(repo_id: str, revision: str, cached: list[str], cache_dir: Path | None) -> str:
    """The commit this process runs: the first one it resolved, not the one a ref or pin was since moved to."""
    key = _process_key(repo_id, cache_dir)
    if key not in _resolved_in_process and revision not in cached:
        return revision  # a ref to a snapshot without its manifest: nothing was resolved, so nothing binds
    first = _resolved_in_process.setdefault(key, revision)
    if first == revision:
        return revision
    moved = (
        f"Component {repo_id!r} resolved to {describe_revision(first)} earlier in this process, and another process "
        f"has since moved it to {describe_revision(revision)}"
    )
    switch = f"To switch, call interpretune.hub.pull({repo_id!r}) here, or name a revision."
    if first not in cached:
        raise KeyError(f"{moved}; the earlier snapshot is no longer cached, so this process cannot keep it. {switch}")
    from interpretune.utils.logging import rank_zero_warn

    rank_zero_warn(f"{moved}. This process keeps {describe_revision(first)}. {switch}")
    return first


def cached_component_revisions(repo_id: str, cache_dir: Path | None = None) -> list[str]:
    """Every snapshot of a repo in the cache that carries a manifest, addressed or not."""
    snapshots = _repo_dir(repo_id, cache_dir) / "snapshots"
    if not snapshots.is_dir():
        return []
    return sorted(p.name for p in snapshots.iterdir() if (p / IT_COMPONENT_MANIFEST).is_file())


def resolve_component_manifest(
    repo_id: str, cache_dir: Path | None = None, *, revision: str | None = None, require_hub: bool = False
) -> tuple[dict, Path, str]:
    """CACHE-ONLY manifest read: returns ``(manifest, snapshot_dir, revision)``; never touches the network.

    Reads this environment's pinned revision, else the repo's cached ``refs/main``, from the components cache — whether
    it got there via an explicit hub fetch or the local-publish bridge. A pinned revision that is no longer cached is
    refused, never replaced by ``main``. The first such resolution binds the process: if another process then moves the
    ref or the pin, this one keeps its snapshot and warns, until it pulls, unpins or names a ``revision`` itself.
    Raises with the explicit fetch command when the component is not cached (the no-implicit-network invariant,
    design §3.2).

    A local-publish snapshot and a Hub revision are indistinguishable to a caller at the moment it matters, and
    the local one wins whenever it was written last: a verification of a publish once loaded days-old code that
    way and reported success. So when ``refs/main`` is a local snapshot AND the cache also holds a Hub revision
    of the same repo, the resolution says so (a :class:`LocalSnapshotWarning` naming both), and with
    ``require_hub=True`` it refuses instead, for callers that are verifying what the Hub serves. A repo that
    exists only locally (the in-tree seeds) resolves silently, as before.
    """
    root = Path(cache_dir or IT_COMPONENTS_HUB_CACHE)
    repo_dir = _repo_dir(repo_id, cache_dir)
    cached = cached_component_revisions(repo_id, cache_dir)
    if revision is not None:
        # An explicit revision: the caller knows what it wants; it must be in the cache, and nothing is fetched.
        # A short sha is the natural thing to pin with and `pull` accepts one (the Hub resolves it), so `load`
        # accepts any unambiguous prefix of a cached revision too, as git does; the snapshot directory carries
        # the full sha, and an exact-match comparison rejected the very string a pull had just succeeded with.
        matches = [r for r in cached if r == revision or r.startswith(revision)]
        if len(matches) > 1:
            raise KeyError(
                f"Component {repo_id!r}: revision prefix {revision!r} is ambiguous among cached snapshots "
                f"{matches}; give more characters."
            )
        if not matches:
            raise KeyError(
                f"Component {repo_id!r} has no cached revision matching {revision!r} ({root}); cached: "
                f"{cached or 'none'}. Fetch it explicitly: interpretune.hub.pull({repo_id!r}, "
                f"revision={revision!r}) — local resolution never performs implicit network access."
            )
        revision = matches[0]
    else:
        pinned = read_component_pin(repo_id, cache_dir)
        ref = repo_dir / "refs" / "main"
        if pinned and pinned in cached:
            revision = pinned  # the pin beats `main`: a republish cannot change what a pinned environment loads
        elif pinned:
            raise ComponentPinEvictedError(
                f"Component {repo_id!r} is pinned to revision {pinned[:12]}, which is no longer cached ({root}); "
                "refusing to substitute another revision for a pinned one. Restore it with "
                f"interpretune.hub.pull({repo_id!r}, revision={pinned!r}) or release the pin with "
                f"interpretune.hub.unpin({repo_id!r})."
            )
        elif ref.is_file():
            revision = ref.read_text(encoding="utf-8").strip()
        elif cached:
            # Cached but unaddressable: a snapshot written by something that recorded no ref (a pinned fetch
            # before pins were recorded, or a raw hf_hub_download). Saying "not in the cache" here sent a
            # reader hunting for a download that had succeeded; the message names what is on disk and the
            # two ways to address it.
            raise KeyError(
                f"Component {repo_id!r} is cached ({root}) but no revision is addressed: cached snapshot(s) "
                f"{[r[:12] for r in cached]}, no `refs/main` and no pin. Resolve one explicitly with "
                f"revision={cached[0]!r}, or fetch unpinned once (interpretune.hub.pull({repo_id!r})) to set "
                "`refs/main`; a pinned pull now records its pin, so this state comes from older caches."
            )
        else:
            raise KeyError(
                f"Component {repo_id!r} is not in the local cache ({root}). Fetch it explicitly first: "
                f"interpretune.hub.pull({repo_id!r}) — local resolution never performs implicit network access."
            )
        revision = _bound_in_process(repo_id, revision, cached, cache_dir)
    if is_local_revision(revision):
        hub_revisions = _hub_snapshots(repo_dir)
        if require_hub:
            raise LocalSnapshotShadowsHubError(
                f"{repo_id!r} resolves to the local-publish snapshot {revision[:12]} (cache-only; the Hub was not "
                f"consulted), and require_hub=True. Cached Hub revisions: {[r[:12] for r in hub_revisions] or 'none'}. "
                f"Fetch the Hub revision explicitly: interpretune.hub.pull({repo_id!r})."
            )
        if hub_revisions:
            from interpretune.utils.logging import rank_zero_warn

            rank_zero_warn(
                f"{repo_id!r} resolved to the local-publish snapshot {revision[:12]}, which shadows the cached Hub "
                f"revision(s) {[r[:12] for r in hub_revisions]}; the Hub was not consulted (resolution is cache-only). "
                f"If you meant the published artifact, run interpretune.hub.pull({repo_id!r}) or resolve with "
                "require_hub=True.",
                category=LocalSnapshotWarning,
            )
    snapshot = repo_dir / "snapshots" / revision
    manifest = validate_component_manifest(
        yaml.safe_load((snapshot / IT_COMPONENT_MANIFEST).read_text(encoding="utf-8")), source=f"{repo_id}@cache"
    )
    return manifest, snapshot, revision


def resolve_component_config(
    repo_id: str, key: str, cache_dir: Path | None = None, *, revision: str | None = None, require_hub: bool = False
) -> tuple[str, dict]:
    """CACHE-ONLY resolution of one configuration: never touches the network (design invariant §3.2)."""
    manifest, snapshot, _ = resolve_component_manifest(
        repo_id, cache_dir=cache_dir, revision=revision, require_hub=require_hub
    )
    enforce_component_requires(manifest, source=f"{repo_id}@cache")
    if "module" not in (manifest.get("kinds") or []):
        raise KeyError(
            f"{repo_id} (cached) carries kinds {manifest.get('kinds')}, not `module`: a "
            "module-configuration request cannot resolve against an experiment, promptconfigs, "
            "or ops component."
        )
    configs = (manifest.get("module") or {}).get("configs") or {}
    if key not in configs:
        raise KeyError(f"{repo_id} (cached) declares no configuration {key!r}. Available: {sorted(configs)}")
    cfg_path = _cached_declared_file(
        snapshot,
        configs[key],
        repo_id=repo_id,
        what=f"configuration {key!r}",
        fetch=f"interpretune.hub.pull({repo_id!r}, {key!r})",
    )
    body = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    return check_config_key_parity(cfg_path, body, expected_key=key), body


def resolve_experiment_config(
    repo_id: str, key: str, cache_dir: Path | None = None, *, revision: str | None = None, require_hub: bool = False
) -> tuple[str, dict, Path, dict]:
    """CACHE-ONLY resolution of one experiment definition: never touches the network.

    Returns ``(canonical_key, config_body, snapshot_dir, manifest)``: the snapshot dir scopes the
    snapshot-confined EXTENDS resolution the harness launcher performs on the body.
    """
    manifest, snapshot, _ = resolve_component_manifest(
        repo_id, cache_dir=cache_dir, revision=revision, require_hub=require_hub
    )
    enforce_component_requires(manifest, source=f"{repo_id}@cache")
    if "experiment" not in (manifest.get("kinds") or []):
        raise KeyError(
            f"{repo_id} (cached) carries kinds {manifest.get('kinds')}, not `experiment`: an "
            "experiment definition cannot resolve against a module, promptconfigs, or ops component."
        )
    entries = manifest.get("experiments") or {}
    if key not in entries:
        raise KeyError(f"{repo_id} (cached) declares no experiment {key!r}. Available: {sorted(entries)}")
    cfg_path = _cached_declared_file(
        snapshot,
        entries[key]["config"],
        repo_id=repo_id,
        what=f"experiment {key!r}",
        fetch=f"interpretune.hub.pull_experiment({repo_id!r}, {key!r})",
    )
    body = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    return check_experiment_key_parity(cfg_path, body, expected_key=key), body, snapshot, manifest


def resolve_datamodule_config(
    repo_id: str, name: str, cache_dir: Path | None = None, *, revision: str | None = None
) -> dict:
    """CACHE-ONLY resolution of one datamodule entry's standalone payload.

    Datamodule entries are named by the manifest's ``datamodules`` index rather than by derived
    configuration keys, so there is no key-parity check here -- the name IS the address. The returned
    body is the standalone-consumption payload only: module configurations inline their own
    ``datamodule_cfg`` wholesale and never read this payload (strictly two-path, no merge semantics).
    """
    manifest, snapshot, _ = resolve_component_manifest(repo_id, cache_dir=cache_dir, revision=revision)
    enforce_component_requires(manifest, source=f"{repo_id}@cache")
    entries = manifest.get("datamodules") or {}
    if name not in entries:
        raise KeyError(f"{repo_id} (cached) declares no datamodule {name!r}. Available: {sorted(entries)}")
    cfg_path = _cached_declared_file(
        snapshot,
        entries[name]["config"],
        repo_id=repo_id,
        what=f"datamodule {name!r}",
        fetch=f"interpretune.hub.pull({repo_id!r})",
    )
    body = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(body, dict) or "datamodule_cfg" not in body:
        raise ComponentManifestError(
            f"{repo_id}#{name}: standalone datamodule payload must carry a `datamodule_cfg` mapping."
        )
    if "module_cfg" in body or "registered_cfg" in body:
        raise ComponentManifestError(
            f"{repo_id}#{name}: a standalone datamodule payload must not carry module configuration "
            "(`module_cfg`/`registered_cfg`) -- it is the datamodule-only half of the two-path contract."
        )
    return body


def local_publish(
    component_dir: Path, repo_id: str, entrypoint_src: Path | None = None, cache_dir: Path | None = None
) -> str:
    """The LOCAL-PUBLISH BRIDGE (design v3 §11.2): materialize an in-tree component into the cache.

    Builds the publishable tree exactly as a hub publish would (same builder, same parity checks, card
    included) and installs it into the components cache in HF layout under a content-derived
    pseudo-revision, updating ``refs/main``. CI and dev then resolve seeds from the cache with no
    network — the loader's cache-only invariant holds, the CURRENT tree is what gets tested
    (co-evolution atomicity), and the publish machinery itself is exercised on every run. Idempotent:
    unchanged content maps to the same revision.
    """
    import hashlib
    import shutil
    import tempfile

    from interpretune.hub.cards import generate_component_card
    from interpretune.hub.publish import build_component_tree

    root = Path(cache_dir or IT_COMPONENTS_HUB_CACHE)
    with tempfile.TemporaryDirectory() as tmp:
        build = Path(tmp) / "build"
        manifest = build_component_tree(Path(component_dir), build, entrypoint_src=entrypoint_src)
        generate_component_card(manifest, repo_id, tree=build).save(build / "README.md")
        digest = hashlib.sha256()
        for f in sorted(p for p in build.rglob("*") if p.is_file()):
            digest.update(f.relative_to(build).as_posix().encode())
            digest.update(f.read_bytes())
        revision = f"local{digest.hexdigest()[:35]}"  # 40 chars total: matches sha-shaped revision dirs
        repo_dir = root / f"models--{repo_id.replace('/', '--')}"
        snapshot = repo_dir / "snapshots" / revision
        if not snapshot.exists():
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(build, snapshot)
        (repo_dir / "refs").mkdir(parents=True, exist_ok=True)
        (repo_dir / "refs" / "main").write_text(revision, encoding="utf-8")
    _resolved_in_process.pop(_process_key(repo_id, cache_dir), None)
    return revision


@dataclass(frozen=True)
class HubPresence:
    """The answer to "is this repo (and revision) on the Hub, as seen by this token?", asked EXPLICITLY.

    Resolution never asks it (the cache-only invariant is right and stays), so a cached snapshot of a repo that
    was deleted, renamed, or is merely invisible to the current token keeps loading; this is the verb for a
    caller who wants to know. ``reachable`` is False on a 404, which means absent OR not visible to the token,
    and ``detail`` says so.
    """

    repo_id: str
    reachable: bool
    revision: str | None
    revision_present: bool | None
    detail: str


def hub_presence(repo_id: str, revision: str | None = None, token: str | None = None) -> HubPresence:
    """Ask the Hub whether ``repo_id`` (and ``revision``, when given) is reachable with this token.

    Network.
    """
    from huggingface_hub import HfApi
    from huggingface_hub.errors import RepositoryNotFoundError, RevisionNotFoundError

    if is_local_revision(revision):
        return HubPresence(
            repo_id,
            False,
            revision,
            False,
            f"{describe_revision(revision)} is a local-publish snapshot; it was never on the Hub",
        )
    api = HfApi(token=token)
    try:
        info = api.repo_info(repo_id, revision=revision)
    except RevisionNotFoundError:
        return HubPresence(
            repo_id, True, revision, False, f"repo reachable; revision {describe_revision(revision)} is not on the Hub"
        )
    except RepositoryNotFoundError:
        return HubPresence(repo_id, False, revision, None, str(_explain_404(repo_id, None)))
    return HubPresence(
        repo_id, True, revision, True if revision else None, f"reachable; Hub head {str(getattr(info, 'sha', ''))[:12]}"
    )

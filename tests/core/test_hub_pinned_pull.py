"""A revision-pinned pull into a clean cache must leave a component the loader can address.

hf_hub_download writes `refs/main` only for an unpinned fetch, and resolution read nothing else, so following the
trust posture's own advice (pin a revision) on a clean machine produced a complete snapshot the loader reported as
never cached. A pinned pull now records its pin where resolution looks, resolution prefers the pin over `main`,
an explicit revision addresses any cached snapshot, and the cached-but-unaddressable state is named as such.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from interpretune.hub.components import (
    COMPONENT_PIN_REF,
    ComponentPinEvictedError,
    cached_component_revisions,
    read_component_pin,
    resolve_component_manifest,
)
from interpretune.hub.pins import record_pin

SHA_A = "a" * 40
SHA_B = "b" * 40
REPO = "org/pinned"


def _fake_hub(cache: Path, commits: dict[str, dict], *, main: str | None):
    """A stand-in for hf_hub_download: writes the snapshot for the requested revision, and `refs/main` only
    for an unpinned fetch, exactly as huggingface_hub does."""

    def download(repo_id, filename, revision=None, cache_dir=None, token=None, **_):
        commit = main if revision in (None, "main") else revision
        assert commit in commits, f"fake hub has no revision {commit!r}"
        repo_dir = cache / f"models--{repo_id.replace('/', '--')}"
        snap = repo_dir / "snapshots" / commit
        snap.mkdir(parents=True, exist_ok=True)
        (snap / filename).write_text(yaml.safe_dump(commits[commit]), encoding="utf-8")
        if revision in (None, "main"):
            (repo_dir / "refs").mkdir(exist_ok=True)
            (repo_dir / "refs" / "main").write_text(commit, encoding="utf-8")
        return str(snap / filename)

    return download


MANIFEST_A = {"it_schema_version": 1, "kinds": ["ops"], "ops": {"files": ["a.yaml"]}}
MANIFEST_B = {"it_schema_version": 1, "kinds": ["ops"], "ops": {"files": ["b.yaml"]}}


@pytest.fixture()
def hub(tmp_path, monkeypatch):
    from interpretune.hub import components

    cache = tmp_path / "cache"
    monkeypatch.setattr(
        components, "hf_hub_download", _fake_hub(cache, {SHA_A: MANIFEST_A, SHA_B: MANIFEST_B}, main=SHA_B)
    )
    return cache


class TestPinnedPullIsAddressable:
    def test_a_pinned_pull_into_a_clean_cache_loads(self, hub):
        import interpretune as it

        manifest, commit = it.hub.pull(REPO, revision=SHA_A, cache_dir=hub)
        assert commit == SHA_A and manifest["ops"]["files"] == ["a.yaml"]
        assert not (hub / "models--org--pinned" / "refs" / "main").exists(), (
            "the fake mirrors HF: no main ref on a pinned fetch"
        )
        assert read_component_pin(REPO, cache_dir=hub) == SHA_A
        resolved, _, revision = resolve_component_manifest(REPO, cache_dir=hub)
        assert revision == SHA_A and resolved["ops"]["files"] == ["a.yaml"]

    def test_an_unpinned_pull_resolves_through_main_as_before(self, hub):
        import interpretune as it

        _, commit = it.hub.pull(REPO, cache_dir=hub)
        assert commit == SHA_B and read_component_pin(REPO, cache_dir=hub) is None
        assert resolve_component_manifest(REPO, cache_dir=hub)[2] == SHA_B

    def test_the_pin_beats_a_later_main_until_released(self, hub):
        import interpretune as it

        it.hub.pull(REPO, revision=SHA_A, cache_dir=hub)
        it.hub.pull(REPO, cache_dir=hub)  # a later unpinned fetch moves refs/main to B
        assert (hub / "models--org--pinned" / "refs" / "main").read_text(encoding="utf-8") == SHA_B
        assert resolve_component_manifest(REPO, cache_dir=hub)[2] == SHA_A, (
            "a republish must not change a pinned environment"
        )
        assert it.hub.unpin(REPO, cache_dir=hub) is True
        assert resolve_component_manifest(REPO, cache_dir=hub)[2] == SHA_B
        assert it.hub.unpin(REPO, cache_dir=hub) is False

    def test_an_explicit_revision_addresses_any_cached_snapshot(self, hub):
        import interpretune as it

        it.hub.pull(REPO, cache_dir=hub)
        it.hub.pull(REPO, revision=SHA_A, cache_dir=hub)
        assert sorted(cached_component_revisions(REPO, cache_dir=hub)) == [SHA_A, SHA_B]
        assert resolve_component_manifest(REPO, cache_dir=hub, revision=SHA_B)[2] == SHA_B
        with pytest.raises(KeyError, match=r"no cached revision matching 'c+'.*pull\('org/pinned', revision='c+'\)"):
            resolve_component_manifest(REPO, cache_dir=hub, revision="c" * 40)

    def test_a_short_revision_that_pull_accepted_is_accepted_by_load(self, hub):
        """The natural pin is a short sha; the snapshot directory carries the full one.

        `pull` resolved the short
        form through the Hub, and an exact-match `load` rejected it with a message listing the same 12 characters
        as present, which read as a corrupt cache.
        """
        import interpretune as it

        it.hub.pull(REPO, revision=SHA_A, cache_dir=hub)
        it.hub.pull(REPO, cache_dir=hub)
        assert resolve_component_manifest(REPO, cache_dir=hub, revision=SHA_A[:12])[2] == SHA_A
        assert resolve_component_manifest(REPO, cache_dir=hub, revision="b" * 7)[2] == SHA_B
        # an ambiguous prefix is refused naming the candidates rather than picking one
        (hub / "models--org--pinned" / "snapshots" / ("a" * 39 + "c")).mkdir()
        (hub / "models--org--pinned" / "snapshots" / ("a" * 39 + "c") / "it_component.yaml").write_text(
            yaml.safe_dump(MANIFEST_A), encoding="utf-8"
        )
        with pytest.raises(KeyError, match="ambiguous among cached snapshots"):
            resolve_component_manifest(REPO, cache_dir=hub, revision="a" * 12)
        # the error for an absent revision lists FULL shas, so it cannot name a revision as both absent and present
        with pytest.raises(KeyError, match="a" * 39 + "c"):
            resolve_component_manifest(REPO, cache_dir=hub, revision="d" * 40)

    def test_cached_but_unaddressable_is_named_with_both_fixes(self, hub):
        """The state older caches are in: a snapshot with no ref of any kind."""
        import interpretune as it

        it.hub.pull(REPO, revision=SHA_A, cache_dir=hub)
        it.hub.unpin(REPO, cache_dir=hub)
        with pytest.raises(
            KeyError, match=r"cached .* but no revision is addressed.*revision='a+'.*pull\('org/pinned'\)"
        ):
            resolve_component_manifest(REPO, cache_dir=hub)

    def test_nothing_cached_still_says_so(self, hub):
        with pytest.raises(KeyError, match="is not in the local cache"):
            resolve_component_manifest(REPO, cache_dir=hub)

    def test_load_hub_adapter_and_load_take_the_revision(self, tmp_path, monkeypatch):
        """The consumer verbs carry the same switch, so a caller who pinned can say so at load time too."""
        import inspect

        from interpretune.hub.adapters import load_hub_adapter
        from interpretune.hub.api import load

        assert "revision" in inspect.signature(load_hub_adapter).parameters
        assert "revision" in inspect.signature(load).parameters


def _as_another_environment(monkeypatch, tmp_path):
    """Resolve and pin as a second environment on the same cache: another ``sys.prefix``, no process state."""
    from interpretune.hub import components

    monkeypatch.setattr("sys.prefix", str(tmp_path / "other_venv"))
    monkeypatch.setattr(components, "_resolved_in_process", {})


class TestAPinBelongsToItsEnvironment:
    def test_another_environments_pinned_pull_moves_nothing_here(self, hub, tmp_path, monkeypatch):
        import interpretune as it

        it.hub.pull(REPO, revision=SHA_A, cache_dir=hub)
        with monkeypatch.context() as other:
            _as_another_environment(other, tmp_path)
            it.hub.pull(REPO, revision=SHA_B, cache_dir=hub)
            assert resolve_component_manifest(REPO, cache_dir=hub)[2] == SHA_B
        monkeypatch.setattr("interpretune.hub.components._resolved_in_process", {})  # a later process of this one
        assert resolve_component_manifest(REPO, cache_dir=hub)[2] == SHA_A
        assert not (hub / "models--org--pinned" / "refs" / COMPONENT_PIN_REF).exists()

    def test_an_evicted_pin_is_refused_not_replaced_by_main(self, hub):
        import shutil

        import interpretune as it

        it.hub.pull(REPO, revision=SHA_A, cache_dir=hub)
        it.hub.pull(REPO, cache_dir=hub)
        shutil.rmtree(hub / "models--org--pinned" / "snapshots" / SHA_A)
        with pytest.raises(ComponentPinEvictedError, match=rf"pull\('org/pinned', revision='{SHA_A}'\).*unpin"):
            resolve_component_manifest(REPO, cache_dir=hub)

    def test_a_cache_wide_ref_is_the_default_until_released(self, hub):
        import interpretune as it

        it.hub.pull(REPO, revision=SHA_A, cache_dir=hub)
        it.hub.unpin(REPO, cache_dir=hub)
        it.hub.pull(REPO, cache_dir=hub)
        ref = hub / "models--org--pinned" / "refs" / COMPONENT_PIN_REF
        ref.write_text(SHA_A, encoding="utf-8")
        assert resolve_component_manifest(REPO, cache_dir=hub)[2] == SHA_A
        assert it.hub.unpin(REPO, cache_dir=hub) is True
        assert resolve_component_manifest(REPO, cache_dir=hub)[2] == SHA_B
        assert ref.is_file(), "environments that still read the cache-wide pin keep it"

    def test_an_unpinned_pull_over_a_pin_says_the_pin_still_governs(self, hub):
        import interpretune as it

        it.hub.pull(REPO, revision=SHA_A, cache_dir=hub)
        with pytest.warns(UserWarning, match="loads keep resolving the pin"):
            it.hub.pull(REPO, cache_dir=hub)

    @pytest.mark.parametrize("revision", [None, SHA_B])
    def test_an_experiment_pull_pins_only_a_revision_the_caller_named(self, hub, monkeypatch, revision):
        """It fetches the manifest twice, the second time at the commit the first one resolved to."""
        import interpretune as it
        from interpretune.hub import components

        manifest = {"it_schema_version": 1, "kinds": ["experiment"], "experiments": {"e": {"config": "configs/e.yaml"}}}
        fetch = _fake_hub(hub, {SHA_B: manifest}, main=SHA_B)

        def download(repo_id, filename, **kwargs):
            path = Path(fetch(repo_id, "it_component.yaml", **kwargs)).parent / filename
            if filename == "configs/e.yaml":
                path.parent.mkdir(exist_ok=True)
                path.write_text("EXPERIMENT_NAME: e\n", encoding="utf-8")
            return str(path)

        monkeypatch.setattr(components, "hf_hub_download", download)
        assert it.hub.pull_experiment(REPO, "e", revision=revision, cache_dir=hub)[0] == "e"
        assert read_component_pin(REPO, cache_dir=hub) == revision


class TestAProcessKeepsTheSnapshotItResolved:
    """A long job must not switch snapshots because another process moved the ref or the pin underneath it."""

    @staticmethod
    def _move_main(hub):
        (hub / "models--org--pinned" / "refs" / "main").write_text(SHA_A, encoding="utf-8")

    @staticmethod
    def _move_pin(hub):
        record_pin(REPO, SHA_A, SHA_A, hub)

    @pytest.mark.parametrize("move", ["_move_main", "_move_pin"])
    def test_a_move_by_another_process_is_reported_and_not_followed(self, hub, move):
        import interpretune as it

        it.hub.pull(REPO, revision=SHA_A, cache_dir=hub)
        it.hub.unpin(REPO, cache_dir=hub)
        it.hub.pull(REPO, cache_dir=hub)
        assert resolve_component_manifest(REPO, cache_dir=hub)[2] == SHA_B
        getattr(self, move)(hub)
        with pytest.warns(UserWarning, match=f"moved it to {SHA_A[:12]}.*keeps {SHA_B[:12]}"):
            assert resolve_component_manifest(REPO, cache_dir=hub)[2] == SHA_B
        assert resolve_component_manifest(REPO, cache_dir=hub, revision=SHA_A)[2] == SHA_A, "a named revision is obeyed"

    def test_this_process_asking_for_a_revision_moves_it(self, hub):
        import interpretune as it

        it.hub.pull(REPO, cache_dir=hub)
        assert resolve_component_manifest(REPO, cache_dir=hub)[2] == SHA_B
        it.hub.pull(REPO, revision=SHA_A, cache_dir=hub)
        assert resolve_component_manifest(REPO, cache_dir=hub)[2] == SHA_A
        it.hub.unpin(REPO, cache_dir=hub)
        assert resolve_component_manifest(REPO, cache_dir=hub)[2] == SHA_B

    def test_a_snapshot_that_is_gone_is_refused_by_name(self, hub):
        import shutil

        import interpretune as it

        it.hub.pull(REPO, revision=SHA_A, cache_dir=hub)
        it.hub.unpin(REPO, cache_dir=hub)
        it.hub.pull(REPO, cache_dir=hub)
        resolve_component_manifest(REPO, cache_dir=hub)
        self._move_main(hub)
        shutil.rmtree(hub / "models--org--pinned" / "snapshots" / SHA_B)
        with pytest.raises(KeyError, match="no longer cached, so this process cannot keep it"):
            resolve_component_manifest(REPO, cache_dir=hub)

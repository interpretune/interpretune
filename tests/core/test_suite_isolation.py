"""The suite's own rules for what a test may leave behind, checked on the test sources.

Both are defects a test run does not show: it passes, and the cost falls on a later load or on a run that hangs.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parents[1]
SOURCES = sorted(p for p in TESTS.rglob("*.py") if "__pycache__" not in p.parts)


def _called(node: ast.Call) -> str:
    return node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")


def publishes_into_the_default_cache(source: str) -> list[int]:
    """Lines that call ``local_publish`` without a ``cache_dir``.

    Such a call writes into the components cache every environment of this user shares and moves the repository's
    ``refs/main``, so later loads outside the suite resolve the test's snapshot.
    """
    calls = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call) and _called(n) == "local_publish"]
    return [n.lineno for n in calls if len(n.args) < 4 and not {"cache_dir", None} & {k.arg for k in n.keywords}]


def launches_ranks_unbounded(source: str) -> list[int]:
    """Lines that call ``subprocess.run`` in a module that launches ``torch.distributed.run``.

    Its timeout cannot end a stuck launch (see ``tests/rank_launch.py``), so the suite would hang instead of failing.
    """
    nodes = list(ast.walk(ast.parse(source)))
    if not any(isinstance(n, ast.Constant) and n.value == "torch.distributed.run" for n in nodes):
        return []
    calls = [n for n in nodes if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
    return [n.lineno for n in calls if n.func.attr == "run" and getattr(n.func.value, "id", "") == "subprocess"]


@pytest.mark.parametrize("rule", [publishes_into_the_default_cache, launches_ranks_unbounded])
def test_no_test_source_breaks_the_rule(rule):
    assert len(SOURCES) > 100, "the test sources were not found"
    broken = {str(p.relative_to(TESTS)): lines for p in SOURCES if (lines := rule(p.read_text(encoding="utf-8")))}
    assert not broken, f"{rule.__name__}: {broken}. {rule.__doc__}"


def test_the_rules_find_what_they_forbid():
    """Positive controls: each rule reports a planted defect, and accepts the allowed form beside it."""
    publishes = "local_publish(src, 'org/x')\ncomponents.local_publish(src, 'org/x', cache_dir=cache)"
    assert publishes_into_the_default_cache(publishes) == [1]
    launches = "cmd = ['-m', 'torch.distributed.run']\nsubprocess.run(cmd, timeout=9)\nrun_ranks(cmd, timeout=9)"
    assert launches_ranks_unbounded(launches) == [2]
    assert launches_ranks_unbounded("subprocess.run(['git', 'status'])") == []

"""``tests.rank_launch.run_ranks`` ends a stuck multi-process launch and reports where each rank was stuck."""

from __future__ import annotations

import subprocess
import sys
import time

import psutil
import pytest
import torch.distributed as dist

from tests.rank_launch import RanksTimedOut, run_ranks

two_ranks = pytest.mark.skipif(
    sys.platform != "linux" or not dist.is_available(),
    reason="two gloo ranks under torch.distributed.run, on Linux only",
)

# rank 1 never joins the barrier, so rank 0 waits in the collective and rank 1 in its own sleep
STUCK_WORKER = """
import os, pathlib, sys, time
import torch.distributed as dist

def never_joins_the_barrier():
    time.sleep(600)

rank = os.environ["RANK"]
dist.init_process_group("gloo")
pathlib.Path(sys.argv[1], f"pid{rank}").write_text(str(os.getpid()))
never_joins_the_barrier() if rank == "1" else dist.barrier()
"""


def test_a_finished_launch_returns_its_status_and_output():
    code = "import sys; print('out'); print('err', file=sys.stderr); sys.exit(3)"
    proc = run_ranks([sys.executable, "-c", code], timeout=60)
    assert (proc.returncode, proc.stdout.strip(), proc.stderr.strip()) == (3, "out", "err")


@two_ranks
def test_a_stuck_launch_fails_with_every_rank_s_stack_and_leaves_no_rank_running(tmp_path):
    worker = tmp_path / "stuck_worker.py"
    worker.write_text(STUCK_WORKER, encoding="utf-8")
    launcher = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node", "2"]
    start = time.monotonic()
    with pytest.raises(RanksTimedOut) as failure:
        run_ranks([*launcher, str(worker), str(tmp_path)], timeout=45)
    assert time.monotonic() - start < 120
    pids = [int((tmp_path / f"pid{rank}").read_text(encoding="utf-8")) for rank in range(2)]
    assert not [pid for pid in pids if psutil.pid_exists(pid)], "a rank outlived its launch"
    assert "never_joins_the_barrier" in str(failure.value), "rank 1's stack is missing"
    assert "in barrier" in str(failure.value), "rank 0's stack is missing"


@two_ranks
def test_the_ranks_are_outside_the_launcher_s_process_group(tmp_path):
    """Why the tree is walked: a signal to the launcher's group would miss every rank.

    If torch ever starts its ranks in the launcher's session, a process-group kill is enough and the walk can go.
    """
    worker = tmp_path / "group.py"
    worker.write_text("import os; print(f'group {os.getpgid(0)} {os.getpgid(os.getppid())}')", encoding="utf-8")
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node", "2", str(worker)]
    proc = run_ranks(cmd, timeout=120)
    assert proc.returncode == 0, proc.stderr[-3000:]
    groups = [line.split()[1:] for line in proc.stdout.splitlines() if line.startswith("group")]
    assert len(groups) == 2 and all(rank != launcher for rank, launcher in groups)


@two_ranks
def test_a_launch_leaves_nothing_in_the_temporary_directory(tmp_path, monkeypatch):
    """The launcher writes its log directory there and never removes it, so the launch is given its own."""
    worker, shared = tmp_path / "worker.py", tmp_path / "shared"
    worker.write_text("import tempfile; print('in', tempfile.gettempdir())", encoding="utf-8")
    shared.mkdir()
    monkeypatch.setenv("TMPDIR", str(shared))
    monkeypatch.setattr("tempfile.tempdir", None)  # read again from the environment
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node", "2", str(worker)]
    proc = run_ranks(cmd, timeout=120)
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert f"in {shared}" in proc.stdout
    assert not list(shared.iterdir())


def test_an_interrupted_launch_leaves_nothing_running(monkeypatch):
    started = []

    class Interrupted(subprocess.Popen):
        def wait(self, timeout=None):
            if not started:
                started.append(self.pid)
                raise KeyboardInterrupt
            return super().wait(timeout)

    monkeypatch.setattr(subprocess, "Popen", Interrupted)
    with pytest.raises(KeyboardInterrupt):
        run_ranks([sys.executable, "-c", "import time; time.sleep(600)"], timeout=60)
    assert started and not psutil.pid_exists(started[0])

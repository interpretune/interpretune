"""Run a multi-process test worker so that a stuck rank fails the test instead of hanging the suite.

``subprocess.run(..., capture_output=True, timeout=...)`` cannot bound a ``torch.distributed.run`` launch. On a timeout
it kills only the launcher and then waits for the captured pipes to close, and the ranks, which hold them, are still
running: torch starts each rank in a session of its own, so neither the launcher's death nor a signal to its process
group reaches them. :func:`run_ranks` sends the output to files, which nothing has to wait on, and on a timeout ends the
launcher's whole process tree, after each rank has written every thread's stack to its output.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import psutil

# how long each rank has to write its stacks before it is killed
STACK_DUMP_SECONDS = 10


class RanksTimedOut(AssertionError):
    """A launch was still running at its timeout; the message carries the output, with every rank's stacks."""


def run_ranks(
    cmd: Sequence[str], *, timeout: float, env: Mapping[str, str] | None = None, cwd: str | Path | None = None
) -> subprocess.CompletedProcess[str]:
    """Run ``cmd`` and return its exit status and output, as ``subprocess.run`` with captured text output does.

    Args:
        cmd: The command, usually ``python -m torch.distributed.run ...``.
        timeout: Seconds after which the launch has hung. Its process tree is then killed.
        env: The child environment; the parent's when omitted.
        cwd: The child's working directory.

    Raises:
        RanksTimedOut: The launch was still running after ``timeout`` seconds.
    """
    # ignore_cleanup_errors: Windows refuses to delete a file that a process just killed still holds
    with (
        tempfile.TemporaryFile() as out,
        tempfile.TemporaryFile() as err,
        tempfile.TemporaryDirectory(prefix="ranks_", ignore_cleanup_errors=True) as scratch,
    ):
        child_env = {
            **(os.environ if env is None else env),
            "PYTHONFAULTHANDLER": "1",  # its handler writes every thread's stack when the process receives SIGABRT
            # the launcher makes a `torchelastic_*` log directory in the temporary directory and never removes it
            **dict.fromkeys(("TMPDIR", "TEMP", "TMP"), scratch),
        }
        proc = subprocess.Popen(cmd, env=child_env, cwd=cwd, stdout=out, stderr=err)
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            _end_process_tree(proc)
            raise RanksTimedOut(
                f"still running after {timeout:g} s, so its process tree was killed: {' '.join(map(str, cmd))}\n"
                f"stdout:\n{_text(out)[-3000:]}\nstderr:\n{_text(err)[-20000:]}"
            ) from None
        except BaseException:  # an interrupted test must not leave its ranks running
            _end_process_tree(proc, dump_stacks=False)
            raise
        return subprocess.CompletedProcess(cmd, proc.returncode, _text(out), _text(err))


def _text(stream) -> str:
    stream.seek(0)
    return stream.read().decode("utf-8", errors="replace").replace("\r\n", "\n")


def _end_process_tree(proc: subprocess.Popen, dump_stacks: bool = True) -> None:
    """Kill the launcher and everything it started, found while the launcher is still there to enumerate from."""
    launcher, descendants = psutil.Process(proc.pid), []  # unreaped, so its pid is still its own
    try:
        if sys.platform != "win32":
            launcher.suspend()  # or it answers the first rank's end by ending the others before they write their stacks
        descendants = launcher.children(recursive=True)
    except psutil.Error:
        pass
    if dump_stacks and sys.platform == "linux":
        for process in [*descendants, launcher]:  # the launcher too: a one-process run has no ranks beneath it
            _abort_with_stacks(process)
    for process in descendants:
        try:
            process.kill()
        except psutil.Error:
            continue
    proc.kill()
    proc.wait()
    psutil.wait_procs(descendants, timeout=STACK_DUMP_SECONDS)


def _abort_with_stacks(process: psutil.Process) -> None:
    """Abort one process and wait for its end, so that its stacks are not interleaved with the next one's."""
    try:
        process.rlimit(psutil.RLIMIT_CORE, (0, 0))  # the abort is for its stacks, not for a core file
        process.send_signal(signal.SIGABRT)
        process.resume()  # a suspended process receives the signal only once it runs again
        deadline = time.monotonic() + STACK_DUMP_SECONDS
        # no parent reaps it yet (the launcher is suspended, and this process has not waited), so it ends as a zombie
        while process.status() != psutil.STATUS_ZOMBIE and time.monotonic() < deadline:
            time.sleep(0.05)
    except psutil.Error:
        pass

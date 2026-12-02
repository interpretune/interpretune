# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Compile fixed-step Fine-Tuning Scheduler plans on the client."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from interpretune.tuning.remote import (
    TRAINABLE_ROLE_KINDS,
    RemoteChunkState,
    RemoteIdentity,
    RemoteTuningRefusal,
    run_remote_chunk,
)


@dataclass(frozen=True)
class RemotePhase:
    """The cumulative trainable roles through an exclusive global step boundary."""

    stop_step: int
    train_roles: tuple[str, ...]


@dataclass(frozen=True)
class RemoteSchedule:
    """A fixed-step plan, with one AdamW configuration and a checkpoint identity bound to its phases."""

    identity: RemoteIdentity
    phases: tuple[RemotePhase, ...]
    lr: float

    def run_chunk(
        self,
        model: Any,
        state: RemoteChunkState,
        batches: Sequence[Any],
        apply_roles: Callable[[Any, Mapping[str, torch.Tensor]], None],
        loss_fn: Callable[[Any, Any], torch.Tensor],
        *,
        activation_device: Callable[[Any], torch.device],
        remote: bool | str = True,
        backend: Any = None,
    ) -> tuple[RemoteChunkState, list[float]]:
        """Run batches within the current phase.

        Commit the result before advancing to the next chunk.
        """
        if state.identity != self.identity:
            raise RemoteTuningRefusal("The checkpoint does not match this remote schedule.")
        phase = next((phase for phase in self.phases if state.step < phase.stop_step), None)
        if phase is None:
            raise RemoteTuningRefusal(f"The remote schedule has no remaining phase at step {state.step}.")
        if not 0 < len(batches) <= phase.stop_step - state.step:
            raise RemoteTuningRefusal(f"Supply a nonempty chunk ending at or before step {phase.stop_step}.")
        return run_remote_chunk(
            model,
            state,
            batches,
            apply_roles,
            loss_fn,
            optimizer_kwargs={"lr": self.lr},
            train_roles=phase.train_roles,
            activation_device=activation_device,
            remote=remote,
            backend=backend,
        )


def _step_boundaries(schedule: Mapping[int, Mapping[str, Any]], total_steps: int) -> tuple[int, ...]:
    if type(total_steps) is not int or total_steps <= 0:
        raise RemoteTuningRefusal("The remote schedule needs a positive integer total_steps.")
    if (
        not schedule
        or any(type(depth) is not int for depth in schedule)
        or sorted(schedule) != list(range(len(schedule)))
    ):
        raise RemoteTuningRefusal("Remote schedule phases must be numbered consecutively from zero.")
    stops = [0]
    for depth in range(len(schedule)):
        phase = schedule[depth]
        if not isinstance(phase, Mapping):
            raise RemoteTuningRefusal(f"Remote phase {depth} needs a mapping.")
        if unknown := phase.keys() - {"params", "max_transition_step"}:
            raise RemoteTuningRefusal(f"Remote phase {depth} has unsupported settings {sorted(unknown, key=repr)}.")
        entries = phase.get("params")
        if not isinstance(entries, (list, tuple)) or not entries:
            raise RemoteTuningRefusal(f"Remote phase {depth} needs a nonempty params list.")
        for entry in entries:
            prefix, _, role = entry.partition(":") if isinstance(entry, str) else ("", "", "")
            if prefix != "role" or role.partition(":")[0] not in TRAINABLE_ROLE_KINDS:
                raise RemoteTuningRefusal(
                    f"Remote phase {depth} needs an adapter or intervention role selector, got {entry!r}."
                )
        stop = phase.get("max_transition_step", -1)
        if depth == len(schedule) - 1:
            if type(stop) is not int or stop != -1:
                raise RemoteTuningRefusal(f"The final phase {depth} ends at total_steps.")
            continue
        if type(stop) is not int or not stops[-1] < stop < total_steps:
            raise RemoteTuningRefusal(
                f"Remote phase {depth} needs a max_transition_step in ({stops[-1]}, {total_steps})."
            )
        stops.append(stop)
    return (*stops[1:], total_steps)


def compile_remote_schedule(
    schedule: Mapping[int, Mapping[str, Any]],
    repo_id: str,
    revision: str,
    params: Mapping[str, torch.Tensor],
    *,
    total_steps: int,
    lr: float = 1e-3,
) -> RemoteSchedule:
    """Resolve FTS role selectors to a bounded plan over session-owned tensors.

    Phases use FTS's cumulative thaws and global ``max_transition_step``; the final phase ends at
    ``total_steps``. Only role selectors and step boundaries are supported. Every phase keeps the same AdamW
    learning rate and defaults. FTS and Venngram are needed only on the client.
    """
    from finetuning_scheduler.core.compile import compile_schedule
    from finetuning_scheduler.core.exceptions import FTSConfigurationError
    from venngram.tuning import CanonicalView, TunableViewError

    stops = _step_boundaries(schedule, total_steps)
    if isinstance(lr, bool) or not isinstance(lr, (int, float)) or not math.isfinite(lr) or lr <= 0:
        raise RemoteTuningRefusal("The remote schedule needs a finite, positive learning rate.")
    identity = RemoteIdentity.for_params(repo_id, revision, params)
    roles = {f"tensor_{i}": role for i, (role, _, _) in enumerate(identity.layout)}
    root = torch.nn.ParameterDict(
        {name: torch.nn.Parameter(params[role].detach(), requires_grad=False) for name, role in roles.items()}
    )
    try:
        compiled = compile_schedule(schedule, CanonicalView(root, roles))
    except (FTSConfigurationError, TunableViewError) as exc:
        raise RemoteTuningRefusal(str(exc)) from exc
    phases = tuple(
        RemotePhase(stop, tuple(roles[name] for name in compiled.trainable_at(depth)))
        for depth, stop in enumerate(stops)
    )
    normalized = json.dumps((float(lr), [(phase.stop_step, phase.train_roles) for phase in phases]))
    version = f"fixed-step-1:{hashlib.sha256(normalized.encode()).hexdigest()}"
    return RemoteSchedule(RemoteIdentity(repo_id, revision, identity.layout, version), phases, float(lr))

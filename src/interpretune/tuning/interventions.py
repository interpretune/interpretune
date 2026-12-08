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
"""Trainable interventions spliced into a module's forward pass, as tunable ``intervention:<name>`` tensors (#812,
#950).

An *intervention* applies an op (``add``, ``scale``, ``reject``, ...: venngram's registry, :data:`venngram.ops.OPS`) to
a site's activations. What distinguishes kinds of intervention is the op and where its operand comes from: a constant
or a dose (zero ablation), a value computed from the model or the store (a concept direction, another run's
activation), the output of a latent model (:mod:`interpretune.tuning.latents`), or parameters of its own. This module is
the seam for the last kind, *trainable* interventions, whose operand is tuned by a schedule:

- :class:`OpIntervention`, an op applied at every position with an operand module's output, through the op math every
  model backend shares (:func:`~interpretune.analysis.backends.interventions.apply_op`). A steering vector is the
  ``add`` op with a learned vector (``OpIntervention("add", d_model)``); a learned per-unit gain is ``scale``; a learned
  edit that depends on its input, a low-rank term and a bias, is ``low_rank_affine``
  (``OpIntervention("low_rank_affine", (d_model, rank))``);
- :class:`LearnedOperand`, a trainable operand, initialized to its op's identity so attaching it changes nothing until
  it trains, and :class:`LearnedLowRankMap`, the trainable operand of ``low_rank_affine``, initialized to the identity
  edit;
- :func:`attach_intervention` and :func:`detach_intervention`, which register an intervention under the root's
  ``interventions`` and splice it in with a forward hook on the module whose output it rewrites;
- :func:`intervention_roles`, the roles to declare: ``intervention:<name>`` (venngram's role vocabulary, as PEFT
  adapters are ``adapter:<name>``) for a tunable intervention; for a frozen one, ``fitted`` when its value is computed
  in the run (checkpointed, never optimized) or ``artifact`` when it is loaded from a published or saved source
  (reloaded, never saved; finetuning-scheduler never thaws an artifact, and promotes artifacts only to latent roles).
  Every interpretune module declares them through its cooperative ``tunable_roles()``, which its venngram view reads,
  so a schedule selects one intervention with ``role:intervention:<name>`` and all of them with ``role:intervention``;
- :class:`InterventionCfg`, an intervention declared in a module's configuration (``tuning_interventions``), which
  every interpretune module attaches once its model is built (:func:`attach_configured_interventions`), so an example
  needs no module code to steer.

Interventions without parameters (an ablation, a patch, a dose of a concept direction) need no role and no seam: they
are applied by the analysis ops (``model_fwd_intervention``, ``feature_intervention_forward``) during a pass.

Sites are module paths under the root, as latent models' are, so the same intervention attaches to a core module's
``model.model.layers.N``, an nnsight module's ``hf_model.model.layers.N`` or a TransformerLens bridge's
``model.blocks.N.hook_out``. A venngram site address (``point:hook_resid_post & layers:13``) names the same site
once for every backend: :func:`~interpretune.tuning.sites.resolve_site` resolves it on the composition the
intervention attaches to.

A trained intervention is held fixed in a later stage with finetuning-scheduler's per-phase ``refreeze`` key, rather
than by attaching it frozen.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal

import torch
from torch import nn

from interpretune.tuning.latents import _first, _require_reachable, _with_first
from interpretune.tuning.sites import book_sets, is_site_address, registered_path, resolve_site

if TYPE_CHECKING:
    from interpretune.analysis.backends.interventions import LowRankMap

# the `nn.ModuleDict` on the root that holds attached interventions, by name
INTERVENTIONS_ATTR = "interventions"

#: The ops a trainable intervention applies. Other registered ops are refused until a test covers them.
TRAINABLE_OPS = frozenset({"add", "scale", "low_rank_affine"})

_NAME_RE = re.compile(r"[A-Za-z0-9_-]+")
_HOOKS_ATTR = "_intervention_hooks"
_SITES_ATTR = "_intervention_sites"
# each attached intervention's resolved module, by name: where its view places it (`intervention_placements`)
_PLACED_ATTR = "_intervention_placed"
# the attribute each splice hook carries naming the intervention it calls, so hooks on a model can be traced back to
# their interventions (`hooked_interventions`)
_HOOK_TAG = "_it_intervention"
# the ids of the interventions `paused_interventions` holds in the current context
_PAUSED: ContextVar[frozenset[int]] = ContextVar("interpretune_paused_interventions", default=frozenset())


def _require_trainable_op(op: str) -> None:
    from venngram.ops import OPS

    if op not in OPS:
        raise ValueError(f"{op!r} is not a registered op; venngram's registry holds {', '.join(sorted(OPS))}")
    if op not in TRAINABLE_OPS:
        raise ValueError(
            f"A trainable intervention applies {', '.join(sorted(TRAINABLE_OPS))}; {op!r} is a registered op that this"
            " seam does not yet apply with a trainable operand"
        )


class LearnedOperand(nn.Module):
    """A trainable operand: one tensor, starting at ``init`` everywhere.

    Args:
        shape: The operand's shape: an ``int`` for one vector over a site's last axis (a residual stream's
            ``d_model``), or a tuple (``(n_heads, d_head)`` for a per-head operand).
        init: The starting value, by default ``0.0``; :class:`OpIntervention` passes the value at which its op is the
            identity.
    """

    def __init__(self, shape: int | Sequence[int], init: float = 0.0) -> None:
        super().__init__()
        self.value = nn.Parameter(torch.full((shape,) if isinstance(shape, int) else tuple(shape), float(init)))

    def forward(self) -> torch.Tensor:
        """The operand."""
        return self.value


class LearnedLowRankMap(nn.Module):
    r"""The trainable operand of ``low_rank_affine``: a low-rank map, with optional fixed normalization statistics.

    Its parts are a down factor $A$ ``(width, rank)``, an up factor $B$ ``(rank, width)`` and a bias $b$ ``(width,)``,
    returned as a :class:`~interpretune.analysis.backends.interventions.LowRankMap`.

    It starts at the identity edit: ``up`` and ``bias`` are zero, so the low-rank term and the bias are zero for every
    input, and ``down`` is small and random (uniform in $\pm 1/\sqrt{d}$, as ``nn.Linear(width, rank)`` initializes its
    weight), so the first gradient reaches ``up``. With both factors at zero, neither would ever receive one.

    Args:
        width: $d$, the width of the activation's last axis.
        rank: $r$, the rank of the low-rank term.
        bias: Whether to learn the bias, a part venngram's ``low_rank_map`` makes optional.
        mean: The mean $m$ subtracted from the activation before the low-rank term, ``(width,)``, or ``None``.
        scale: The scale $s$ the low-rank term's input is divided by and its output multiplied by, ``(width,)``, or
            ``None``. Every entry must be finite and nonzero. ``mean`` and ``scale`` are statistics measured before
            training, so they are buffers: saved with the operand and never trained.

    Raises:
        ValueError: If ``width`` or ``rank`` is not a positive integer, a statistic is not a tensor of shape
            ``(width,)``, or ``scale`` has an entry that is zero or not finite.
    """

    bias: torch.Tensor | None
    mean: torch.Tensor | None
    scale: torch.Tensor | None

    def __init__(
        self,
        width: int,
        rank: int,
        *,
        bias: bool = True,
        mean: torch.Tensor | None = None,
        scale: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        for name, size in (("width", width), ("rank", rank)):
            if type(size) is not int or size < 1:
                raise ValueError(f"a low-rank map's {name} must be a positive integer, got {size!r}")
        bound = 1.0 / math.sqrt(width)
        self.down = nn.Parameter(torch.empty(width, rank).uniform_(-bound, bound))
        self.up = nn.Parameter(torch.zeros(rank, width))
        self.register_parameter("bias", nn.Parameter(torch.zeros(width)) if bias else None)
        self.register_buffer("mean", None if mean is None else self._statistic("mean", mean, width))
        self.register_buffer("scale", None if scale is None else self._statistic("scale", scale, width))

    def _statistic(self, name: str, value: torch.Tensor, width: int) -> torch.Tensor:
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != (width,):
            shape = tuple(value.shape) if isinstance(value, torch.Tensor) else type(value).__name__
            raise ValueError(f"a low-rank map's `{name}` is a tensor of shape ({width},), got {shape}")
        if name == "scale" and not bool((torch.isfinite(value) & (value != 0)).all()):
            raise ValueError(
                "a low-rank map's `scale` divides the activation, so every entry must be finite and nonzero"
            )
        return value.detach().to(self.down.dtype).clone()

    def forward(self) -> LowRankMap:
        """The operand: the map's current parts."""
        # imported here for the reason OpIntervention.forward imports the op seam there
        from interpretune.analysis.backends.interventions import LowRankMap

        return LowRankMap(self.down, self.up, self.bias, self.mean, self.scale)


def _learned_operand(op: str, shape: int | Sequence[int], scale_factor: float, copies: int) -> nn.Module:
    """The trainable operand an :class:`OpIntervention` given only a shape starts from, at its op's identity."""
    dims = (shape,) if isinstance(shape, int) else tuple(shape)
    if op == "low_rank_affine":
        if len(dims) != 2:
            raise ValueError(
                "a low_rank_affine operand's shape is its `down` factor's, (width, rank): give both, such as"
                f" (d_model, 32); got {shape!r}"
            )
        return LearnedLowRankMap(*dims)
    return LearnedOperand((copies, *dims) if copies > 1 else dims, 0.0 if op == "add" else 1.0 / scale_factor)


class OpIntervention(nn.Module):
    """An op applied at every position of a site's activations with a trainable operand.

    The op is a name from venngram's registry (:data:`TRAINABLE_OPS` lists those applied here); the operand is a
    module whose output is the op's tensor, so its parameters are what a schedule tunes. The op math is the one every
    model backend shares, so ``add`` here is the same ``add`` an analysis op applies.

    Args:
        op: The op: ``add`` (``x + scale_factor * operand``), ``scale`` (``x * (scale_factor * operand)``) or
            ``low_rank_affine`` (the input-dependent edit its operand, a
            :class:`~interpretune.analysis.backends.interventions.LowRankMap`, defines).
        operand: A module returning the operand, or the operand's shape, for a trainable operand starting where the op
            is the identity: an ``int`` or a tuple, as :class:`LearnedOperand` takes, for a :class:`LearnedOperand`
            starting at ``0`` for ``add`` and ``1 / scale_factor`` for ``scale``; for ``low_rank_affine``, its ``down``
            factor's shape ``(width, rank)``, for a :class:`LearnedLowRankMap` at the identity edit.
        scale_factor: A fixed multiplier on the operand (nonzero). ``low_rank_affine`` takes none, as venngram declares
            it, so it refuses any value but ``1.0``.
        copies: How many independent copies of the operand train together in one pass (several fits over one frozen
            model: cross-validation folds, seeds, learning-rate arms). Above ``1`` the operand has a leading copy axis,
            ``(copies, *shape)``, a shape given here allocating every copy at the op's identity, and each forward needs
            ``row_copies``. See :func:`bind_rows`, :func:`per_copy_loss` and :func:`clip_grad_norm_per_copy`. Copies
            stack a tensor operand, so ``low_rank_affine`` trains one.

    Attributes:
        row_positions: ``None`` (the default) to edit every position, or one absolute position per batch row, set by
            the caller before each forward, to edit each row at that position alone (a run-on readout's read
            positions, which change from batch to batch). Gradients reach the operand from those positions only.
        row_copies: With ``copies`` above ``1``, the copy each batch row trains, one index per row, set by the caller
            before each forward as ``row_positions`` is. Row $i$ is edited with copy ``row_copies[i]`` alone, so each
            copy's gradient comes from its own rows.
    """

    row_positions: tuple[int, ...] | None = None
    row_copies: tuple[int, ...] | None = None

    def __init__(
        self, op: str, operand: nn.Module | int | Sequence[int], scale_factor: float = 1.0, *, copies: int = 1
    ) -> None:
        super().__init__()
        _require_trainable_op(op)
        if not scale_factor:
            raise ValueError(
                "A trainable intervention's scale_factor must be nonzero: at zero its operand has no effect"
            )
        if type(copies) is not int or copies < 1:
            raise ValueError(f"copies must be a positive integer, got {copies!r}")
        if op == "low_rank_affine" and scale_factor != 1.0:
            raise ValueError(
                f"low_rank_affine takes no scale_factor (venngram declares it without a value), got {scale_factor}"
            )
        if op == "low_rank_affine" and copies != 1:
            raise ValueError(
                f"copies stack an `add` or `scale` operand on a leading axis; a low_rank_affine operand is a map of"
                f" several tensors and trains one copy, got copies={copies}"
            )
        self.op = op
        self.scale_factor = scale_factor
        self.copies = copies
        if not isinstance(operand, nn.Module):
            operand = _learned_operand(op, operand, scale_factor, copies)
        self.operand = operand

    def _spec(self, operand: torch.Tensor, row_positions: tuple[int, ...] | None) -> Any:
        from interpretune.analysis.backends.interventions import InterventionSpec, PositionScope

        if row_positions is None:
            return InterventionSpec(
                operand, op=self.op, scale_factor=self.scale_factor, position_scope=PositionScope.ALL_POSITIONS
            )
        return InterventionSpec(
            operand,
            op=self.op,
            scale_factor=self.scale_factor,
            position_scope=PositionScope.POSITIONS,
            row_positions=tuple(row_positions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` with the op applied."""
        # imported here: this module is imported with the module configuration, and the op seam imports the analysis
        # package, which a configuration import must not pull in
        from interpretune.analysis.backends.interventions import apply_op

        positions = None if self.row_positions is None else tuple(self.row_positions)
        if self.copies == 1:
            return apply_op(x, self._spec(self.operand(), positions))
        operands = self.operand()
        if operands.shape[0] != self.copies:
            raise ValueError(
                f"an intervention with {self.copies} copies needs an operand with a leading copy axis of "
                f"{self.copies}, got shape {tuple(operands.shape)}"
            )
        rows = _check_row_copies(self.row_copies, self.copies, x.shape[0])
        index = torch.as_tensor(rows, device=x.device)
        out = x
        for copy in sorted(set(rows)):
            selected = (index == copy).nonzero().squeeze(1)
            part = None if positions is None else tuple(positions[i] for i in selected.tolist())
            edited = apply_op(x.index_select(0, selected), self._spec(operands[copy], part))
            out = out.index_copy(0, selected, edited)
        return out


def _check_row_copies(row_copies: Sequence[int] | None, copies: int, batch: int) -> tuple[int, ...]:
    """``row_copies`` as a tuple, or a refusal naming what is wrong with it."""
    if row_copies is None:
        raise ValueError(
            f"an intervention with {copies} copies needs `row_copies` (the copy each batch row trains) before each "
            "forward: set it with `bind_rows`; it is never broadcast to every copy"
        )
    rows = tuple(row_copies)
    if len(rows) != batch:
        raise ValueError(f"row_copies has {len(rows)} entries but the batch has {batch} rows; give one copy per row")
    if any(type(r) is not int or not 0 <= r < copies for r in rows):
        raise ValueError(f"row_copies must be copy indices in [0, {copies}), got {rows!r}")
    return rows


class _ConstantOperand(nn.Module):
    value: torch.Tensor

    def __init__(self, value: torch.Tensor | float) -> None:
        super().__init__()
        self.register_buffer("value", torch.as_tensor(value).detach().clone())

    def forward(self) -> torch.Tensor:
        return self.value


def _unit_clamp_operand(count: int, operand: Any, lower: float | None, upper: float | None) -> nn.Module:
    if operand is not None or (lower is None and upper is None):
        raise ValueError("a unit clamp needs at least one bound and takes no operand")
    if lower is not None and upper is not None and lower > upper:
        raise ValueError("unit clamp bounds are reversed")
    return _ConstantOperand(torch.eye(count))


def _unit_operand(
    op: str, count: int, operand: Any, scale_factor: float, lower: float | None, upper: float | None
) -> nn.Module:
    if op == "clamp":
        return _unit_clamp_operand(count, operand, lower, upper)
    if lower is not None or upper is not None:
        raise ValueError(f"unit op {op!r} takes an operand, not clamp bounds")
    if operand is None:
        _require_trainable_op(op)
        if not scale_factor:
            raise ValueError("a trainable unit operand needs a nonzero scale_factor")
        return LearnedOperand(count, 0.0 if op == "add" else 1.0 / scale_factor)
    return operand if isinstance(operand, nn.Module) else _ConstantOperand(operand)


class UnitIntervention(nn.Module):
    """Apply an op only to selected last-axis units, preserving their complement and its gradient.

    Args:
        op: ``add``, ``scale``, ``replace`` or ``clamp``.
        units: Explicit nonnegative indices, in the operand's coordinate order.
        operand: A module returning the operand, or a fixed tensor/scalar. Without one, ``add`` and ``scale``
            allocate a trainable vector at their identity. ``replace`` needs an operand. ``clamp`` takes no
            operand: its basis is the selected model units.
        scale_factor: Multiplier for an add or scale operand.
        clamp_min: Optional lower unit-coordinate bound.
        clamp_max: Optional upper unit-coordinate bound.

    Attach with :func:`attach_intervention`, using ``frozen="fitted"`` or ``"artifact"`` for a fixed operand or
    clamp. A trainable operand has one value per selected unit; no full-width tensor is optimized.
    """

    def __init__(
        self,
        op: str,
        units: Sequence[int],
        operand: nn.Module | torch.Tensor | float | None = None,
        *,
        scale_factor: float = 1.0,
        clamp_min: float | None = None,
        clamp_max: float | None = None,
    ) -> None:
        super().__init__()
        self.unit_indices = tuple(units)
        if (
            not self.unit_indices
            or any(type(unit) is not int or unit < 0 for unit in self.unit_indices)
            or len(set(self.unit_indices)) != len(self.unit_indices)
        ):
            raise ValueError(f"units {self.unit_indices!r} must be nonempty, distinct nonnegative integer indices")
        if op not in {"add", "scale", "replace", "clamp"}:
            raise ValueError(f"UnitIntervention applies add, scale, replace or clamp, not {op!r}")
        self.operand = _unit_operand(op, len(self.unit_indices), operand, scale_factor, clamp_min, clamp_max)
        self.op, self.scale_factor = op, scale_factor
        self.clamp_min, self.clamp_max = clamp_min, clamp_max

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """The op applied at every position, only on the selected units."""
        from interpretune.analysis.backends.interventions import InterventionSpec, PositionScope, apply_op

        return apply_op(
            x,
            InterventionSpec(
                self.operand(),
                op=self.op,
                scale_factor=self.scale_factor,
                unit_indices=self.unit_indices,
                clamp_min=self.clamp_min,
                clamp_max=self.clamp_max,
                position_scope=PositionScope.ALL_POSITIONS,
            ),
        )


def _unit_splice(
    root: nn.Module, address: str, sets: Mapping[str, Any] | None = None
) -> tuple[str, tuple[int, ...] | None]:
    """A one-site unit address split into its site address and explicit unit indices.

    A reference to an address book's named set (``@steer_units``) is followed through ``sets`` first, so a book entry
    gives the splice both its site and its units.
    """
    from venngram.address import Ref, Term, parse, to_string

    expr = parse(address)
    seen: set[str] = set()
    while isinstance(expr, Ref) and sets and expr.name in sets and expr.name not in seen:
        seen.add(expr.name)  # the book refuses reference cycles; this only keeps the walk finite
        expr = sets[expr.name]
    if not isinstance(expr, Term) or expr.units is None:
        return address, None
    if expr.point is None:
        raise ValueError(f"unit splice {address!r} must name a point")
    site = to_string(replace(expr, units=None))
    resolved = resolve_site(root, site, sets)
    layer = int(resolved.hook.split(".")[1])
    indices = expr.units.flat
    if expr.units.per_layer is not None:
        if set(expr.units.layers or ()) != {layer}:
            raise ValueError(f"unit splice {address!r} must name units of its one layer, {layer}")
        indices = dict(expr.units.per_layer)[layer]
    if indices is None or indices.indices is None or any(index < 0 for index in indices.indices):
        raise ValueError(f"unit splice {address!r} needs explicit nonnegative indices; its width is checked at forward")
    return site, tuple(indices.indices)


def _interventions(root: nn.Module, create: bool = False) -> nn.ModuleDict | None:
    held = root._modules.get(INTERVENTIONS_ATTR)
    if isinstance(held, nn.ModuleDict):
        return held
    if held is not None:
        raise AttributeError(f"{type(root).__name__}.{INTERVENTIONS_ATTR} is not an nn.ModuleDict")
    if not create:
        return None
    root.add_module(INTERVENTIONS_ATTR, held := nn.ModuleDict())
    return held


def _site_device(root: nn.Module, target: nn.Module) -> torch.device | None:
    """The device of the site's tensors, or of ``root``'s when the site holds none (a TransformerLens hook
    point)."""
    for module in (target, root):
        for t in (*module.parameters(), *module.buffers()):
            return t.device
    return None


# the role of a frozen intervention's tensors: `fitted` (computed in the run) or `artifact` (loaded from a source)
FrozenKind = Literal["fitted", "artifact"]

FROZEN_KINDS: tuple[FrozenKind, ...] = ("fitted", "artifact")


def attach_intervention(
    root: nn.Module,
    name: str,
    intervention: nn.Module,
    site: str,
    *,
    frozen: Literal[False] | FrozenKind = False,
    sets: Mapping[str, Any] | None = None,
) -> nn.Module:
    """Register ``intervention`` on ``root`` as ``interventions.<name>`` and splice it in at ``site``.

    The intervention rewrites the output of the module at ``site`` (the first element of a tuple output, as HF decoder
    layers return): the output becomes ``intervention(output)``. A site address that resolves to a module's input
    (a block's residual input, say) rewrites that input instead, before the module runs. Its parameters become
    ``root``'s (``interventions.<name>.<...>``), so they are saved in its state dict and reachable by its tunable view.
    :func:`intervention_roles` declares them ``intervention:<name>``, or the ``frozen`` role kind. The
    intervention moves to the site's device (a model placed by ``device_map`` is not moved again by the core loop), and
    keeps its dtype.

    Args:
        root: The module the intervention is registered on (an interpretune module is its view's root).
        name: The intervention's name: letters, digits, ``_`` and ``-``.
        intervention: An ``nn.Module`` mapping the site's activations to their rewritten value.
        site: Path, under ``root``, of the module whose output is rewritten, or a venngram site address selecting one
            site (``point:hook_resid_post & layers:13``), resolved on ``root``'s composition by
            :func:`~interpretune.tuning.sites.resolve_site`.
        frozen: Declare its parameters with a frozen role rather than ``intervention:<name>``, for an intervention
            applied but never trained. ``"fitted"`` for a value computed in this run (a mean difference, a fitted
            direction): finetuning-scheduler checkpoints it and never optimizes it, so a resumed run keeps it.
            ``"artifact"`` for a value loaded from a published or saved source: never checkpointed, because it is
            reloaded from that source, and promotable to ``latent:<name>``. ``False`` (the default) is tunable.
        sets: An address book's named sets (:func:`~interpretune.tuning.sites.book_sets`), when ``site`` references
            one (``@steer_site``).

    Returns:
        ``intervention``.

    Raises:
        ValueError: ``name`` is not a valid name or is already attached, ``frozen`` is neither ``False`` nor a frozen
            role kind (``True`` included: it does not say whether the value is saved), or ``root`` is a circuit-tracer
            composition whose forward never runs through ``site``, or a site address does not resolve to one site on
            this composition.
        AttributeError: the site's module does not exist under ``root``.
    """
    if not isinstance(name, str) or not _NAME_RE.fullmatch(name):
        raise ValueError(f"Intervention name {name!r} must be letters, digits, '_' and '-' only")
    if not isinstance(intervention, nn.Module):
        raise ValueError(f"{type(intervention).__name__} is not an nn.Module")
    if frozen is not False and frozen not in FROZEN_KINDS:
        raise ValueError(
            f"frozen={frozen!r} must be False, 'fitted' (a value computed in this run: checkpointed, never optimized)"
            " or 'artifact' (a value loaded from a published or saved source: reloaded, never checkpointed)"
        )
    held = _interventions(root, create=True)
    assert held is not None
    if name in held:
        raise ValueError(f"An intervention named {name!r} is already attached; detach it first")
    path, io = site, "output"
    resolved = None
    if is_site_address(site):
        site_address, units = _unit_splice(root, site, sets)
        if units is not None and (not isinstance(intervention, UnitIntervention) or intervention.unit_indices != units):
            raise ValueError(f"unit site {site!r} requires a UnitIntervention with units {units}")
        resolved = resolve_site(root, site_address, sets, passes=units is None)
        path, io = resolved.path, resolved.io
    path = registered_path(root, path)
    target = root.get_submodule(path)
    _require_reachable(root, "interventions", target)
    if (device := _site_device(root, target)) is not None:
        intervention.to(device=device)
    if resolved is not None and resolved.call_index is not None:
        handle = _attach_at_call(root, target, resolved, intervention)
    else:

        def rewrite(module: nn.Module, args: tuple[Any, ...], output: Any) -> Any:
            if _is_paused(intervention):
                return output
            return _with_first(output, intervention(_first(output)))

        def rewrite_input(module: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...] | None:
            if _is_paused(intervention):
                return None
            return (intervention(args[0]), *args[1:])

        if io == "input":
            handle = target.register_forward_pre_hook(_tagged(rewrite_input, intervention))
        else:
            handle = target.register_forward_hook(_tagged(rewrite, intervention))
    held[name] = intervention
    hooks: dict[str, Any] = root.__dict__.setdefault(_HOOKS_ATTR, {})
    sites: dict[str, tuple[str, Literal[False] | FrozenKind]] = root.__dict__.setdefault(_SITES_ATTR, {})
    hooks[name] = handle
    sites[name] = (site, frozen)
    root.__dict__.setdefault(_PLACED_ATTR, {})[name] = path
    return intervention


def _tagged(hook: Any, intervention: nn.Module) -> Any:
    setattr(hook, _HOOK_TAG, intervention)
    return hook


def _is_paused(intervention: nn.Module) -> bool:
    return id(intervention) in _PAUSED.get()


@contextmanager
def paused_interventions(interventions: Iterable[nn.Module]) -> Iterator[None]:
    """Run the enclosed forwards with ``interventions`` (attached with :func:`attach_intervention`) passing their
    activations through unedited.

    Their hooks still run, so an intervention bound to one call of a module keeps counting that module's calls.
    A one-position batch builds its prefix cache this way, without the edits that act at the read position
    (:mod:`interpretune.tuning.one_position`).
    """
    token = _PAUSED.set(_PAUSED.get() | {id(i) for i in interventions})
    try:
        yield
    finally:
        _PAUSED.reset(token)


def hooked_interventions(model: nn.Module) -> list[nn.Module]:
    """The interventions spliced into ``model``'s modules by :func:`attach_intervention`, from the hooks
    themselves, whichever root they were attached through.

    Each appears once, in module order.
    """
    found: dict[int, nn.Module] = {}
    for module in model.modules():
        for hooks in (module._forward_pre_hooks, module._forward_hooks):
            for hook in hooks.values():
                if (intervention := getattr(hook, _HOOK_TAG, None)) is not None:
                    found.setdefault(id(intervention), intervention)
    return list(found.values())


class _Handles:
    """Several hook handles removed as one."""

    def __init__(self, *handles: Any) -> None:
        self._handles = handles

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()


def _read_at(value: Any, path: tuple[Any, ...]) -> Any:
    """The part of a call's arguments or output that ``path`` names (venngram's ``ExecutionSite.path``)."""
    for step in path:
        value = value.select(step.axis, step.index) if hasattr(step, "axis") else value[step]
    return value


def _write_at(value: Any, path: tuple[Any, ...], new: torch.Tensor) -> Any:
    """``value`` with the part ``path`` names replaced by ``new``, out of place, so gradients reach both."""
    if not path:
        return new
    step, rest = path[0], path[1:]
    if hasattr(step, "axis"):
        return torch.select_scatter(
            value, _write_at(value.select(step.axis, step.index), rest, new), step.axis, step.index
        )
    if isinstance(value, (tuple, list)):
        items = list(value)
        items[step] = _write_at(items[step], rest, new)
        return tuple(items) if isinstance(value, tuple) else items
    raise ValueError(f"cannot write through step {step!r} into a {type(value).__name__}")


def _attach_at_call(root: nn.Module, target: nn.Module, resolved: Any, intervention: nn.Module) -> _Handles:
    """Hook ``target`` so ``intervention`` edits only its ``resolved.call_index``-th call in each forward.

    The count restarts when the model the component map describes begins a forward, so each forward is one pass through
    the map's timeline. Gradient checkpointing is refused at that point: recomputing a checkpointed segment calls its
    modules again during the backward pass, outside the forward's call order, so the recomputed call would not be edited
    and its gradient would be the unedited model's.
    """
    model = root.get_submodule(registered_path(root, resolved.model_path))
    calls = {"n": 0}
    index, read_path = resolved.call_index, resolved.read_path

    def restart(module: nn.Module, args: tuple[Any, ...]) -> None:
        if getattr(module, "is_gradient_checkpointing", False) and torch.is_grad_enabled():
            raise RuntimeError(
                f"An intervention bound to one call of {resolved.path} (call {index}) cannot run under gradient "
                "checkpointing: recomputation calls the module again outside the forward's call order"
            )
        calls["n"] = 0

    def this_call() -> bool:
        n = calls["n"]
        calls["n"] = n + 1
        return n == index

    def rewrite(module: nn.Module, args: tuple[Any, ...], output: Any) -> Any:
        if not this_call() or _is_paused(intervention):
            return output
        return _write_at(output, read_path, intervention(_read_at(output, read_path)))

    def rewrite_input(module: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...] | None:
        if not this_call() or _is_paused(intervention):
            return None
        return _write_at(args, read_path, intervention(_read_at(args, read_path)))

    reset = model.register_forward_pre_hook(restart)
    if resolved.io == "input":
        return _Handles(reset, target.register_forward_pre_hook(_tagged(rewrite_input, intervention)))
    return _Handles(reset, target.register_forward_hook(_tagged(rewrite, intervention)))


def detach_intervention(root: nn.Module, name: str) -> nn.Module:
    """Remove the intervention ``name`` from ``root`` and its site's forward pass.

    Returns:
        The detached intervention.

    Raises:
        KeyError: no intervention of that name is attached.
    """
    held = _interventions(root)
    if held is None or name not in held:
        raise KeyError(f"No intervention named {name!r} is attached")
    root.__dict__.get(_HOOKS_ATTR, {}).pop(name).remove()
    root.__dict__.get(_SITES_ATTR, {}).pop(name, None)
    root.__dict__.get(_PLACED_ATTR, {}).pop(name, None)
    intervention = held[name]
    del held[name]
    return intervention


def intervention_sites(root: nn.Module) -> Mapping[str, str]:
    """The site of each intervention attached to ``root``, by name."""
    return {name: site for name, (site, _) in root.__dict__.get(_SITES_ATTR, {}).items()}


def intervention_placements(root: nn.Module) -> dict[str, str]:
    """Where ``root``'s view places each attached intervention: its module (``interventions.<name>``) by the module
    path, under ``root``, of the module whose input or output it rewrites (its resolved site).

    Interventions are registered beside the model, so venngram's view takes this mapping (``attached``) to give their
    tensors the layer and component of the module they are spliced at.
    """
    return {f"{INTERVENTIONS_ATTR}.{name}": path for name, path in root.__dict__.get(_PLACED_ATTR, {}).items()}


def intervention_roles(root: nn.Module) -> dict[str, str]:
    """The role of every attached intervention's parameters and buffers, by their names under ``root``."""
    held = _interventions(root)
    if held is None:
        return {}
    sites = root.__dict__.get(_SITES_ATTR, {})
    roles: dict[str, str] = {}
    for name, intervention in held.items():
        _, frozen = sites[name]
        role = frozen or f"intervention:{name}"
        tensors = [*intervention.named_parameters(), *intervention.named_buffers()]
        roles.update({f"{INTERVENTIONS_ATTR}.{name}.{n}": role for n, _ in tensors})
    return roles


def intervention_role_addresses(root: nn.Module) -> dict[str, str]:
    """The roles of :func:`intervention_roles`, declared by address: each role mapped to the interventions it
    covers (``{"intervention:steer": "module:interventions.steer"}``), as venngram views take them (``roles=``)."""
    from interpretune.tuning.views import merge_roles, module_address

    held = _interventions(root)
    if held is None:
        return {}
    sites = root.__dict__.get(_SITES_ATTR, {})
    declared = []
    for name, intervention in held.items():
        if [*intervention.parameters(), *intervention.buffers()]:  # venngram refuses an address that selects nothing
            declared.append({sites[name][1] or f"intervention:{name}": module_address(f"{INTERVENTIONS_ATTR}.{name}")})
    return merge_roles(*declared)


@dataclass(frozen=True, kw_only=True)
class InterventionCfg:
    """A trainable intervention declared in a module's configuration, attached once the module's model is built.

    Args:
        name: The intervention's name (``interventions.<name>``).
        site: Path, under the module, of the module whose output it rewrites, or a venngram site address
            (``point:hook_resid_post & layers:13``), which may reference a named set of ``book`` (``@steer_site``).
            Explicit ``units`` on an address allocate one learned value per selected unit, as a
            :class:`UnitIntervention`.
        op: The op it applies (:data:`TRAINABLE_OPS`): ``add`` (a steering vector, the default), ``scale`` or
            ``low_rank_affine``.
        shape: The operand's shape (an ``int``, or a list or tuple of them). Defaults to the model's hidden size
            (``config.hidden_size`` of an HF or nnsight model, ``cfg.d_model`` of a TransformerLens one): one vector
            over a residual-stream site. ``low_rank_affine`` needs its ``down`` factor's shape, ``[width, rank]``.
        scale_factor: A fixed multiplier on the operand.
        book: The address book whose named sets ``site`` references: a local path to a book document, or a venngram
            store reference to a published one, so one shared book names the site on every backend.
        copies: Independent copies of the operand trained together in one pass (:class:`OpIntervention`'s
            ``copies``). A unit intervention takes one copy.

    A configured intervention's operand starts where its op is the identity and is tunable (``intervention:<name>``).
    A frozen one would be a no-op, so there is no ``frozen`` setting: a later stage holds a trained operand fixed with
    ``refreeze``, and a precomputed one is attached in code (``attach_intervention(..., frozen="artifact")``, or
    ``"fitted"`` for a value computed in the run).
    """

    name: str
    site: str
    op: str = "add"
    shape: int | tuple[int, ...] | None = None
    scale_factor: float = 1.0
    book: str | None = None
    copies: int = 1

    def __post_init__(self) -> None:
        # a YAML list arrives as a list; the operand's shape is a tuple
        if isinstance(self.shape, list):
            object.__setattr__(self, "shape", tuple(self.shape))


def as_intervention_cfg(entry: InterventionCfg | Mapping[str, Any]) -> InterventionCfg:
    """An :class:`InterventionCfg` from itself or from the mapping a YAML configuration gives.

    jsonargparse types ``tuning_interventions`` when it parses ``ITConfig`` itself, but a configuration synthesized by
    auto-composition (a TransformerLens or SAE Lens composition) is built from mappings, which arrive untyped.
    """
    if isinstance(entry, InterventionCfg):
        return entry
    if isinstance(entry, Mapping):
        return InterventionCfg(**entry)
    raise TypeError(f"An intervention configuration must be an InterventionCfg or a mapping, got {entry!r}")


def _model_hidden_size(root: nn.Module) -> int | None:
    model = getattr(root, "model", None)
    for cfg_attr, size_attr in (("config", "hidden_size"), ("cfg", "d_model")):
        size = getattr(getattr(model, cfg_attr, None), size_attr, None)
        if isinstance(size, int):
            return size
    return None


def attach_configured_interventions(
    root: nn.Module, cfgs: Sequence[InterventionCfg | Mapping[str, Any]]
) -> list[nn.Module]:
    """Build and attach each configured intervention (an :class:`InterventionCfg` or its mapping) in order.

    Returns:
        The attached interventions.

    Raises:
        ValueError: an op is not one a trainable intervention applies, or no shape is given and the model's hidden size
            cannot be read.
        TypeError: an entry is neither an :class:`InterventionCfg` nor a mapping.
    """
    attached = []
    books: dict[str, dict[str, Any]] = {}  # each book is read once, however many interventions it serves
    for cfg in map(as_intervention_cfg, cfgs):
        sets = None
        if cfg.book is not None:
            if cfg.book not in books:
                books[cfg.book] = book_sets(cfg.book, root)
            sets = books[cfg.book]
        units = _unit_splice(root, cfg.site, sets)[1] if is_site_address(cfg.site) else None
        if units is not None:
            if cfg.copies != 1:
                raise ValueError(
                    f"unit intervention {cfg.name!r} sets copies={cfg.copies}; copies apply to a whole-site operand "
                    "(OpIntervention), not to a unit intervention"
                )
            if cfg.shape is not None and cfg.shape not in (len(units), (len(units),)):
                raise ValueError(f"unit intervention {cfg.name!r} has {len(units)} units, not shape {cfg.shape!r}")
            intervention = UnitIntervention(cfg.op, units, scale_factor=cfg.scale_factor)
            attached.append(attach_intervention(root, cfg.name, intervention, cfg.site, sets=sets))
            continue
        shape = cfg.shape if cfg.shape is not None else _model_hidden_size(root)
        if shape is None:
            raise ValueError(f"Intervention {cfg.name!r} needs a `shape`: the model's hidden size is not readable")
        intervention = OpIntervention(cfg.op, shape, scale_factor=cfg.scale_factor, copies=cfg.copies)
        attached.append(attach_intervention(root, cfg.name, intervention, cfg.site, sets=sets))
    return attached


# Training several copies in one pass. With the base frozen, copy k's loss reads only its own rows, so the gradient of
# the summed per-copy losses with respect to copy k is copy k's own; what would couple the copies is a thawed shared
# tensor, a loss or clip normalized over the whole batch, or an optimizer whose update reads more than one element.

#: Optimizers whose update is elementwise, so one optimizer over stacked copies steps each copy as its own would.
#: A factored or layer-wise optimizer (Adafactor, LAMB, LARS, Shampoo) shares a statistic across the copy axis.
ELEMENTWISE_OPTIMIZERS: frozenset[str] = frozenset({"SGD", "Adam", "AdamW", "RMSprop", "Adagrad"})


def _copies_interventions(root: nn.Module) -> dict[str, OpIntervention]:
    held = _interventions(root)
    if held is None:
        return {}
    return {name: m for name, m in held.items() if isinstance(m, OpIntervention) and m.copies > 1}


def intervention_copies(root: nn.Module) -> int:
    """The number of copies ``root``'s attached interventions train in one pass: ``1`` when none has copies.

    Raises:
        ValueError: two attached interventions declare different numbers of copies, so a row's copy index would mean
            different fits to each.
    """
    counts = {name: m.copies for name, m in _copies_interventions(root).items()}
    if len(set(counts.values())) > 1:
        raise ValueError(f"attached interventions declare different numbers of copies: {counts}")
    return next(iter(counts.values()), 1)


def bind_rows(
    root: nn.Module, *, row_positions: Sequence[int] | None = None, row_copies: Sequence[int] | None = None
) -> None:
    """Bind the next forward's rows on every attached :class:`OpIntervention`: the position each row is edited at
    (``None``: every position) and, for an intervention with copies, the copy each row trains.

    Both are set on every call, so a training step calls it once per batch with what that batch carries.

    Raises:
        ValueError: ``row_copies`` is given but no attached intervention has copies.
    """
    copied = _copies_interventions(root)
    if row_copies is not None and not copied:
        raise ValueError("row_copies was given, but no attached intervention trains more than one copy")
    held = _interventions(root)
    for intervention in held.values() if held is not None else ():
        if isinstance(intervention, OpIntervention):
            intervention.row_positions = None if row_positions is None else tuple(row_positions)
            if intervention.copies > 1:
                intervention.row_copies = None if row_copies is None else tuple(int(c) for c in row_copies)


def per_copy_loss(
    row_losses: torch.Tensor,
    row_copies: Sequence[int] | torch.Tensor,
    copies: int,
    *,
    row_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The sum over copies of each copy's mean loss, and the per-copy losses.

    The gradient of the sum with respect to copy $k$ is the gradient of copy $k$'s mean, which is what a fit of that
    copy alone would step on. A mean over the whole batch instead would weight each copy by its share of the rows.

    Args:
        row_losses: One loss per batch row, ``(batch,)``.
        row_copies: The copy each row trains.
        copies: The number of copies.
        row_weights: Optional per-row weights (a row's token count, say), when a single fit's loss is a weighted mean
            over rows rather than a plain one.

    Returns:
        The summed loss to call ``backward()`` on, and the ``(copies,)`` per-copy losses, for logging.

    Raises:
        ValueError: the shapes disagree, or a copy has no row in the batch (its separate fit would have stepped on
            rows this batch does not carry).
    """
    if row_losses.ndim != 1:
        raise ValueError(f"row_losses must be one loss per row, (batch,), got shape {tuple(row_losses.shape)}")
    index = torch.as_tensor(row_copies, device=row_losses.device, dtype=torch.long)
    rows = _check_row_copies(index.tolist(), copies, row_losses.shape[0])
    if missing := sorted(set(range(copies)) - set(rows)):
        raise ValueError(f"copies {missing} have no row in this batch, so their fits would not step on it")
    weights = torch.ones_like(row_losses) if row_weights is None else row_weights.to(row_losses)
    if weights.shape != row_losses.shape:
        raise ValueError(f"row_weights has shape {tuple(weights.shape)}, not the rows' {tuple(row_losses.shape)}")
    totals = torch.zeros(copies, dtype=row_losses.dtype, device=row_losses.device)
    per_copy = totals.index_add(0, index, row_losses * weights) / totals.index_add(0, index, weights)
    return per_copy.sum(), per_copy


def _copy_params(root: nn.Module) -> list[tuple[str, nn.Parameter]]:
    copies = intervention_copies(root)
    params = []
    for name, intervention in _copies_interventions(root).items():
        for pname, param in intervention.named_parameters():
            if param.ndim == 0 or param.shape[0] != copies:
                raise ValueError(
                    f"interventions.{name}.{pname} has shape {tuple(param.shape)}, without a leading copy axis of "
                    f"{copies}, so it cannot be clipped or split per copy"
                )
            params.append((f"{INTERVENTIONS_ATTR}.{name}.{pname}", param))
    return params


def clip_grad_norm_per_copy(root: nn.Module, max_norm: float, norm_type: float = 2.0) -> torch.Tensor:
    """Clip each copy's gradient by that copy's own norm, as ``torch.nn.utils.clip_grad_norm_`` clips one fit's.

    A copy's norm is taken over its slice of every copies operand attached to ``root``, as a fit of that copy alone
    would take it over all its trainable tensors. Call it between ``backward()`` and the optimizer step: in a module's
    ``on_before_optimizer_step`` hook, which the core loop and Lightning both call there. A global clip would scale
    every copy by the norm of all of them, coupling fits that are independent.

    Returns:
        The ``(copies,)`` per-copy norms before clipping.
    """
    copies = intervention_copies(root)
    grads = [p.grad for _, p in _copy_params(root) if p.grad is not None]
    if not grads:
        return torch.zeros(copies)
    norms = torch.stack(
        [
            torch.linalg.vector_norm(
                torch.stack([torch.linalg.vector_norm(g[copy], norm_type) for g in grads]), norm_type
            )
            for copy in range(copies)
        ]
    )
    coef = torch.clamp(max_norm / (norms + 1e-6), max=1.0)
    for g in grads:
        g.mul_(coef.to(g).reshape(-1, *([1] * (g.ndim - 1))))
    return norms


def require_copies_exact(root: nn.Module, optimizers: Sequence[Any] = ()) -> None:
    """Refuse a training setup in which copies attached to ``root`` would not train as their separate fits would.

    A no-op when no attached intervention has copies.

    Raises:
        ValueError: a trainable tensor is not a copies operand (a base tensor or a single-copy intervention, which
            every copy would share), or an optimizer is not one whose update is elementwise
            (:data:`ELEMENTWISE_OPTIMIZERS`).
    """
    if intervention_copies(root) == 1:
        return
    own = {id(p) for _, p in _copy_params(root)}
    shared = [name for name, p in root.named_parameters() if p.requires_grad and id(p) not in own]
    if shared:
        listed = ", ".join(shared[:5]) + (f" and {len(shared) - 5} more" if len(shared) > 5 else "")
        raise ValueError(
            f"copies train together only over a frozen base, but {listed} would also train, shared by every copy; "
            "freeze them, or fit them separately"
        )
    for optimizer in optimizers:
        if type(optimizer).__name__ not in ELEMENTWISE_OPTIMIZERS or type(optimizer).__module__.split(".")[0] != (
            "torch"
        ):
            raise ValueError(
                f"{type(optimizer).__module__}.{type(optimizer).__name__} is not an optimizer whose update is known to "
                f"be elementwise, so stacked copies may share its statistics; use one of torch.optim's "
                f"{', '.join(sorted(ELEMENTWISE_OPTIMIZERS))}"
            )


def split_copies(root: nn.Module, name: str) -> list[OpIntervention]:
    """Each copy of the attached intervention ``name`` as its own single-copy :class:`OpIntervention`.

    Each holds that copy's trained operand (detached), with the same op and scale factor, so whatever exports one
    intervention exports each copy as its own artifact, with no copy axis in its format.

    Raises:
        KeyError: no intervention of that name is attached.
        ValueError: it does not have copies.
    """
    held = _interventions(root)
    if held is None or name not in held:
        raise KeyError(f"No intervention named {name!r} is attached")
    intervention = held[name]
    if not isinstance(intervention, OpIntervention) or intervention.copies == 1:
        raise ValueError(f"intervention {name!r} has one copy; there is nothing to split")
    operands = intervention.operand().detach()
    singles = []
    for copy in range(intervention.copies):
        single = OpIntervention(intervention.op, tuple(operands.shape[1:]), scale_factor=intervention.scale_factor)
        assert isinstance(single.operand, LearnedOperand)
        with torch.no_grad():
            single.operand.value.copy_(operands[copy])
        singles.append(single)
    return singles


def _stack_fit_batches(batches: Sequence[Any], copy_key: str) -> dict[str, Any]:
    """One batch from one batch per fit: tensors concatenated along rows, lists joined, the copy of each row added."""
    keys = set(batches[0]) if isinstance(batches[0], Mapping) else None
    if keys is None or any(not isinstance(b, Mapping) or set(b) != keys for b in batches):
        raise ValueError("each fit's loader must yield mappings with the same keys, to stack them into one batch")
    if copy_key in keys:
        raise ValueError(f"the fits' batches already carry {copy_key!r}; choose another `copy_key`")
    stacked: dict[str, Any] = {}
    sizes: list[int] | None = None
    for key in sorted(keys):
        values = [b[key] for b in batches]
        if all(isinstance(v, torch.Tensor) and v.ndim >= 1 for v in values):
            if len({tuple(v.shape[1:]) for v in values}) > 1:
                shapes = [tuple(v.shape) for v in values]
                raise ValueError(
                    f"{key!r} has shapes {shapes} across the fits; rows stack only when every axis but the first "
                    "agrees, so pad every fit's sequences to one fixed length"
                )
            stacked[key] = torch.cat(values)
            sizes = sizes or [v.shape[0] for v in values]
        elif all(isinstance(v, (list, tuple)) for v in values):
            stacked[key] = [item for v in values for item in v]
        elif all(v == values[0] for v in values[1:]):
            stacked[key] = values[0]
        else:
            raise ValueError(f"{key!r} differs across the fits' batches and is neither a tensor nor a list of rows")
    if sizes is None:
        raise ValueError("the fits' batches hold no tensor with a row axis, so their rows cannot be counted")
    stacked[copy_key] = torch.cat([torch.full((n,), copy, dtype=torch.long) for copy, n in enumerate(sizes)])
    return stacked


class ZippedFitLoaders:
    """One loader per fit, yielding one batch per step that stacks a batch from each, for copies trained together.

    Each fit's loader is iterated on its own and restarted when it runs out, independently of the others and of this
    loader's epochs, so copy $k$ sees exactly the batches its fit alone would see, step by step: give each loader its
    fit's rows and its own seeded generator. The stacked batch carries the copy of each row under ``copy_key``, for
    :func:`bind_rows` and :func:`per_copy_loss`.

    The copies agree with separate fits per optimizer step. Anything paced by epochs (an epoch-interval lr schedule,
    an epoch-end transition, an accumulation window cut short at an epoch's end) follows this loader's epochs instead,
    and stochastic layers (dropout) draw from one random stream for the stacked rows: for exact agreement, pace a fit
    by steps and run the frozen model without dropout.

    Args:
        loaders: Each fit's loader, in copy order, yielding mappings with the same keys.
        copy_key: The key of the per-row copy index in each stacked batch.
        steps: Batches per epoch of this loader; by default the longest fit loader's length.

    Raises:
        ValueError: fewer than two loaders are given.
    """

    def __init__(self, loaders: Sequence[Any], *, copy_key: str = "copy_index", steps: int | None = None) -> None:
        if len(loaders) < 2:
            raise ValueError(f"zipping fits needs at least two loaders, got {len(loaders)}")
        self.loaders = list(loaders)
        self.copy_key = copy_key
        self.steps = steps
        self._iters: list[Any] = [None] * len(self.loaders)

    def __len__(self) -> int:
        return self.steps if self.steps is not None else max(len(loader) for loader in self.loaders)

    def _next(self, copy: int) -> Any:
        for restarted in (False, True):
            if restarted or self._iters[copy] is None:
                self._iters[copy] = iter(self.loaders[copy])
            try:
                return next(self._iters[copy])
            except StopIteration:
                continue
        raise ValueError(f"the loader of copy {copy} yields no batch")

    def __iter__(self):
        for _ in range(len(self)):
            yield _stack_fit_batches([self._next(copy) for copy in range(len(self.loaders))], self.copy_key)

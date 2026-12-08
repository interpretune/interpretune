r"""``low_rank_affine``: an edit that depends on its input, $x + s \odot ((((x - m) \oslash s) A) B) + b$ on each
position's row, applied through the shared op math and trained through the tuning seam.

venngram defines the op (``venngram.ops.OPS``, with its ``low_rank_map`` operand kind) and ships its conformance
vectors. They are read from the installed package here, never copied, so a venngram release that changes the op's
meaning fails this module instead of leaving a stale copy green.

Each refusal is paired with a case that passes, so a refusal cannot pass because everything is refused.
"""

from __future__ import annotations

from functools import partial

import pytest
import torch
from torch import nn

from interpretune.analysis.backends import InterventionSpec, LowRankMap, apply_intervention, apply_op
from interpretune.analysis.backends import ops as op_registry
from interpretune.analysis.backends.interventions import build_intervention_dict
from interpretune.tuning.interventions import (
    InterventionCfg,
    LearnedLowRankMap,
    OpIntervention,
    UnitIntervention,
    attach_configured_interventions,
    attach_intervention,
    bind_rows,
    intervention_roles,
)

OP = "low_rank_affine"
BATCH, SEQ, D, R = 2, 5, 6, 3
LAST = 3  # not the final index: left padding makes the last real token an argument, not a shape
ROWS = (3, 0)
HOOK = "blocks.0.hook_resid_post"


def _activation(seed: int = 0) -> torch.Tensor:
    return torch.randn(BATCH, SEQ, D, generator=torch.Generator().manual_seed(seed))


def _map(seed: int = 1, *, normalized: bool = True, requires_grad: bool = False) -> LowRankMap:
    g = torch.Generator().manual_seed(seed)
    parts = {"down": torch.randn(D, R, generator=g), "up": torch.randn(R, D, generator=g)}
    parts["bias"] = torch.randn(D, generator=g)
    if normalized:
        parts["mean"] = torch.randn(D, generator=g)
        parts["scale"] = 0.5 + torch.rand(D, generator=g)  # bounded away from zero: it divides the activation
    if requires_grad:
        parts = {name: part.requires_grad_() for name, part in parts.items()}
    return LowRankMap(**parts)


def _spec(operand, scope: str = "all_positions", **fields) -> InterventionSpec:
    return InterventionSpec(operand, op=OP, position_scope=scope, **fields)


def _changed(before: torch.Tensor, after: torch.Tensor) -> list[tuple[int, ...]]:
    """The positions each row's activation moved at."""
    moved = (after - before).abs().sum(-1) > 0
    return [tuple(torch.nonzero(moved[row]).flatten().tolist()) for row in range(before.shape[0])]


def _evaluate(case, *, drop_bias: bool = False) -> dict[str, list[float]]:
    """A venngram op case evaluated through ``apply_op``, in float64 for the vectors' tolerance."""
    inputs = case.inputs
    d, r = (int(size) for size in inputs["shape"])

    shapes = {"down": (d, r), "up": (r, d), "bias": (d,), "mean": (d,), "scale": (d,)}
    parts = {
        name: torch.tensor(inputs[name], dtype=torch.float64).reshape(shape)
        for name, shape in shapes.items()
        if name in inputs and not (drop_bias and name == "bias")
    }
    x = torch.tensor(inputs["x"], dtype=torch.float64).reshape(1, d).requires_grad_()
    lrm = LowRankMap(**parts)
    y = apply_op(x, _spec(lrm))
    out = {"value": y.detach().reshape(-1).tolist()}
    if "g" in inputs:
        (grad_x,) = torch.autograd.grad(y, x, torch.tensor(inputs["g"], dtype=torch.float64).reshape(1, d))
        out["grad_x"] = grad_x.reshape(-1).tolist()
    return out


class TestVenngramsConformanceVectors:
    def test_the_installed_venngram_declares_the_op_and_ships_its_five_vectors(self):
        from venngram.ops import OPS, op_cases

        spec = OPS[OP]
        assert spec.operand == ("low_rank_map",) and spec.targets == ("activation",) and spec.value == "none"
        assert len(op_cases(OP)) == 5, [case.name for case in op_cases(OP)]

    def test_apply_op_meets_every_vector(self):
        from venngram.ops import check_ops

        assert check_ops(_evaluate, op=OP) == []

    def test_the_vectors_fail_an_executor_that_drops_the_bias(self):
        """Positive control: the check above can fail, so its empty list is agreement, not a check that never ran."""
        from venngram.ops import check_ops, op_cases

        failures = check_ops(partial(_evaluate, drop_bias=True), op=OP)
        with_bias = {case.name for case in op_cases(OP) if "bias" in case.inputs}
        assert with_bias and {failure.split(":")[0] for failure in failures} == with_bias


class TestTheExecutor:
    def test_it_is_a_core_executor(self):
        assert op_registry.executor_record(OP).source == "core"
        assert OP in op_registry.registered_ops()

    def test_it_is_out_of_place_shape_preserving_and_differentiable_in_the_activation_and_every_part(self):
        x = _activation().requires_grad_()
        lrm = _map(requires_grad=True)
        before = {"x": x.detach().clone(), **{n: p.detach().clone() for n, p in lrm.parts().items()}}
        y = apply_op(x, _spec(lrm))
        assert y.shape == x.shape
        assert torch.equal(x.detach(), before["x"]) and all(
            torch.equal(p.detach(), before[n]) for n, p in lrm.parts().items()
        )
        weights = torch.randn(y.shape, generator=torch.Generator().manual_seed(9))
        grads = torch.autograd.grad((y * weights).sum(), (x, *lrm.parts().values()))
        assert all(grad.abs().sum() > 0 for grad in grads)

    def test_its_gradients_match_finite_differences(self):
        g = torch.Generator().manual_seed(4)
        x = torch.randn(2, 3, 4, generator=g, dtype=torch.float64)
        parts = (
            torch.randn(4, 2, generator=g, dtype=torch.float64),
            torch.randn(2, 4, generator=g, dtype=torch.float64),
            torch.randn(4, generator=g, dtype=torch.float64),
            torch.randn(4, generator=g, dtype=torch.float64),
            0.5 + torch.rand(4, generator=g, dtype=torch.float64),
        )
        inputs = tuple(t.requires_grad_() for t in (x, *parts))
        assert torch.autograd.gradcheck(lambda x, *map_parts: apply_op(x, _spec(LowRankMap(*map_parts))), inputs)

    def test_without_normalization_it_is_x_plus_xab_plus_b(self):
        x, lrm = _activation(), _map(normalized=False)
        torch.testing.assert_close(apply_op(x, _spec(lrm)), x + (x @ lrm.down) @ lrm.up + lrm.bias)

    def test_a_zero_up_factor_and_no_bias_leave_the_activation_exactly(self):
        x, lrm = _activation(), _map()
        identity = LowRankMap(lrm.down, torch.zeros(R, D), mean=lrm.mean, scale=lrm.scale)
        assert torch.equal(apply_op(x, _spec(identity)), x)

    def test_its_parts_follow_the_activations_dtype(self):
        x = _activation().to(torch.float64)
        assert apply_op(x, _spec(_map())).dtype == torch.float64


class TestPositionScopes:
    def test_every_position_in_place_matches_the_differentiable_path(self):
        x, lrm = _activation(), _map()
        out_of_place = apply_op(x, _spec(lrm))
        torch.testing.assert_close(apply_intervention(x.clone(), _spec(lrm), last_pos=LAST), out_of_place)
        assert _changed(x, out_of_place) == [tuple(range(SEQ))] * BATCH

    def test_last_token_edits_the_last_real_position_alone(self):
        x, lrm = _activation(), _map()
        after = apply_intervention(x.clone(), _spec(lrm, "last_token"), last_pos=LAST)
        assert _changed(x, after) == [(LAST,)] * BATCH
        torch.testing.assert_close(after[:, LAST], apply_op(x[:, LAST], _spec(lrm)))

    def test_one_position_per_row_edits_each_row_at_its_own_position_on_both_paths(self):
        x, lrm = _activation(), _map()
        spec = _spec(lrm, "positions", row_positions=ROWS)
        y = apply_op(x, spec)
        assert _changed(x, y) == [(3,), (0,)]
        torch.testing.assert_close(y, apply_intervention(x.clone(), spec, last_pos=LAST))
        torch.testing.assert_close(y[[0, 1], list(ROWS)], apply_op(x[[0, 1], list(ROWS)], _spec(lrm)))

    def test_the_map_is_trained_by_the_edited_positions_alone(self):
        lrm = _map(requires_grad=True)
        x = _activation().requires_grad_()
        y = apply_op(x, _spec(lrm, "positions", row_positions=ROWS))
        untouched = y[0, 1].sum() + y[1, 4].sum()
        grads = torch.autograd.grad(untouched, tuple(lrm.parts().values()), retain_graph=True)
        assert all(torch.equal(grad, torch.zeros_like(grad)) for grad in grads)
        edited = y[0, 3].sum() + y[1, 0].sum()
        grads = torch.autograd.grad(edited, tuple(lrm.parts().values()), retain_graph=True)
        assert all(grad.abs().sum() > 0 for grad in grads)
        # an unedited position passes its gradient through unchanged
        (grad_x,) = torch.autograd.grad(untouched, x)
        assert torch.equal(grad_x[0, 1], torch.ones(D)) and torch.equal(grad_x[0, 3], torch.zeros(D))

    def test_a_backend_payload_keeps_the_map_through_canonicalization(self):
        lrm = _map()
        for spec in (_spec(lrm), _spec(lrm, "last_token"), _spec(lrm, "positions", row_positions=ROWS)):
            (canonical,) = build_intervention_dict({HOOK: spec}, {HOOK: [HOOK]}, {HOOK: (D,)})[HOOK]
            assert canonical.intervention_tensor is lrm and canonical.row_positions == spec.row_positions
        mapping = {"op": OP, "intervention_tensor": lrm, "position_scope": "all_positions"}
        (canonical,) = build_intervention_dict({HOOK: mapping}, {HOOK: [HOOK]}, {HOOK: (D,)})[HOOK]
        assert canonical.intervention_tensor is lrm and canonical.op == OP


class TestRefusals:
    @pytest.mark.parametrize(
        "fields, match",
        [
            pytest.param({"scale_factor": 2.0}, "takes no scale_factor", id="scale-factor"),
            pytest.param({"unit_indices": (0, 1)}, "not on unit_indices", id="units"),
            pytest.param({"position_scope": "positions", "positions": (1, 3)}, "`positions` list", id="positions"),
            pytest.param(
                {"position_scope": "positions", "positions": (1,), "operand_per_row": True},
                "`positions` list",
                id="operand-per-row",
            ),
        ],
    )
    def test_a_field_the_op_does_not_take_is_refused_by_name_before_anything_moves(self, fields, match):
        x = _activation()
        before = x.clone()
        spec = _spec(_map())._replace(**fields)
        with pytest.raises(ValueError, match=match):
            apply_intervention(x, spec, last_pos=LAST)
        with pytest.raises(ValueError, match=match):
            build_intervention_dict({HOOK: spec}, {HOOK: [HOOK]}, {HOOK: (D,)})
        assert torch.equal(x, before)

    def test_the_differentiable_path_refuses_a_scope_it_cannot_place(self):
        with pytest.raises(ValueError, match="edits every position"):
            apply_op(_activation(), _spec(_map(), "last_token"))
        with pytest.raises(ValueError, match="takes no scale_factor"):
            apply_op(_activation(), _spec(_map(), scale_factor=0.5))

    def test_a_tensor_operand_and_a_map_on_another_op_are_refused_by_name(self):
        x = _activation()
        with pytest.raises(ValueError, match=r"takes a LowRankMap operand .* got a Tensor of shape \(6,\)"):
            apply_op(x, _spec(torch.ones(D)))
        with pytest.raises(ValueError, match="takes a LowRankMap operand"):
            build_intervention_dict({HOOK: _spec(torch.ones(D))}, {HOOK: [HOOK]}, {HOOK: (D,)})
        on_add = InterventionSpec(_map(), op="add", position_scope="all_positions")
        with pytest.raises(ValueError, match="op 'add' takes a tensor operand; a LowRankMap is the operand of"):
            apply_op(x, on_add)
        with pytest.raises(ValueError, match="op 'add' takes a tensor operand"):
            apply_intervention(x.clone(), on_add._replace(position_scope="last_token"), last_pos=LAST)
        with pytest.raises(ValueError, match="op 'add' takes a tensor operand"):
            build_intervention_dict({HOOK: on_add}, {HOOK: [HOOK]}, {HOOK: (D,)})

    def test_a_map_of_another_width_is_refused_by_name(self):
        wide = LowRankMap(torch.zeros(D + 1, R), torch.zeros(R, D + 1))
        with pytest.raises(ValueError, match=r"maps a last axis of width 7, and the region's is 6"):
            apply_op(_activation(), _spec(wide))
        with pytest.raises(ValueError, match=rf"hook '{HOOK}': op 'low_rank_affine' maps a last axis of width 7"):
            build_intervention_dict({HOOK: _spec(wide)}, {HOOK: [HOOK]}, {HOOK: (D,)})

    @pytest.mark.parametrize(
        "parts, match",
        [
            pytest.param({"down": torch.zeros(D, R), "up": torch.zeros(D, R)}, "shapes are", id="up-not-transposed"),
            pytest.param({"down": torch.zeros(D), "up": torch.zeros(D)}, "shapes are", id="down-a-vector"),
            pytest.param(
                {"down": torch.zeros(D, R), "up": torch.zeros(R, D), "bias": torch.zeros(R)}, "shapes are", id="bias"
            ),
            pytest.param(
                {"down": torch.zeros(D, R), "up": torch.zeros(R, D), "scale": torch.ones(D, 1)},
                "shapes are",
                id="scale",
            ),
            pytest.param({"down": [[0.0] * R] * D, "up": torch.zeros(R, D)}, r"\['down'\] are not", id="a-list"),
        ],
    )
    def test_a_malformed_map_is_refused_by_name(self, parts, match):
        with pytest.raises(ValueError, match=match):
            LowRankMap(**parts)
        LowRankMap(torch.zeros(D, R), torch.zeros(R, D), torch.zeros(D), torch.zeros(D), torch.ones(D))


class Root(nn.Module):
    """An interpretune-module stand-in whose blocks keep a sequence axis."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.model = nn.ModuleDict({"blocks": nn.ModuleList([nn.Linear(D, D), nn.Linear(D, D)])})
        self.head = nn.Linear(D, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.model["blocks"]:
            x = torch.relu(block(x))
        return self.head(x)

    def tunable_roles(self) -> dict[str, str]:
        return {}


class TestTheTrainableOperand:
    def test_it_starts_at_the_identity_edit(self):
        edit = OpIntervention(OP, (D, R))
        operand = edit.operand
        assert isinstance(operand, LearnedLowRankMap)
        assert operand.down.shape == (D, R) and operand.up.shape == (R, D) and operand.bias is not None
        assert torch.equal(operand.up, torch.zeros(R, D)) and torch.equal(operand.bias, torch.zeros(D))
        assert operand.down.abs().max() <= D**-0.5 and operand.down.abs().sum() > 0
        x = _activation()
        assert torch.equal(edit(x), x)

    def test_the_first_gradient_reaches_up_and_bias_and_a_step_moves_the_edit(self):
        torch.manual_seed(0)
        edit = OpIntervention(OP, (D, R))
        operand = edit.operand
        assert isinstance(operand, LearnedLowRankMap) and operand.bias is not None
        x, target = _activation(), _activation(seed=5)
        (edit(x) - target).square().mean().backward()
        assert operand.up.grad is not None and operand.up.grad.abs().sum() > 0
        assert operand.bias.grad is not None and operand.bias.grad.abs().sum() > 0
        # with `up` at zero the low-rank term does not depend on `down` yet; the first step changes that
        assert operand.down.grad is not None and torch.equal(operand.down.grad, torch.zeros(D, R))
        torch.optim.SGD(edit.parameters(), lr=0.1).step()
        edit.zero_grad()
        assert not torch.equal(edit(x), x)
        (edit(x) - target).square().mean().backward()
        assert operand.down.grad.abs().sum() > 0

    def test_it_applies_the_shared_op_math(self):
        lrm = _map()
        edit = OpIntervention(OP, LearnedLowRankMap(D, R, mean=lrm.mean, scale=lrm.scale))
        operand = edit.operand
        assert isinstance(operand, LearnedLowRankMap) and operand.bias is not None
        with torch.no_grad():
            operand.down.copy_(lrm.down)
            operand.up.copy_(lrm.up)
            operand.bias.copy_(lrm.bias)
        x = _activation()
        torch.testing.assert_close(edit(x), apply_op(x, _spec(lrm)))

    def test_its_statistics_are_saved_and_never_trained(self):
        lrm = _map()
        operand = LearnedLowRankMap(D, R, mean=lrm.mean, scale=lrm.scale)
        assert {name for name, _ in operand.named_parameters()} == {"down", "up", "bias"}
        assert {name for name, _ in operand.named_buffers()} == {"mean", "scale"}
        assert set(operand.state_dict()) == {"down", "up", "bias", "mean", "scale"}
        assert torch.equal(operand.forward().scale, lrm.scale)

    def test_its_bias_is_optional(self):
        operand = LearnedLowRankMap(D, R, bias=False)
        assert operand.bias is None and {name for name, _ in operand.named_parameters()} == {"down", "up"}
        assert operand.forward().bias is None

    def test_one_position_per_row_edits_and_trains_from_those_positions(self):
        torch.manual_seed(0)
        edit = OpIntervention(OP, (D, R))
        operand = edit.operand
        assert isinstance(operand, LearnedLowRankMap)
        with torch.no_grad():
            operand.up.normal_()
        edit.row_positions = ROWS
        x = _activation()
        y = edit(x)
        assert _changed(x, y) == [(3,), (0,)]
        y[0, 1].sum().backward()
        assert torch.equal(operand.up.grad, torch.zeros(R, D))

    def test_attached_it_starts_at_the_identity_and_takes_its_role(self):
        root = Root()
        x = _activation()
        clean = root(x)
        attach_intervention(root, "read", OpIntervention(OP, (D, R)), "model.blocks.0")
        assert torch.equal(root(x), clean)
        assert intervention_roles(root) == {
            f"interventions.read.operand.{name}": "intervention:read" for name in ("down", "up", "bias")
        }
        bind_rows(root, row_positions=ROWS)
        assert root.interventions["read"].row_positions == ROWS

    def test_a_frozen_one_takes_the_frozen_role_for_its_statistics_too(self):
        root, lrm = Root(), _map()
        operand = LearnedLowRankMap(D, R, mean=lrm.mean, scale=lrm.scale)
        attach_intervention(root, "read", OpIntervention(OP, operand), "model.blocks.0", frozen="artifact")
        assert intervention_roles(root) == {
            f"interventions.read.operand.{name}": "artifact" for name in ("down", "up", "bias", "mean", "scale")
        }

    def test_a_configured_one_needs_its_rank(self):
        with pytest.raises(ValueError, match=r"shape is its `down` factor's, \(width, rank\)"):
            attach_configured_interventions(
                Root(), [InterventionCfg(name="read", site="model.blocks.0", op=OP, shape=D)]
            )
        (edit,) = attach_configured_interventions(
            root := Root(), [{"name": "read", "site": "model.blocks.0", "op": OP, "shape": [D, R]}]
        )
        assert root.interventions["read"] is edit and isinstance(edit.operand, LearnedLowRankMap)


class TestTrainableRefusals:
    @pytest.mark.parametrize(
        "args, kwargs, match",
        [
            pytest.param((D,), {}, r"shape is its `down` factor's, \(width, rank\)", id="int-shape"),
            pytest.param(((D, R, 2),), {}, r"shape is its `down` factor's", id="three-axes"),
            pytest.param(((D, R),), {"scale_factor": 2.0}, "takes no scale_factor", id="scale-factor"),
            pytest.param(((D, R),), {"copies": 2}, "trains one copy", id="copies"),
        ],
    )
    def test_an_intervention_it_cannot_build_is_refused_by_name(self, args, kwargs, match):
        with pytest.raises(ValueError, match=match):
            OpIntervention(OP, *args, **kwargs)
        OpIntervention(OP, (D, R))

    @pytest.mark.parametrize(
        "args, kwargs, match",
        [
            pytest.param((D, 0), {}, "rank must be a positive integer", id="rank"),
            pytest.param((float(D), R), {}, "width must be a positive integer", id="width"),
            pytest.param((D, R), {"mean": torch.zeros(D + 1)}, r"`mean` is a tensor of shape \(6,\)", id="mean"),
            pytest.param(
                (D, R), {"scale": torch.tensor([1.0, 0.0, 1.0, 1.0, 1.0, 1.0])}, "finite and nonzero", id="zero-scale"
            ),
            pytest.param((D, R), {"scale": torch.full((D,), float("inf"))}, "finite and nonzero", id="inf-scale"),
        ],
    )
    def test_an_operand_it_cannot_build_is_refused_by_name(self, args, kwargs, match):
        with pytest.raises(ValueError, match=match):
            LearnedLowRankMap(*args, **kwargs)
        LearnedLowRankMap(D, R, mean=torch.zeros(D), scale=torch.ones(D))

    def test_a_unit_intervention_does_not_apply_it(self):
        with pytest.raises(ValueError, match="UnitIntervention applies add, scale, replace or clamp, not 'low_rank"):
            UnitIntervention(OP, (0, 1))

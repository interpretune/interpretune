"""A trainable intervention bound to one pass of a looped layer edits that call and no other.

On a looped model one layer's module runs several times in a forward, so a module path names every pass. These tests use
a toy whose layers 1 and 2 run three passes, with a component map whose ``execution`` section places them, and check the
contract #1306 asks for: a zero edit at a pass-addressed site leaves the forward unchanged; an edit at one pass changes
only that call; a single-position edit leaves every other position alone; and each refusal names what was met.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from interpretune.tuning.interventions import (
    LearnedOperand,
    OpIntervention,
    attach_intervention,
    detach_intervention,
)
from interpretune.tuning.sites import resolve_site

D, PASSES, ARCH = 6, 3, "TinyLoopForCausalLM"
#: Layers 1 and 2 run three passes between layer 0 and layer 3.
DOC = {
    "schema_version": 7,
    "architecture": ARCH,
    "components": {"blocks.{i}": {"module": "layers.{i}", "kind": "block"}},
    "execution": {
        "depth": 4,
        "loops": [{"start": 1, "stop": 3, "passes": PASSES}],
        "sites": {
            "state.active": {"module": "layers.{i}", "output": [], "layers": "0:4"},
            "state.enter": {"module": "layers.{i}", "input": [0], "layers": "0:4"},
        },
    },
}


class TinyLoop(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(model_type="tinyloop", architectures=[ARCH], num_hidden_layers=4)
        self.layers = nn.ModuleList(nn.Linear(D, D) for _ in range(4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.layers[0](x))
        for _ in range(PASSES):
            for layer in self.layers[1:3]:
                h = torch.tanh(layer(h))
        return self.layers[3](h)


class Root(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = TinyLoop()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


@pytest.fixture(autouse=True)
def _tiny_loop_map():
    from venngram.maps import from_document, register, unregister

    register(from_document(DOC))
    try:
        yield
    finally:
        unregister(ARCH)


@pytest.fixture
def root() -> Root:
    torch.manual_seed(0)
    return Root()


def _x() -> torch.Tensor:
    torch.manual_seed(1)
    return torch.randn(2, 4, D)


def _calls(root: Root, layer: int, x: torch.Tensor) -> list[torch.Tensor]:
    """Each call's output of ``layer`` in one forward, in call order."""
    outputs: list[torch.Tensor] = []
    handle = root.model.layers[layer].register_forward_hook(lambda m, a, o: outputs.append(o.detach().clone()))
    try:
        with torch.no_grad():
            root(x)
    finally:
        handle.remove()
    return outputs


def _add(value: torch.Tensor | None = None) -> OpIntervention:
    operand = LearnedOperand(D, 0.0)
    if value is not None:
        with torch.no_grad():
            operand.value.copy_(value)
    return OpIntervention("add", operand)


SITE = "point:state.active & layers:2 & passes:3"


class TestResolution:
    def test_a_pass_resolves_to_its_call_of_the_module(self, root):
        resolved = resolve_site(root, SITE, passes=True)
        assert (resolved.path, resolved.io, resolved.call_index, resolved.read_path, resolved.model_path) == (
            "model.layers.2",
            "output",
            2,
            (),
            "model",
        )

    def test_a_seam_that_hooks_every_call_refuses_an_execution_site(self, root):
        with pytest.raises(ValueError, match="hooks every call of the module"):
            resolve_site(root, SITE)

    def test_a_pass_a_layer_does_not_run_is_refused(self, root):
        with pytest.raises(ValueError, match="layers:0 & passes:2"):
            resolve_site(root, "point:state.active & layers:0 & passes:2", passes=True)

    def test_an_address_selecting_several_calls_is_refused(self, root):
        with pytest.raises(ValueError, match="selects 3 calls"):
            resolve_site(root, "point:state.active & layers:2", passes=True)

    def test_a_vocabulary_site_on_a_looped_layer_is_refused_rather_than_edited_on_every_pass(self, root):
        with pytest.raises(ValueError, match="layer 2 of TinyLoopForCausalLM runs 3 times"):
            resolve_site(root, "point:hook_resid_post & layers:2")
        assert resolve_site(root, "point:hook_resid_post & layers:0").call_index is None

    def test_a_map_without_an_execution_section_is_refused(self, root):
        from venngram.maps import from_document, register

        register(from_document({k: v for k, v in DOC.items() if k != "execution"}))
        with pytest.raises(ValueError, match="no `execution` section"):
            resolve_site(root, SITE, passes=True)


class TestOneCallEdited:
    def test_a_zero_edit_leaves_the_forward_unchanged(self, root):
        x = _x()
        with torch.no_grad():
            clean = root(x)
        attach_intervention(root, "zero", _add(), SITE)
        with torch.no_grad():
            assert torch.equal(root(x), clean)

    def test_an_edit_at_one_pass_changes_that_call_alone(self, root):
        x = _x()
        clean = _calls(root, 2, x)
        operand = torch.linspace(-1.0, 1.0, D)
        attach_intervention(root, "edit", _add(operand), SITE)
        edited = _calls(root, 2, x)
        assert len(edited) == PASSES
        # the hook that records a call runs after the edit's hook, so it sees the edited output of call 2
        assert torch.equal(edited[0], clean[0]) and torch.equal(edited[1], clean[1])
        assert torch.allclose(edited[2], clean[2] + operand)

    def test_each_forward_restarts_the_count(self, root):
        x = _x()
        operand = torch.full((D,), 0.5)
        attach_intervention(root, "edit", _add(operand), SITE)
        first, second = _calls(root, 2, x), _calls(root, 2, x)
        assert all(torch.equal(a, b) for a, b in zip(first, second))

    def test_the_operand_gradient_comes_from_the_edited_call(self, root):
        x = _x()
        intervention = attach_intervention(root, "edit", _add(), SITE)
        root(x).sum().backward()
        grad = intervention.operand.value.grad
        assert grad is not None and grad.abs().sum() > 0
        # the same edit at the layer's first pass flows through later passes, so its gradient differs
        detach_intervention(root, "edit")
        first = attach_intervention(root, "first", _add(), "point:state.active & layers:2 & passes:1")
        root(x).sum().backward()
        assert not torch.allclose(first.operand.value.grad, grad)

    def test_a_single_position_edit_leaves_every_other_position_alone(self, root):
        x = _x()
        clean = _calls(root, 2, x)
        intervention = _add(torch.ones(D))
        intervention.row_positions = (3, 1)
        attach_intervention(root, "edit", intervention, SITE)
        edited = _calls(root, 2, x)[2]
        moved = (edited - clean[2]).abs().sum(-1) > 0
        assert [torch.nonzero(moved[row]).flatten().tolist() for row in range(2)] == [[3], [1]]

    def test_an_input_side_site_edits_its_path_in_the_call_arguments(self, root):
        x = _x()
        seen: list[torch.Tensor] = []
        root.model.layers[1].register_forward_pre_hook(lambda m, args: seen.append(args[0].detach().clone()))
        with torch.no_grad():
            root(x)
        clean, seen[:] = list(seen), []
        operand = torch.full((D,), 2.0)
        # this hook was registered after the recorder, so the recorder sees each call's input before the edit
        attach_intervention(root, "enter", _add(operand), "point:state.enter & layers:1 & passes:2")
        recorded: list[torch.Tensor] = []
        root.model.layers[1].register_forward_hook(lambda m, args, out: recorded.append(args[0].detach().clone()))
        with torch.no_grad():
            root(x)
        assert torch.equal(recorded[0], clean[0])
        assert torch.allclose(recorded[1], seen[1] + operand)

    def test_detaching_removes_the_count_restart_too(self, root):
        attach_intervention(root, "edit", _add(), SITE)
        before = len(root.model._forward_pre_hooks)
        detach_intervention(root, "edit")
        assert len(root.model._forward_pre_hooks) == before - 1

    def test_gradient_checkpointing_is_refused_by_name(self, root):
        attach_intervention(root, "edit", _add(), SITE)
        root.model.is_gradient_checkpointing = True
        with pytest.raises(RuntimeError, match="cannot run under gradient checkpointing"):
            root(_x())
        with torch.no_grad():
            root(_x())  # inference recomputes nothing

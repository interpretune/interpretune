"""Analysis interventions on one pass of a looped layer, on the nnsight backend.

On a model whose core layers run several times in one forward, a hook name names every call of its module, and nnsight's
``.output`` reads the first. These tests use a tiny Inkling 2 Mini (layers 2 and 3 run three passes) and check that the
hook resolver refuses such a name, that an execution-site address edits the one call it names and no other (against a
torch hook that edits only that call), and that each refusal around it names what was met.
"""

from __future__ import annotations

import pytest
import torch

from interpretune.adapters.nnsight.backends import NNsightModelBackend
from interpretune.adapters.transformer_lens.backends import TLModelBackend
from interpretune.analysis.backends import InterventionSpec
from interpretune.analysis.backends.hook_mapping import HookNameResolver
from tests.core.test_one_position_tuning import ARCH, DOC, HIDDEN, _inkling, _rows

#: The tiny model's map with the state entering a layer placed too, so an input-side site is exercised.
LOOP_DOC = {
    **DOC,
    "execution": {
        **DOC["execution"],
        "sites": {
            **DOC["execution"]["sites"],
            "state.enter": {"module": "model.layers.{i}", "input": [0], "layers": "0:6"},
        },
    },
}
TOL = 1e-5


@pytest.fixture(scope="module")
def loop_map():
    from venngram.maps import from_document, register, unregister

    register(from_document(LOOP_DOC))
    try:
        yield
    finally:
        unregister(ARCH)


@pytest.fixture(scope="module")
def looped(loop_map):
    import nnsight

    model = _inkling()
    return model, nnsight.NNsight(model), NNsightModelBackend(HookNameResolver(ARCH))


@pytest.fixture(scope="module")
def batch():
    ids, mask, _ = _rows(seed=11)
    return {"input_ids": ids, "attention_mask": mask}


def _spec(seed: int) -> InterventionSpec:
    vector = torch.randn(HIDDEN, generator=torch.Generator().manual_seed(seed))
    return InterventionSpec(intervention_tensor=vector, op="add", scale_factor=0.5)


def _reference(model, batch, layer: int, call: int, spec: InterventionSpec, side: str = "output") -> torch.Tensor:
    """Logits with ``spec`` added at the last position of ``layer``'s ``call``-th call only, by a torch hook."""
    return _reference_edits(model, batch, [(layer, call, spec, side)])


def _reference_edits(model, batch, edits: list[tuple[int, int, InterventionSpec, str]]) -> torch.Tensor:
    """Logits with each ``(layer, call, spec, side)`` edit added at the last position of that one call, by torch
    hooks."""

    def edited(h: torch.Tensor, spec: InterventionSpec) -> torch.Tensor:
        h = h.clone()
        h[:, -1] = h[:, -1] + spec.intervention_tensor * spec.scale_factor
        return h

    def hook_for(call: int, spec: InterventionSpec, side: str):
        calls = {"n": 0}

        def on_output(module, args, output):
            n, calls["n"] = calls["n"], calls["n"] + 1
            return edited(output, spec) if n == call else output

        def on_input(module, args):
            n, calls["n"] = calls["n"], calls["n"] + 1
            return (edited(args[0], spec), *args[1:]) if n == call else None

        return on_output if side == "output" else on_input

    handles = []
    for layer, call, spec, side in edits:
        target = model.model.layers[layer]
        register = target.register_forward_hook if side == "output" else target.register_forward_pre_hook
        handles.append(register(hook_for(call, spec, side)))
    try:
        with torch.no_grad():
            return model(**batch).logits
    finally:
        for handle in handles:
            handle.remove()


class TestLoopLayerHookNames:
    def test_a_hook_name_on_a_loop_layer_is_refused(self, loop_map):
        resolver = HookNameResolver(ARCH)
        with pytest.raises(ValueError, match="layer 3 of Inkling2LoopForCausalLM runs 3 times in one forward"):
            resolver.resolve("blocks.3.hook_resid_post")
        with pytest.raises(ValueError, match="passes:<pass>"):
            resolver.resolve_for_envoy("blocks.2.hook_resid_pre")
        assert resolver.resolve("blocks.1.hook_resid_post") == ("model.layers.1", "output")  # runs once: resolves

    def test_the_backend_refuses_a_loop_layer_hook_name(self, looped, batch):
        _, wrapped, backend = looped
        with pytest.raises(ValueError, match="runs 3 times in one forward"):
            backend.fwd_w_intervention(wrapped, batch, {"blocks.3.hook_resid_post": _spec(0)})


class TestExecutionSites:
    @pytest.mark.parametrize(
        ("address", "layer", "call", "side"),
        [
            ("point:state.active & layers:3 & passes:1", 3, 0, "output"),
            ("point:state.active & layers:3 & passes:2", 3, 1, "output"),
            ("point:state.active & layers:2 & passes:3", 2, 2, "output"),
            ("point:state.active & layers:4", 4, 0, "output"),
            ("point:state.enter & layers:3 & passes:2", 3, 1, "input"),
        ],
    )
    def test_an_edit_lands_on_its_call_and_no_other(self, looped, batch, address, layer, call, side):
        model, wrapped, backend = looped
        spec = _spec(1)
        pre, post = backend.fwd_w_intervention(wrapped, batch, {address: spec})
        with torch.no_grad():
            clean = model(**batch).logits
        assert float((torch.as_tensor(pre) - clean).abs().max()) < TOL
        reference = _reference(model, batch, layer, call, spec, side)
        assert float((torch.as_tensor(post) - reference).abs().max()) < TOL
        # control: the same edit at another call (or nowhere, for a layer that runs once) moves the logits
        other = _reference(model, batch, layer, (call + 1) % 3, spec, side) if layer in (2, 3) else clean
        assert float((torch.as_tensor(post) - other).abs().max()) > 1e-3

    def test_one_address_on_several_calls_edits_each_in_forward_order(self, looped, batch):
        model, wrapped, backend = looped
        spec = _spec(2)
        _, post = backend.fwd_w_intervention(wrapped, batch, {"point:state.active & layers:3": spec})
        delta = spec.intervention_tensor * spec.scale_factor

        def every_call(module, args, output):
            output = output.clone()
            output[:, -1] = output[:, -1] + delta
            return output

        handle = model.model.layers[3].register_forward_hook(every_call)
        try:
            with torch.no_grad():
                reference = model(**batch).logits
        finally:
            handle.remove()
        assert float((torch.as_tensor(post) - reference).abs().max()) < TOL

    def test_addresses_given_against_forward_order_edit_in_forward_order(self, looped, batch):
        model, wrapped, backend = looped
        late, early = _spec(3), _spec(4)
        # layer 3's second pass runs after layer 2's second pass, and the mapping names it first
        interventions = {
            "point:state.active & layers:3 & passes:2": late,
            "point:state.active & layers:2 & passes:2": early,
        }
        _, post = backend.fwd_w_intervention(wrapped, batch, interventions)
        reference = _reference_edits(model, batch, [(3, 1, late, "output"), (2, 1, early, "output")])
        assert float((torch.as_tensor(post) - reference).abs().max()) < TOL
        # control: either edit alone is not the pair
        assert float((torch.as_tensor(post) - _reference(model, batch, 3, 1, late)).abs().max()) > 1e-3
        assert float((torch.as_tensor(post) - _reference(model, batch, 2, 1, early)).abs().max()) > 1e-3

    def test_an_output_edit_named_before_the_input_edit_of_its_call_runs_after_it(self, looped, batch):
        model, wrapped, backend = looped
        active, enter = _spec(7), _spec(8)
        interventions = {
            "point:state.active & layers:3 & passes:2": active,
            "point:state.enter & layers:3 & passes:2": enter,
        }
        _, post = backend.fwd_w_intervention(wrapped, batch, interventions)
        reference = _reference_edits(model, batch, [(3, 1, active, "output"), (3, 1, enter, "input")])
        assert float((torch.as_tensor(post) - reference).abs().max()) < TOL
        assert float((torch.as_tensor(post) - _reference(model, batch, 3, 1, active)).abs().max()) > 1e-4

    def test_edits_on_one_call_from_two_addresses_apply_in_mapping_order(self, looped, batch):
        _, wrapped, backend = looped
        one, same = "point:state.active & layers:3 & passes:2", "point:state.active & passes:2 & layers:3"
        vector = torch.randn(HIDDEN, generator=torch.Generator().manual_seed(5))
        replace = InterventionSpec(intervention_tensor=vector, op="replace", scale_factor=1.0)
        add = _spec(6)

        def post(interventions):
            return torch.as_tensor(backend.fwd_w_intervention(wrapped, batch, interventions)[1])

        replace_then_add, add_then_replace = post({one: [replace, add]}), post({one: [add, replace]})
        assert float((replace_then_add - add_then_replace).abs().max()) > 1e-4  # the two orders are told apart
        assert float((post({one: replace, same: add}) - replace_then_add).abs().max()) < TOL
        assert float((post({same: add, one: replace}) - add_then_replace).abs().max()) < TOL

    def test_the_backend_declares_passes(self, loop_map):
        assert NNsightModelBackend(HookNameResolver(ARCH)).intervention_support.passes
        assert not TLModelBackend().intervention_support.passes


class TestExecutionSiteRefusals:
    ADDRESS = "point:state.active & layers:3 & passes:2"

    def test_mixing_execution_sites_and_hook_names_is_refused(self, looped, batch):
        _, wrapped, backend = looped
        with pytest.raises(ValueError, match="mix execution-site addresses with hook names"):
            backend.fwd_w_intervention(wrapped, batch, {self.ADDRESS: _spec(0), "blocks.1.hook_resid_post": _spec(1)})

    def test_a_raw_payload_is_refused(self, looped, batch):
        _, wrapped, backend = looped
        with pytest.raises(ValueError, match="takes an InterventionSpec"):
            backend.fwd_w_intervention(wrapped, batch, {self.ADDRESS: torch.zeros(HIDDEN)})

    def test_the_gradient_path_refuses_an_execution_site(self, looped, batch):
        _, wrapped, backend = looped
        with pytest.raises(ValueError, match="forward path"):
            backend.bwd_w_intervention(wrapped, batch, {self.ADDRESS: _spec(0)}, readout=lambda out: out.logits.sum())

    def test_transformer_lens_refuses_an_execution_site(self, batch):
        backend = TLModelBackend()
        with pytest.raises(ValueError, match="does not declare `passes`"):
            backend.fwd_w_intervention(None, batch, {self.ADDRESS: _spec(0)})

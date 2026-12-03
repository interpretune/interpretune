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

#: The tiny model's map with the other site kinds the registry's Inkling 2 Mini map declares: the state entering a
#: layer (an input side), submodule calls inside a layer's visit, a site outside the layers (no visit), and a
#: tensor-axis path into the message bank.
LOOP_DOC = {
    **DOC,
    "execution": {
        **DOC["execution"],
        "sites": {
            **DOC["execution"]["sites"],
            "state.enter": {"module": "model.layers.{i}", "input": [0], "layers": "0:6"},
            "attn.mix": {"module": "model.layers.{i}.attention_input", "output": [0], "layers": "1:6"},
            "mlp.mix": {"module": "model.layers.{i}.mlp_input", "output": [0], "layers": "0:6"},
            "state.final_mix": {"module": "model.final_input", "output": [0]},
            "message.raw.q": {
                "module": "model.message_input",
                "output": [{"axis": -2, "index": 0}],
                "layers": "2:4",
                "first_pass": 2,
            },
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


def _edited_at(value, path, delta: torch.Tensor):
    """``value`` with ``delta`` added at the last position of the part ``path`` names, rebuilt out of place."""
    if not path:
        value = value.clone()
        value[:, -1] = value[:, -1] + delta
        return value
    step, rest = path[0], path[1:]
    if isinstance(step, int):
        items = list(value)
        items[step] = _edited_at(items[step], rest, delta)
        return tuple(items) if isinstance(value, tuple) else items
    return torch.select_scatter(
        value, _edited_at(value.select(step.axis, step.index), rest, delta), step.axis, step.index
    )


def _reference_sites(model, batch, edits: list[tuple[str, InterventionSpec]]) -> torch.Tensor:
    """Logits with each ``(address, spec)`` edit added at every call its address selects, by torch hooks on
    whichever module and path the map places it at."""
    from interpretune.analysis.points import component_map_for
    from interpretune.analysis.venngram.sites import resolve_execution_sites

    cmap = component_map_for(ARCH)
    handles = []
    for address, spec in edits:
        delta = spec.intervention_tensor * spec.scale_factor
        for site in resolve_execution_sites(address, cmap):
            calls = {"n": 0}
            module = model.get_submodule(site.module)

            def on_output(m, args, output, site=site, calls=calls, delta=delta):
                n, calls["n"] = calls["n"], calls["n"] + 1
                return _edited_at(output, site.path, delta) if n == site.call_index else output

            def on_input(m, args, site=site, calls=calls, delta=delta):
                n, calls["n"] = calls["n"], calls["n"] + 1
                return _edited_at(tuple(args), site.path, delta) if n == site.call_index else None

            if site.hook == "output":
                handles.append(module.register_forward_hook(on_output))
            else:
                handles.append(module.register_forward_pre_hook(on_input))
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

    @pytest.mark.parametrize(
        "edits",
        [
            pytest.param([("point:state.final_mix", 0.5)], id="a site outside the layers, with no visit"),
            pytest.param([("point:message.raw.q & layers:3 & passes:2", 400.0)], id="a tensor-axis path"),
            pytest.param(
                [("point:state.active & layers:3 & passes:2", 0.5), ("point:attn.mix & layers:3 & passes:2", 0.5)],
                id="a layer's output named before a submodule call inside it",
            ),
            pytest.param(
                [("point:mlp.mix & layers:3 & passes:2", 0.5), ("point:attn.mix & layers:3 & passes:2", 0.5)],
                id="two submodule calls of one visit named against forward order",
            ),
        ],
    )
    def test_the_map_site_kinds_edit_their_calls_in_forward_order(self, looped, batch, edits):
        model, wrapped, backend = looped
        specs = [
            (address, InterventionSpec(intervention_tensor=_spec(10 + i).intervention_tensor, op="add", scale_factor=s))
            for i, (address, s) in enumerate(edits)
        ]
        _, post = backend.fwd_w_intervention(wrapped, batch, dict(specs))
        with torch.no_grad():
            clean = model(**batch).logits
        reference = _reference_sites(model, batch, specs)
        assert float((reference - clean).abs().max()) > 1e-4  # the edits move the logits, so a dropped one would show
        assert float((torch.as_tensor(post) - reference).abs().max()) < TOL

    def test_the_backend_declares_passes(self, loop_map):
        assert NNsightModelBackend(HookNameResolver(ARCH)).intervention_support.passes
        assert not TLModelBackend().intervention_support.passes


def _readout(logits: torch.Tensor) -> torch.Tensor:
    return logits[:, -1, :8].sum()


def _reference_grads(model, batch, capture: list[str], edits: dict[str, InterventionSpec]) -> dict[str, torch.Tensor]:
    """The gradient of ``_readout`` at each captured address's one call, with each edit added at the last position
    of the gradient at its address's call as the backward pass reaches it, by torch tensor hooks.

    A tensor-axis site's gradient is the slice of its whole output's gradient, read independently of how the backend
    carries the slice.
    """
    from interpretune.analysis.points import component_map_for
    from interpretune.analysis.venngram.sites import resolve_execution_sites

    cmap = component_map_for(ARCH)
    grads: dict[str, torch.Tensor] = {}
    handles = []
    for address in dict.fromkeys([*capture, *edits]):
        (site,) = resolve_execution_sites(address, cmap)
        axis_steps = [step for step in site.path if not isinstance(step, int)]
        index_path = [step for step in site.path if isinstance(step, int)]
        if site.hook == "input":
            index_path = index_path[1:]
        calls = {"n": 0}

        def on_grad(grad, address=address, axis_steps=axis_steps):
            spec = edits.get(address)
            if spec is not None:
                assert not axis_steps, "the reference edits whole tensors only"
                grad = grad.clone()
                grad[:, -1] = grad[:, -1] + spec.intervention_tensor * spec.scale_factor
            part = grad
            for step in axis_steps:
                part = part.select(step.axis, step.index)
            grads[address] = part.detach().clone()
            return grad

        def watch(value, site=site, calls=calls, index_path=index_path, on_grad=on_grad):
            n, calls["n"] = calls["n"], calls["n"] + 1
            if n == site.call_index:
                for step in index_path:
                    value = value[step]
                if not value.requires_grad:  # a frozen model: the first site read becomes the leaf, as the backend's
                    value.requires_grad_(True)
                value.register_hook(on_grad)

        module = model.get_submodule(site.module)
        if site.hook == "output":
            handles.append(module.register_forward_hook(lambda m, args, out, watch=watch: watch(out)))
        else:
            handles.append(module.register_forward_pre_hook(lambda m, args, watch=watch: watch(args[0])))
    try:
        _readout(model(**batch).logits).backward()
    finally:
        for handle in handles:
            handle.remove()
        model.zero_grad(set_to_none=True)
    return grads


def _close(a: torch.Tensor, b: torch.Tensor) -> bool:
    return float((torch.as_tensor(a) - b).abs().max()) <= 1e-5 * max(1.0, float(b.abs().max()))


class TestExecutionSiteGradients:
    P1, P2, P3 = (
        "point:state.active & layers:3 & passes:1",
        "point:state.active & layers:3 & passes:2",
        "point:state.active & layers:3 & passes:3",
    )

    def test_a_gradient_is_read_at_its_call(self, looped, batch):
        model, wrapped, backend = looped
        capture = [
            self.P1,
            self.P2,
            "point:state.enter & layers:3 & passes:2",
            "point:state.final_mix",
            "point:message.raw.q & layers:3 & passes:2",
        ]
        pre, post, value = backend.bwd_w_intervention(wrapped, batch, {}, readout=_readout, capture=capture)
        reference = _reference_grads(model, batch, capture, {})
        for address in capture:
            assert _close(pre[address], reference[address]), address
            assert _close(post[address], reference[address]), address
        assert not _close(pre[self.P1], reference[self.P2])  # the calls are told apart
        with torch.no_grad():
            assert float(value) == pytest.approx(float(_readout(model(**batch).logits)), rel=1e-5)

    def test_an_edited_gradient_flows_to_earlier_calls(self, looped, batch):
        model, wrapped, backend = looped
        spec = _spec(20)
        pre, post, _ = backend.bwd_w_intervention(
            wrapped, batch, {self.P3: spec}, readout=_readout, capture=[self.P3, self.P1]
        )
        clean = _reference_grads(model, batch, [self.P3, self.P1], {})
        edited = _reference_grads(model, batch, [self.P3, self.P1], {self.P3: spec})
        for address in (self.P3, self.P1):
            assert _close(pre[address], clean[address]), address
            assert _close(post[address], edited[address]), address
        assert not _close(post[self.P1], clean[self.P1])  # the edit at the third pass reached the first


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

    def test_the_gradient_path_refuses_an_address_on_several_calls(self, looped, batch):
        _, wrapped, backend = looped
        with pytest.raises(ValueError, match="each execution-site address names one call"):
            backend.bwd_w_intervention(wrapped, batch, {"point:state.active & layers:3": _spec(0)}, readout=_readout)

    def test_the_gradient_path_refuses_a_readout_that_reads_hook_names(self, looped, batch):
        from interpretune.analysis.backends.readouts import Readout

        _, wrapped, backend = looped
        readout = Readout(lambda logits, acts: logits.sum(), sites=("blocks.1.hook_resid_post",))
        with pytest.raises(ValueError, match="a readout reads the logits only"):
            backend.bwd_w_intervention(wrapped, batch, {self.ADDRESS: _spec(0)}, readout=readout)

    def test_a_call_the_forward_never_reaches_is_refused(self, looped, batch):
        from venngram.maps import from_document, register, unregister

        model, wrapped, _ = looped
        # the message bank's input runs from the second pass on; a map placing it on the first too counts six calls
        sites = dict(LOOP_DOC["execution"]["sites"])
        sites["message.raw.q"] = {**sites["message.raw.q"], "first_pass": 1}
        wrong = {**LOOP_DOC, "execution": {**LOOP_DOC["execution"], "sites": sites}}
        unregister(ARCH)
        register(from_document(wrong))
        try:
            backend = NNsightModelBackend(HookNameResolver(ARCH))
            with pytest.raises(ValueError, match="the forward never reached the calls"):
                backend.fwd_w_intervention(wrapped, batch, {"point:message.raw.q & layers:3 & passes:3": _spec(0)})
        finally:
            unregister(ARCH)
            register(from_document(LOOP_DOC))

    def test_transformer_lens_refuses_an_execution_site(self, batch):
        backend = TLModelBackend()
        with pytest.raises(ValueError, match="does not declare `passes`"):
            backend.fwd_w_intervention(None, batch, {self.ADDRESS: _spec(0)})

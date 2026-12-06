"""Bind TransformerLens interventions to a single visit of an Ouro decoder block."""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from interpretune.adapters.transformer_lens.backends import TLModelBackend
from interpretune.analysis.backends import InterventionSpec

MODEL = "ByteDance/Ouro-1.4B"
REVISION = "574fa66cb8bf5abdc979642d01cf2b79b16bfab1"
ARCH = "OuroForCausalLM"
WIDTH, DEPTH, PASSES = 16, 2, 3
IDS = torch.tensor([[1, 2, 3, 4], [3, 1, 4, 2]])
DELTA = torch.linspace(-0.07, 0.13, WIDTH)
DOC = {
    "schema_version": 7,
    "architecture": ARCH,
    "components": {"blocks.{i}": {"module": "model.layers.{i}", "kind": "block"}},
    "execution": {
        "depth": DEPTH,
        "loops": [{"start": 0, "stop": DEPTH, "passes": PASSES}],
        "sites": {
            "state.active": {"module": "model.layers.{i}", "output": [], "layers": "0:2"},
            "state.enter": {"module": "model.layers.{i}", "input": [0], "layers": "0:2"},
        },
    },
}
SPEC = InterventionSpec(intervention_tensor=DELTA, op="add", scale_factor=1.0)
pytestmark = [
    pytest.mark.filterwarnings(r"ignore:`rope_scaling` is deprecated:FutureWarning"),
    pytest.mark.filterwarnings(r"ignore:`rope_config_validation` is deprecated:FutureWarning"),
    pytest.mark.filterwarnings(r"ignore:`past_key_values` is deprecated.*create_causal_mask:FutureWarning"),
]


@pytest.fixture(scope="module")
def ouro_models():
    from huggingface_hub import snapshot_download
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformer_lens.model_bridge import TransformerBridge
    from transformer_lens.model_bridge.supported_architectures.ouro import OuroArchitectureAdapter
    from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedTokenizerFast
    from venngram.maps import from_document, register, unregister

    snapshot = snapshot_download(
        MODEL, revision=REVISION, allow_patterns=["config.json", "configuration_ouro.py", "modeling_ouro.py"]
    )
    config = AutoConfig.from_pretrained(
        snapshot,
        trust_remote_code=True,
        hidden_size=WIDTH,
        head_dim=8,
        num_attention_heads=2,
        num_key_value_heads=2,
        intermediate_size=32,
        vocab_size=32,
        num_hidden_layers=DEPTH,
        layer_types=["full_attention"] * DEPTH,
        max_window_layers=DEPTH,
        max_position_embeddings=32,
        total_ut_steps=PASSES,
        use_cache=False,
        dtype=torch.float32,
        attn_implementation="eager",
    )
    config.pad_token_id = 0
    # Use the bridge loader's normal remote-code compatibility setup before constructing the reference from config.
    OuroArchitectureAdapter.prepare_loading(None, snapshot, {})
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(21)
        raw = AutoModelForCausalLM.from_config(config, trust_remote_code=True).eval()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab={"<unk>": 0}, unk_token="<unk>")),
        unk_token="<unk>",
    )
    bridge = TransformerBridge.boot_transformers(
        snapshot, hf_model=deepcopy(raw), tokenizer=tokenizer, device="cpu", dtype=torch.float32, trust_remote_code=True
    )
    register(from_document(DOC))
    try:
        yield raw, bridge
    finally:
        unregister(ARCH)


def _score(logits: torch.Tensor) -> torch.Tensor:
    return logits[:, -1, 5].sum()


def _address(point: str, layer: int, call: int) -> str:
    return f"point:{point} & layers:{layer} & passes:{call + 1}"


def _reference(raw, layer, side, edit_call, *, gradient=False):
    """Use PyTorch hooks on the unwrapped layer, with an independently selected call index."""
    calls: list[torch.Tensor] = []
    grads: dict[int, torch.Tensor] = {}

    def add_at_last_token(tensor):
        result = tensor.clone()
        result[:, -1] += DELTA
        return result

    def observe(value):
        call = len(calls)
        calls.append(value.detach().clone())
        if gradient:
            value = value.clone()

            def record(grad):
                result = add_at_last_token(grad) if call == edit_call else grad
                grads[call] = result.detach().clone()
                return result

            value.register_hook(record)
        elif call == edit_call:
            value = add_at_last_token(value)
        return value

    block = raw.model.layers[layer]
    handle = (
        block.register_forward_pre_hook(lambda _module, args: (observe(args[0]), *args[1:]))
        if side == "input"
        else block.register_forward_hook(lambda _module, _args, output: observe(output))
    )
    try:
        raw.zero_grad(set_to_none=True)
        logits = raw(input_ids=IDS).logits
        if gradient:
            _score(logits).backward()
    finally:
        handle.remove()
    assert len(calls) == PASSES
    return logits.detach(), calls, grads


@pytest.mark.parametrize(("layer", "point", "side"), [(0, "state.active", "output"), (1, "state.enter", "input")])
@pytest.mark.parametrize("call", range(PASSES))
def test_forward_intervention_matches_the_independent_hook(ouro_models, layer, point, side, call):
    raw, bridge = ouro_models
    clean, _, _ = _reference(raw, layer, side, None)
    expected, _, _ = _reference(raw, layer, side, call)
    wrong_visit, _, _ = _reference(raw, layer, side, (call + 1) % PASSES)
    interventions = {_address(point, layer, call): SPEC}
    backend = TLModelBackend()
    assert backend.intervention_support.passes

    before, after = backend.fwd_w_intervention(bridge, {"input": IDS}, interventions)
    torch.testing.assert_close(before, clean)
    torch.testing.assert_close(after, expected)
    assert not torch.allclose(after, clean)
    assert not torch.allclose(after, wrong_visit)
    _, repeated = backend.fwd_w_intervention(bridge, {"input": IDS}, interventions)
    torch.testing.assert_close(repeated, after, rtol=0, atol=0)


@pytest.mark.parametrize(("layer", "point", "side"), [(0, "state.active", "output"), (1, "state.enter", "input")])
@pytest.mark.parametrize("call", range(PASSES))
def test_gradient_edit_and_capture_match_independent_hooks(ouro_models, layer, point, side, call):
    raw, bridge = ouro_models
    clean, activations, clean_grads = _reference(raw, layer, side, None, gradient=True)
    _, _, expected_grads = _reference(raw, layer, side, call, gradient=True)
    names = [_address(point, layer, visit) for visit in range(PASSES)]
    before, after, score, captured = TLModelBackend().bwd_w_intervention(
        bridge, {"input": IDS}, {names[call]: SPEC}, _score, capture=names, capture_activations=True
    )

    torch.testing.assert_close(score, _score(clean))
    assert not torch.allclose(before[names[call]], after[names[call]])
    for visit, address in enumerate(names):
        torch.testing.assert_close(captured[address], activations[visit])
        torch.testing.assert_close(before[address], clean_grads[visit])
        torch.testing.assert_close(after[address], expected_grads[visit])
        if visit > call:
            torch.testing.assert_close(after[address], before[address], rtol=0, atol=0)


def test_capture_without_an_edit(ouro_models):
    raw, bridge = ouro_models
    address = _address("state.active", 0, 1)
    _, _, expected = _reference(raw, 0, "output", None, gradient=True)
    before, after, _ = TLModelBackend().bwd_w_intervention(bridge, {"input": IDS}, {}, _score, capture=[address])
    torch.testing.assert_close(before[address], expected[1])
    torch.testing.assert_close(after[address], before[address], rtol=0, atol=0)


def test_refuses_execution_sites_on_another_architecture():
    model = SimpleNamespace(cfg=SimpleNamespace(architecture="Gemma2ForCausalLM"))
    address = _address("state.active", 0, 1)
    with pytest.raises(ValueError, match="require an Ouro bridge, got Gemma2ForCausalLM"):
        TLModelBackend().fwd_w_intervention(model, {}, {address: SPEC})


def test_refuses_mixed_hook_names_and_execution_sites(ouro_models):
    _, bridge = ouro_models
    interventions = {_address("state.active", 0, 1): SPEC, "blocks.0.hook_out": SPEC}
    with pytest.raises(ValueError, match="cannot mix execution-site addresses with hook names"):
        TLModelBackend().fwd_w_intervention(bridge, {"input": IDS}, interventions)


def test_refuses_gradient_addresses_selecting_several_visits(ouro_models):
    _, bridge = ouro_models
    with pytest.raises(ValueError, match="gradient execution-site addresses must each select one visit"):
        TLModelBackend().bwd_w_intervention(bridge, {"input": IDS}, {"point:state.active & layers:0": SPEC}, _score)


def test_refuses_a_visit_missing_from_the_forward(ouro_models, monkeypatch):
    from venngram.maps import from_document

    from interpretune.analysis import points

    _, bridge = ouro_models
    extra_visit = deepcopy(DOC)
    extra_visit["execution"]["loops"][0]["passes"] = PASSES + 1
    monkeypatch.setattr(points, "component_map_for", lambda _: from_document(extra_visit))
    address = _address("state.active", 0, PASSES)
    with pytest.raises(ValueError, match=r"did not reach the selected hook visits.*blocks\.0\.hook_out\[3\]"):
        TLModelBackend().fwd_w_intervention(bridge, {"input": IDS}, {address: SPEC})


def test_refuses_checkpointed_execution_sites(ouro_models, monkeypatch):
    _, bridge = ouro_models
    original = bridge.original_model
    address = _address("state.active", 0, 0)
    monkeypatch.setattr(original, "training", True)
    monkeypatch.setattr(original.model, "gradient_checkpointing", True)
    with pytest.raises(ValueError, match="require gradient checkpointing to be disabled"):
        TLModelBackend().bwd_w_intervention(bridge, {"input": IDS}, {address: SPEC}, _score)

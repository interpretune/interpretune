"""Tiny Gemma 2 and Gemma 3 circuit-tracer replacement models with random transcoders, for CPU tests of graph and
intervention semantics that need a real model but not a trained one."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import torch

TOY_PROMPT = torch.tensor([0, 3, 4, 3, 2, 5, 3, 8])


class BaseModelBackendStandIn:
    """The model backend a circuit-tracer composition carries beneath its analysis backend, for a fake module that
    exercises only the analysis backend: it declares the surfaces a full model backend provides (``GRADIENTS``,
    ``LATENT_MODELS``) and implements nothing, so a test that reached it would fail rather than pass on a stand-in."""

    def __init__(self) -> None:
        from interpretune.analysis.backends import Capability, LatentModelSupport

        self.capabilities = frozenset({Capability.GRADIENTS, Capability.LATENT_MODELS})
        self.requires = frozenset()
        self.latent_model_support = LatentModelSupport()


def tiny_gemma2_replacement_model(n_layers: int = 3, seed: int = 670, vocab_size: int = 16):
    """An ``n_layers``-deep, 8-wide Gemma 2 replacement model; builds and runs on CPU in seconds."""
    from transformers import Gemma2Config

    cfg = Gemma2Config(
        architectures=["Gemma2ForCausalLM"],  # circuit-tracer's nnsight mapping keys on the architecture
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=n_layers,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=4,
        vocab_size=vocab_size,
        query_pre_attn_scalar=4,
        final_logit_softcapping=None,
        torch_dtype="float32",
    )
    return _tiny_replacement_model(cfg, n_layers, seed)


def tiny_gemma3_replacement_model(n_layers: int = 3, seed: int = 670):
    """The same toy as a multimodal Gemma 3, the class of the checkpoints from 4B up: its language model sits under
    a composite config, beside a vision tower, and its attention normalizes queries and keys."""
    from transformers import Gemma3Config

    cfg = Gemma3Config(
        architectures=["Gemma3ForConditionalGeneration"],
        text_config={
            "hidden_size": 8,
            "intermediate_size": 16,
            "num_hidden_layers": n_layers,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 4,
            "vocab_size": 16,
            "query_pre_attn_scalar": 4,
            "final_logit_softcapping": None,
            "layer_types": ["sliding_attention" if i % 2 == 0 else "full_attention" for i in range(n_layers)],
            "sliding_window": 4,
        },
        vision_config={
            "hidden_size": 8,
            "intermediate_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "image_size": 28,
            "patch_size": 14,
        },
        mm_tokens_per_image=4,
        image_token_index=15,
        boi_token_index=14,
        eoi_token_index=13,
        torch_dtype="float32",
    )
    return _tiny_replacement_model(cfg, n_layers, seed)


def _tiny_replacement_model(cfg, n_layers: int, seed: int):
    """An 8-wide nnsight replacement model of ``cfg`` with random weights and random transcoders."""
    from circuit_tracer import ReplacementModel
    from circuit_tracer.replacement_model.replacement_model_nnsight import NNSightReplacementModel
    from circuit_tracer.transcoder import SingleLayerTranscoder, TranscoderSet
    from circuit_tracer.transcoder.activation_functions import JumpReLU

    cfg._name_or_path = "openai-community/gpt2"  # the tokenizer from_config loads; warmed for offline CI
    torch.manual_seed(seed)
    transcoders = {
        layer: SingleLayerTranscoder(8, 32, JumpReLU(torch.tensor(0.0), 0.1), layer) for layer in range(n_layers)
    }
    for transcoder in transcoders.values():
        for param in transcoder.parameters():
            torch.nn.init.uniform_(param, a=-1, b=1)
    transcoder_set = TranscoderSet(transcoders, feature_input_hook="hook_resid_mid", feature_output_hook="hook_mlp_out")
    model = ReplacementModel.from_config(cfg, transcoder_set, backend="nnsight")
    for param in model.parameters():
        torch.nn.init.uniform_(param, a=-1, b=1)
    for transcoder in transcoders.values():
        torch.nn.init.uniform_(transcoder.activation_function.threshold, a=0, b=1)
    assert isinstance(model, NNSightReplacementModel)
    return model


def widen_scalars(model) -> None:
    """FSDP2 cannot shard a 0-d parameter, and the toy's JumpReLU threshold is one; trained transcoders carry a
    per-feature threshold, so widen it to one dimension (the same function, by broadcasting)."""
    for module in model._module.modules():
        for name, param in list(module.named_parameters(recurse=False)):
            if param.dim() == 0:
                setattr(module, name, torch.nn.Parameter(param.detach().reshape(1).clone()))


@contextmanager
def only_token_zero_special(model) -> Iterator[None]:
    """The gpt2 tokenizer's special ids fall outside the toy vocabulary; treat id 0 as the only special token."""
    tokenizer_class = type(model.tokenizer)
    original = tokenizer_class.all_special_ids
    tokenizer_class.all_special_ids = property(lambda self: [0])  # type: ignore[assignment]
    try:
        yield
    finally:
        tokenizer_class.all_special_ids = original  # type: ignore[assignment]


def tiny_gemma2_backend_twins(n_layers: int = 2, seed: int = 933):
    """The same tiny Gemma 2 and transcoders on circuit-tracer's nnsight and interp_engine backends, as ``(nnsight,
    interp_engine)``, for checking that a technique gives one answer whichever backend carries it.

    The vocabulary is the tokenizer's, because interp_engine probes each model at load with its tokenizer's BOS token,
    which the 16-token toy vocabulary above cannot embed.
    """
    import copy

    from circuit_tracer import ReplacementModel
    from circuit_tracer.transcoder import SingleLayerTranscoder, TranscoderSet
    from circuit_tracer.transcoder.activation_functions import JumpReLU
    from transformers import Gemma2Config

    cfg = Gemma2Config(
        architectures=["Gemma2ForCausalLM"],
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=n_layers,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=4,
        vocab_size=50257,
        query_pre_attn_scalar=4,
        final_logit_softcapping=None,
        torch_dtype="float32",
    )
    cfg._name_or_path = "openai-community/gpt2"
    torch.manual_seed(seed)
    transcoders = {
        layer: SingleLayerTranscoder(cfg.hidden_size, cfg.hidden_size * 4, JumpReLU(torch.tensor(0.0), 0.1), layer)
        for layer in range(n_layers)
    }
    for transcoder in transcoders.values():
        for param in transcoder.parameters():
            torch.nn.init.uniform_(param, a=-1, b=1)
        torch.nn.init.uniform_(transcoder.activation_function.threshold, a=0, b=1)
    transcoder_set = TranscoderSet(transcoders, feature_input_hook="hook_resid_mid", feature_output_hook="hook_mlp_out")
    nnsight = ReplacementModel.from_config(copy.deepcopy(cfg), copy.deepcopy(transcoder_set), backend="nnsight")
    interp_engine = ReplacementModel.from_config(copy.deepcopy(cfg), transcoder_set, backend="interp_engine")
    for param in interp_engine.hf_model.parameters():
        torch.nn.init.uniform_(param, a=-1, b=1)
    # strict: every causal-LM weight is copied. nnsight registers its transcoders under the causal LM, and they are
    # already identical copies of interp_engine's.
    own_transcoders = {k: v for k, v in nnsight._module.state_dict().items() if k.startswith("transcoders.")}
    nnsight._module.load_state_dict({**own_transcoders, **interp_engine.hf_model.state_dict()})
    # one precision on both sides, or the comparison measures rounding rather than the backends
    dtypes = {
        next(nnsight._module.parameters()).dtype,
        next(nnsight.transcoders._module.parameters()).dtype,
        next(interp_engine.hf_model.parameters()).dtype,
        next(interp_engine.transcoders.parameters()).dtype,
    }
    assert dtypes == {torch.float32}, dtypes
    return nnsight, interp_engine


def tiny_gemma2_tl_twin(nnsight_model):
    """Circuit-tracer's TransformerLens replacement model on the same weights and transcoders as ``nnsight_model``.

    The bridge wraps its own copy of the causal LM, built from the nnsight model's config and loaded with every weight
    of it, so the two backends answer one model.
    """
    import copy

    from circuit_tracer.replacement_model.replacement_model_transformerlens import TransformerLensReplacementModel
    from transformer_lens.model_bridge import TransformerBridge
    from transformers import AutoModelForCausalLM

    config = copy.deepcopy(nnsight_model._module.config)
    config._attn_implementation = "eager"
    hf_model = AutoModelForCausalLM.from_config(config).eval()
    weights = {k: v for k, v in nnsight_model._module.state_dict().items() if not k.startswith("transcoders.")}
    hf_model.load_state_dict(weights)  # strict: every causal-LM weight is copied
    bridge = TransformerBridge.boot_transformers(
        config._name_or_path, hf_model=hf_model, tokenizer=nnsight_model.tokenizer, device="cpu", dtype=torch.float32
    )
    return TransformerLensReplacementModel.from_bridge(bridge, copy.deepcopy(nnsight_model.transcoders._module))


# The session's prompts are text, so the toy's vocabulary is its tokenizer's (gpt2's 50257 ids), padded to a size every
# tested rank count divides: placement `tp` splits the embedding and the LM head over the vocabulary.
TOY_SESSION_VOCAB = 50260
TOY_SESSION_PROMPTS = ("The cat sat on the mat", "Paris is the capital of", "one two three four five", "I like green")
TOY_SESSION_MODEL = "openai-community/gpt2"  # the tokenizer `_tiny_replacement_model` loads; warmed for offline CI


def _first_row(rows):
    return rows[0]  # circuit-tracer attributes one prompt per call, so every batch is one encoded prompt


def _toy_prompt_datamodule_cls():
    from torch.utils.data import DataLoader

    from interpretune.harness.sessions import ExperimentDataModule

    class ToyPromptDataModule(ExperimentDataModule):
        """A datamodule whose test loader serves ``TOY_SESSION_PROMPTS``, one encoded prompt per batch."""

        def test_dataloader(self):
            assert self.tokenizer is not None, "the session configures the datamodule's tokenizer before analysis"
            encoded = [self.tokenizer(prompt, return_tensors="pt") for prompt in TOY_SESSION_PROMPTS]
            return DataLoader(encoded, batch_size=1, collate_fn=_first_row)

    return ToyPromptDataModule


@contextmanager
def toy_replacement_model_loading(seed: int = 670) -> Iterator[None]:
    """Serve the toy session's replacement model where the circuit-tracer adapter would load one from the Hub.

    Only the toy's own model name is served: a session naming any other model is refused, so a test cannot run on a
    stand-in for a model it did not ask for.
    """
    from unittest.mock import patch

    from interpretune.adapters.circuit_tracer import adapter

    def from_pretrained(model_name, transcoder_set, **kwargs):
        if model_name != TOY_SESSION_MODEL or transcoder_set != "toy":
            raise AssertionError(f"the toy session serves only its own model, not {model_name!r} / {transcoder_set!r}")
        model = tiny_gemma2_replacement_model(seed=seed, vocab_size=TOY_SESSION_VOCAB)
        widen_scalars(model)  # placement 'ddp' shards the transcoders with FSDP2
        return model

    with patch.object(adapter.ReplacementModel, "from_pretrained", side_effect=from_pretrained):
        yield


def toy_circuit_tracer_session(max_feature_nodes: int | None = None):
    """An ``ITSession`` of the circuit-tracer composition over nnsight on the tiny Gemma 2, built through the
    public session assembly with a datamodule of a few prompts. Its model loads at ``it_init``, under
    :func:`toy_replacement_model_loading`.

    ``tune_base`` registers the base model, which placement ``tp`` splits. ``max_feature_nodes`` caps each graph's
    features, below which circuit-tracer ranks the features to choose them.
    """
    from interpretune.config.datamodule import ITDataModuleConfig
    from interpretune.config.loading import load_session_cfg
    from interpretune.harness.sessions import HubModelSpec, build_session_body
    from interpretune.session import ITSession

    spec = HubModelSpec(
        family="toy",
        variant="gemma2",
        model_name=TOY_SESSION_MODEL,
        transcoder_set="toy",
        neuronpedia_model="",
        neuronpedia_set="",
        use_chat_template=False,
        composition=("core", "nnsight", "circuit_tracer"),
        module_cls="interpretune.adapters.circuit_tracer.adapter.CircuitTracerModule",
        circuit_tracer_overrides={
            "tune_base": True,
            "dtype": "float32",
            "max_n_logits": 3,
            "batch_size": 8,
            "max_feature_nodes": max_feature_nodes,
            "verbose": False,
            "save_graphs": False,
        },
    )
    session_cfg = load_session_cfg(build_session_body(spec, force_device="cpu"))
    session_cfg.datamodule = _toy_prompt_datamodule_cls()(
        ITDataModuleConfig(model_name_or_path=TOY_SESSION_MODEL, eval_batch_size=1)
    )
    return ITSession(session_cfg)

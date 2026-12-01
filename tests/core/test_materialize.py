"""``HFFromPretrainedConfig.materialize``: building a model that holds only the modules a computation runs.

The checks are bound to what only a subset load produces: the tensors read are counted at the read (a slice indexed),
unloaded parameters are on the meta device, and a forward and backward from a stored state through the loaded modules
match the whole model's exactly.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import interpretune.utils.materialize as materialize
from interpretune.config.mixins import HFFromPretrainedConfig
from interpretune.runners.distributed import params_on_meta
from interpretune.utils import MisconfigurationException

SUFFIX = ["module:model.layers.2", "module:model.layers.3", "module:model.norm", "module:lm_head"]


@pytest.fixture(scope="module")
def tiny_llama(tmp_path_factory):
    """A tiny Llama (attention biases on, so a module owns two parameters) and its saved checkpoint."""
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        attention_bias=True,
        tie_word_embeddings=False,
    )
    model = LlamaForCausalLM(config).eval()
    path = tmp_path_factory.mktemp("llama")
    model.save_pretrained(path)
    return model, path


@pytest.fixture(scope="module")
def tiny_mixtral(tmp_path_factory):
    """A tiny Mixtral saved in its hub layout, whose per-expert tensors the model's weight converters merge."""
    from transformers import MixtralConfig, MixtralForCausalLM

    torch.manual_seed(0)
    config = MixtralConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_local_experts=2,
        num_experts_per_tok=2,
        max_position_embeddings=64,
    )
    model = MixtralForCausalLM(config).eval()
    path = tmp_path_factory.mktemp("mixtral")
    model.save_pretrained(path)
    return model, path


class _CountingOpen:
    """``safe_open`` recording each checkpoint key whose slice is indexed, which is when its bytes are read."""

    reads: list[str] = []

    def __init__(self, file, framework):
        from safetensors import safe_open

        self._handle = safe_open(file, framework=framework)

    def __enter__(self):
        self._handle.__enter__()
        return self

    def __exit__(self, *exc):
        return self._handle.__exit__(*exc)

    def keys(self):
        return self._handle.keys()

    def get_slice(self, key):
        inner, reads = self._handle.get_slice(key), self.reads

        class _Slice:
            def __getitem__(self, index):
                reads.append(key)
                return inner[index]

            def __getattr__(self, name):
                return getattr(inner, name)

        return _Slice()


def _build(model: torch.nn.Module, path, addresses):
    with params_on_meta():
        part = type(model)._from_config(model.config)
    part.eval()
    names = materialize.materialized_parameters(part, addresses)
    materialize.load_materialized(part, str(path), names, torch.device("cpu"), part.dtype)
    materialize.refuse_unmaterialized(part, addresses)
    return part, names


def _suffix_logits(model, state, start, steer):
    """The layers from ``start`` on, the final norm and the head, run from a stored residual state plus
    ``steer``."""
    h = state + steer
    positions = torch.arange(h.shape[1])[None]
    embeddings = model.model.rotary_emb(h, positions)
    for layer in model.model.layers[start:]:
        h = layer(h, position_embeddings=embeddings, attention_mask=None, position_ids=positions)
        h = h[0] if isinstance(h, tuple) else h
    return model.lm_head(model.model.norm(h))


@pytest.mark.parametrize("fixture", ["tiny_llama", "tiny_mixtral"])
def test_loads_only_the_selected_modules_and_matches_the_whole_model_from_a_stored_state(fixture, request, monkeypatch):
    model, path = request.getfixturevalue(fixture)
    _CountingOpen.reads = []
    monkeypatch.setattr(materialize, "_safe_open", _CountingOpen)
    start = model.config.num_hidden_layers - 1 if fixture == "tiny_mixtral" else 2
    addresses = [f"module:model.layers.{i}" for i in range(start, model.config.num_hidden_layers)] + SUFFIX[2:]
    part, names = _build(model, path, addresses)

    whole = model.state_dict()
    for name, param in part.named_parameters():
        if name in names:
            assert torch.equal(param, whole[name]), name
        else:
            assert param.is_meta, name
    read = set(_CountingOpen.reads)
    assert read and len(read) == len(_CountingOpen.reads)  # each tensor read once
    selected = tuple(f".layers.{i}." for i in range(start, model.config.num_hidden_layers)) + (
        "model.norm.",
        "lm_head.",
    )
    assert all(any(s in k for s in selected) for k in read), sorted(read)
    if fixture == "tiny_mixtral":  # the converters merged the selected layer's per-expert tensors, and only those
        assert len([k for k in read if ".experts." in k]) > len([n for n in names if ".experts." in n])

    ids = torch.tensor([[3, 7, 11, 5, 9]])
    with torch.no_grad():
        state = model(ids, output_hidden_states=True).hidden_states[start]
    results = []
    for m in (model, part):
        steer = torch.zeros(model.config.hidden_size, requires_grad=True)
        logits = _suffix_logits(m, state, start, steer)
        logits.logsumexp(-1).sum().backward()
        results.append((logits.detach(), steer.grad))
    assert torch.equal(results[0][0], results[1][0])
    assert torch.equal(results[0][1], results[1][1]) and results[0][1].abs().sum() > 0


def test_a_call_into_an_unloaded_module_is_refused(tiny_llama):
    model, path = tiny_llama
    part, _ = _build(model, path, SUFFIX)
    with pytest.raises(MisconfigurationException, match=r"`model.embed_tokens` was not materialized"):
        part(torch.tensor([[1, 2, 3]]))
    with pytest.raises(MisconfigurationException, match=r"`model.layers.1` was not materialized"):
        part.model.layers[1](torch.zeros(1, 3, 32))  # refused at the layer, before its forward reads an argument
    with pytest.raises(MisconfigurationException, match=r"`model.layers.0.self_attn.q_proj` was not materialized"):
        part.model.layers[0].self_attn.q_proj(torch.zeros(1, 3, 32))


def test_selections_it_cannot_honour_are_refused(tiny_llama):
    model, _ = tiny_llama
    with params_on_meta():
        part = type(model)._from_config(model.config)
    with pytest.raises(MisconfigurationException, match="selects no tensor"):
        materialize.materialized_parameters(part, ["module:model.no_such_module"])
    with pytest.raises(MisconfigurationException, match=r"some but not all of `model.layers.2.self_attn.q_proj`"):
        materialize.materialized_parameters(part, ["model.layers.2.self_attn.q_proj.weight"])


def test_the_config_refuses_what_a_materialized_build_cannot_combine_with():
    HFFromPretrainedConfig(materialize=["layers:13:"], pretrained_kwargs={"device_map": "cuda:0"})
    HFFromPretrainedConfig(materialize=["layers:13:"], pretrained_kwargs={"device_map": 1})
    for clash in ({"meta_init": True}, {"bitsandbytesconfig": {"load_in_4bit": True}}, {"lora_cfg": {"r": 8}}):
        with pytest.raises(MisconfigurationException, match="cannot be combined with"):
            HFFromPretrainedConfig(materialize=["layers:13:"], **clash)
    for device_map in ("auto", {"model.layers.0": 0, "lm_head": 1}):
        with pytest.raises(MisconfigurationException, match="must name\\s+one"):
            HFFromPretrainedConfig(materialize=["layers:13:"], pretrained_kwargs={"device_map": device_map})


def test_the_module_init_builds_loads_and_records_the_device(tiny_llama):
    """``hf_configured_model_init``'s materialized build: the model the mixin returns, and the device it records
    (``model.device`` would read the first parameter, which is on the meta device)."""
    from interpretune.base.components.mixins import HFFromPretrainedMixin

    model, path = tiny_llama
    hf_cfg = HFFromPretrainedConfig(materialize=SUFFIX, pretrained_kwargs={"pretrained_model_name_or_path": str(path)})
    stub = SimpleNamespace(
        hf_cfg=hf_cfg,
        it_cfg=SimpleNamespace(model_class=type(model)),
        _it_state=SimpleNamespace(_device=None),
        _hf_checkpoint_dir=HFFromPretrainedMixin._hf_checkpoint_dir,
    )
    built = HFFromPretrainedMixin._hf_materialized_model_init(stub, model.config, None)
    assert stub._it_state._device == torch.device("cpu")
    assert built.model.embed_tokens.weight.is_meta and not built.lm_head.weight.is_meta
    assert torch.equal(built.lm_head.weight, model.lm_head.weight)


WORKER = Path(__file__).parent / "distributed_materialize_worker.py"


def _launch(checkpoint, out_dir, mode: str) -> list[dict]:
    out_dir.mkdir(exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k not in ("WORLD_SIZE", "RANK", "LOCAL_RANK")}
    env["CUDA_VISIBLE_DEVICES"] = ""
    worker = [str(WORKER), "--checkpoint", str(checkpoint), "--out-dir", str(out_dir), "--mode", mode]
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node", "2", *worker]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
    assert proc.returncode == 0, f"ddp run failed:\n{proc.stdout[-3000:]}\n{proc.stderr[-6000:]}"
    return [json.loads((out_dir / f"rank{rank}.json").read_text(encoding="utf-8")) for rank in range(2)]


@pytest.mark.skipif(sys.platform != "linux", reason="two gloo ranks under torch.distributed.run, on Linux only")
@pytest.mark.skipif(not torch.distributed.is_available(), reason="torch.distributed is unavailable")
@pytest.mark.parametrize("mode", ["materialized", "whole"])
def test_ddp_trains_over_a_frozen_model_moving_only_trainable_tensors(tiny_llama, tmp_path, mode):
    """Two ranks training a steering vector (and a frozen weight thawed after placement) over a frozen model, built
    with ``materialize`` or loaded whole, match one process on both inputs step for step.

    Unloaded weights stay on the meta device and frozen ones out of FSDP2, so the collectives move only the trainable
    tensors, where a model frozen only after placement has FSDP2 copy its frozen weights on every pass.
    """
    _, path = tiny_llama
    steps = 3  # the worker's STEPS
    for record in _launch(path, tmp_path / mode, mode):
        assert record["steer_type"] == "DTensor" and record["thawed_type"] == "Parameter"
        assert (record["meta_params"] > 0) == (mode == "materialized")
        assert record["steer_moved"] > 0
        assert max(record["steer_diffs"]) < 1e-6 and max(record["thawed_diffs"]) < 1e-6
        # a parameter attached after placement is neither managed nor hooked, so an optimizer holding it is refused
        assert (
            "without their gradients being synchronized" in record["late_refused"]
            and ": late." in record["late_refused"]
        )
        # per step: one all-reduce of the steering vector's gradient (FSDP2's) and one of the thawed weight's (its
        # hook); no gather, and an unsharded buffer for the steering vector alone
        assert set(record["calls"]) == {"all_reduce", "alloc_storage"}
        assert record["elements"]["all_reduce"] == steps * (record["steer_elements"] + record["thawed_elements"])
        assert record["elements"]["alloc_storage"] == steps * record["steer_elements"]


@pytest.mark.skipif(sys.platform != "linux", reason="two gloo ranks under torch.distributed.run, on Linux only")
@pytest.mark.skipif(not torch.distributed.is_available(), reason="torch.distributed is unavailable")
def test_ddp_copies_frozen_weights_it_manages_on_every_pass(tiny_llama, tmp_path):
    """The instrument's positive control: a model placed trainable and frozen afterwards (as a schedule set up
    after placement freezes it) stays managed by FSDP2, which gives every frozen weight an unsharded buffer each
    pass."""
    _, path = tiny_llama
    for record in _launch(path, tmp_path / "managed", "managed"):
        assert record["elements"]["alloc_storage"] >= record["frozen_elements"] > 0


def test_placements_other_than_one_ddp_unit_are_refused():
    from interpretune.runners.distributed import DistributedRun, _refuse_materialized_placement

    _refuse_materialized_placement(DistributedRun("ddp", rank=0, local_rank=0, world_size=2), None, None)
    for placement in ("fsdp2", "tp"):
        with pytest.raises(MisconfigurationException, match=f"not '{placement}'"):
            _refuse_materialized_placement(DistributedRun(placement, rank=0, local_rank=0, world_size=2), None, None)
    with pytest.raises(MisconfigurationException, match="`fsdp_plan` and `fsdp_default_kwargs` do not apply"):
        _refuse_materialized_placement(DistributedRun("ddp", rank=0, local_rank=0, world_size=2), {"x": {}}, None)

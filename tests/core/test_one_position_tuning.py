"""Training an edit at one position per row from a prefix cache equals training it over the full sequence.

A one-position batch runs each row's read token alone, reading the earlier tokens from a cache built without gradients.
These tests hold its logits at the read position, and the gradient of a summed loss with respect to an attached edit,
to a full-sequence forward that edits each row at its read position (#1306's ``row_positions``). The models are tiny and
randomly initialized: an Inkling 2 Mini architecture (a looped model with sliding-window, full and short-convolution
layers, whose cache holds convolution states written in place), with the edit bound to one pass of a looped layer, and a
dense Llama. Positive controls show the comparison can fail: dropped position ids, a dropped padding mask, collated
convolution states from the wrong row, and a cache copy that shares its convolution states.
"""

from __future__ import annotations

import copy

import pytest
import torch
from torch import nn

from interpretune.analysis.backends.prefix_cache import fresh_prefix_cache
from interpretune.tuning.interventions import LearnedOperand, OpIntervention, attach_intervention
from interpretune.tuning.one_position import collate_one_position, one_position_batch, row_prefix_cache

TOL = 1e-4  # fp32; a one-query path and a full-sequence path reduce in different orders
POSITIONS = (5, 9, 13)  # below the tiny model's sliding window of 8, and past it
VOCAB, HIDDEN = 64, 64

inkling = pytest.importorskip("transformers.models.inkling2_loop.modeling_inkling2_loop")


def _inkling() -> nn.Module:
    from transformers import Inkling2LoopTextConfig

    cfg = Inkling2LoopTextConfig(
        vocab_size=VOCAB,
        unpadded_vocab_size=VOCAB,
        hidden_size=HIDDEN,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=16,
        sliding_window_size=8,
        d_rel=4,
        rel_extent=16,
        layer_types=["hybrid_sliding", "hybrid_sliding", "hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid"],
        max_position_embeddings=128,
        moe_intermediate_size=32,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_layers_per_attn_res_block=2,
        loop_layer_index_start=2,
        loop_layer_index_end=4,
        loop_num_passes=3,
        loop_gate_rank=8,
        # the checkpoint's floor is 8192; at 4 the position-scaled norms read the position ids at these lengths, so a
        # wrong position id shows
        log_scaling_n_floor=4,
        log_scaling_alpha=0.5,
    )
    cfg._attn_implementation = "eager"
    torch.manual_seed(0)
    model = inkling.Inkling2LoopForCausalLM(cfg).float().eval()
    with torch.no_grad():  # zero-initialized queries, convolutions and gates would make the softmaxes uniform
        for name, param in model.named_parameters():
            if param.numel() and float(param.abs().max()) == 0.0 and "e_score_correction_bias" not in name:
                param.normal_(0.0, 0.5)
    for param in model.parameters():
        param.requires_grad_(False)
    return model


def _llama() -> nn.Module:
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    cfg._attn_implementation = "eager"
    torch.manual_seed(0)
    model = LlamaForCausalLM(cfg).float().eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


class Root(nn.Module):
    """An interpretune-like root holding the HF model as ``model``, where the intervention seam finds it."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, **kwargs):
        return self.model(**kwargs)


ARCH = "Inkling2LoopForCausalLM"
#: The tiny model's execution: layers 0 and 1, then layers 2 and 3 three times, then layers 4 and 5.
DOC = {
    "schema_version": 7,
    "architecture": ARCH,
    "components": {"blocks.{i}": {"module": "model.layers.{i}", "kind": "block"}},
    "execution": {
        "depth": 6,
        "loops": [{"start": 2, "stop": 4, "passes": 3}],
        "sites": {"state.active": {"module": "model.layers.{i}", "output": [], "layers": "0:6"}},
    },
}
#: Pass-bound sites on every kind of visit: before the loop, a loop layer's first and last pass, and after it.
SITES = {
    "prelude": "point:state.active & layers:1",
    "pass 1": "point:state.active & layers:3 & passes:1",
    "pass 3": "point:state.active & layers:2 & passes:3",
    "coda": "point:state.active & layers:4",
}


@pytest.fixture(scope="module")
def inkling_map():
    from venngram.maps import from_document, register, unregister

    register(from_document(DOC))
    try:
        yield
    finally:
        unregister(ARCH)


@pytest.fixture(scope="module")
def tiny_inkling(inkling_map):
    return _inkling()


def _rows(seed: int, lengths=(9, 14, 16)) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Right-padded token ids for rows of ``lengths`` tokens, their mask, and one target per row."""
    gen = torch.Generator().manual_seed(seed)
    ids = torch.zeros((len(lengths), max(lengths)), dtype=torch.long)
    mask = torch.zeros_like(ids)
    for b, n in enumerate(lengths):
        ids[b, :n] = torch.randint(1, VOCAB, (n,), generator=gen)
        mask[b, :n] = 1
    return ids, mask, torch.randint(0, VOCAB, (len(lengths),), generator=gen)


def _edit(root: Root, site: str, seed: int) -> OpIntervention:
    operand = LearnedOperand(HIDDEN, 0.0)
    with torch.no_grad():
        operand.value.copy_(torch.randn(HIDDEN, generator=torch.Generator().manual_seed(seed)) * 0.3)
    return attach_intervention(root, "edit", OpIntervention("add", operand), site)


def _detach(root: Root) -> None:
    from interpretune.tuning.interventions import detach_intervention

    detach_intervention(root, "edit")


def _full(root: Root, edit: OpIntervention, ids, mask, targets) -> tuple[torch.Tensor, torch.Tensor]:
    """The reference: the whole right-padded sequence, each row edited at its read position."""
    edit.row_positions = POSITIONS
    try:
        logits = root(input_ids=ids, attention_mask=mask).logits[torch.arange(len(POSITIONS)), list(POSITIONS)]
    finally:
        edit.row_positions = None
    return _loss_grad(edit, logits, targets)


def _one(root: Root, edit: OpIntervention, batch: dict, targets) -> tuple[torch.Tensor, torch.Tensor]:
    return _loss_grad(edit, root(**batch).logits[:, -1], targets)


def _loss_grad(edit: OpIntervention, logits: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    loss = nn.functional.cross_entropy(logits, targets, reduction="sum")
    (grad,) = torch.autograd.grad(loss, edit.operand.value)
    return logits.detach(), grad


def _collated(model: nn.Module, ids: torch.Tensor, mask: torch.Tensor, edits=()) -> dict:
    caches = [row_prefix_cache(model, ids[b, :p], read_edits=edits) for b, p in enumerate(POSITIONS)]
    reads = [int(ids[b, p]) for b, p in enumerate(POSITIONS)]
    return collate_one_position(model, caches, reads, POSITIONS)


def _worst(a: tuple[torch.Tensor, torch.Tensor], b: tuple[torch.Tensor, torch.Tensor]) -> tuple[float, float]:
    return float((a[0] - b[0]).abs().max()), float((a[1] - b[1]).abs().max())


class TestLoopedModelParity:
    @pytest.mark.parametrize("visit", list(SITES))
    @pytest.mark.parametrize("form", ["padded prefill", "collated"])
    def test_logits_and_edit_gradient_equal_the_full_sequence(self, tiny_inkling, visit, form):
        root = Root(tiny_inkling)
        ids, mask, targets = _rows(seed=200 + list(SITES).index(visit))
        edit = _edit(root, SITES[visit], seed=7)
        try:
            ref = _full(root, edit, ids, mask, targets)
            if form == "padded prefill":
                batch = one_position_batch(tiny_inkling, ids, POSITIONS, mask, read_edits=[edit])
            else:
                batch = _collated(tiny_inkling, ids, mask, edits=[edit])
            got = _one(root, edit, batch, targets)
        finally:
            _detach(root)
        dl, dg = _worst(ref, got)
        assert float(ref[1].abs().max()) > 0  # the edit reaches the loss
        assert dl < TOL and dg < TOL, f"{visit} [{form}]: logits {dl:.2e}, gradient {dg:.2e}"

    def test_left_padded_input_reads_each_rows_own_positions(self, tiny_inkling):
        """A left-padded batch names the same tokens as a right-padded one, so its one-position batch is
        identical."""
        ids, mask, _ = _rows(seed=3)
        width = ids.shape[1]
        left_ids, left_mask = torch.zeros_like(ids), torch.zeros_like(mask)
        for b in range(ids.shape[0]):
            n = int(mask[b].sum())
            left_ids[b, width - n :], left_mask[b, width - n :] = ids[b, :n], 1
        right = one_position_batch(tiny_inkling, ids, POSITIONS, mask)
        left = one_position_batch(tiny_inkling, left_ids, POSITIONS, left_mask)
        for key in ("input_ids", "attention_mask", "position_ids"):
            assert torch.equal(right[key], left[key])
        with torch.no_grad():
            assert torch.equal(tiny_inkling(**right).logits, tiny_inkling(**left).logits)


class TestPositiveControls:
    """Each broken construction moves the read logits by at least 100 times the worst parity difference."""

    @pytest.fixture(scope="class")
    def reference(self, tiny_inkling):
        root = Root(tiny_inkling)
        ids, mask, targets = _rows(seed=300)
        edit = _edit(root, SITES["pass 3"], seed=7)
        try:
            ref = _full(root, edit, ids, mask, targets)
            got = _one(root, edit, one_position_batch(tiny_inkling, ids, POSITIONS, mask, read_edits=[edit]), targets)
        finally:
            _detach(root)
        return ids, mask, ref[0], max(_worst(ref, got)[0], 1e-9)

    def _moved(self, model, batch, ref_logits) -> float:
        with torch.no_grad():
            return float((model(**batch).logits[:, -1] - ref_logits).abs().max())

    def test_without_position_ids_the_rows_read_the_padded_length(self, tiny_inkling, reference):
        ids, mask, ref_logits, worst = reference
        batch = one_position_batch(tiny_inkling, ids, POSITIONS, mask)
        del batch["position_ids"]
        assert self._moved(tiny_inkling, batch, ref_logits) > 100 * worst

    def test_without_the_padding_mask_the_pads_read_as_tokens(self, tiny_inkling, reference):
        ids, mask, ref_logits, worst = reference
        batch = one_position_batch(tiny_inkling, ids, POSITIONS, mask)
        del batch["attention_mask"]
        assert self._moved(tiny_inkling, batch, ref_logits) > 100 * worst

    def test_collated_convolution_states_from_the_wrong_row_move_the_logits(self, tiny_inkling, reference):
        ids, mask, ref_logits, worst = reference
        caches = [row_prefix_cache(tiny_inkling, ids[b, :p]) for b, p in enumerate(POSITIONS)]
        batch = collate_one_position(tiny_inkling, caches, [int(ids[b, p]) for b, p in enumerate(POSITIONS)], POSITIONS)
        cache = batch["cache"]
        for layer in cache.layers:
            for i, state in getattr(layer, "conv_states", {}).items():
                if state is not None:
                    layer.conv_states[i] = state[:1].expand_as(state).clone()
        with torch.no_grad():
            moved = float((tiny_inkling(**batch).logits[1:, -1] - ref_logits[1:]).abs().max())
        assert moved > 100 * worst  # row 0 keeps its own states, so rows 1 and 2 carry the control


class TestFreshCopyOfAHybridCache:
    def _cache_and_step(self, model):
        ids, mask, _ = _rows(seed=11)
        batch = one_position_batch(model, ids, POSITIONS, mask)
        return batch.pop("cache"), batch

    def test_each_copy_replays_the_same_prefix(self, tiny_inkling):
        cache, step = self._cache_and_step(tiny_inkling)
        saved = copy.deepcopy(cache)
        with torch.no_grad():
            first = tiny_inkling(**step, cache=fresh_prefix_cache(cache)).logits
            second = tiny_inkling(**step, cache=fresh_prefix_cache(cache)).logits
        assert torch.equal(first, second)
        for kept, layer in zip(saved.layers, cache.layers):
            for i, state in kept.conv_states.items():
                assert state is None or torch.equal(state, layer.conv_states[i])

    def test_a_copy_sharing_the_convolution_states_does_not(self, tiny_inkling):
        """The control: a structure-only copy lets the first forward overwrite the states the second one reads."""
        cache, step = self._cache_and_step(tiny_inkling)

        def shallow(c):
            fresh = copy.copy(c)
            fresh.layers = [copy.copy(layer) for layer in c.layers]
            return fresh

        with torch.no_grad():
            first = tiny_inkling(**step, cache=shallow(cache)).logits
            second = tiny_inkling(**step, cache=shallow(cache)).logits
        assert float((first - second).abs().max()) > 1e-3


class TestDenseModel:
    @pytest.mark.parametrize("form", ["padded prefill", "collated"])
    def test_a_dense_model_matches_the_full_sequence(self, form):
        model = _llama()
        root = Root(model)
        ids, mask, targets = _rows(seed=21)
        edit = attach_intervention(
            root, "edit", OpIntervention("add", LearnedOperand(HIDDEN, 0.1)), "model.model.layers.1"
        )
        try:
            ref = _full(root, edit, ids, mask, targets)
            if form == "padded prefill":
                batch = one_position_batch(model, ids, POSITIONS, mask, read_edits=[edit])
            else:
                batch = _collated(model, ids, mask, edits=[edit])
            got = _one(root, edit, batch, targets)
        finally:
            _detach(root)
        dl, dg = _worst(ref, got)
        assert dl < TOL and dg < TOL, f"[{form}]: logits {dl:.2e}, gradient {dg:.2e}"


class TestPrefixHead:
    """The prefix pass keeps only its cache, so it asks the head for one column rather than every prefix
    position."""

    @pytest.mark.parametrize("arch", ["looped", "dense"])
    @pytest.mark.parametrize("form", ["padded prefill", "collated"])
    def test_the_prefix_forward_runs_the_head_on_one_column(self, request, arch, form):
        model = request.getfixturevalue("tiny_inkling") if arch == "looped" else _llama()
        ids, mask, _ = _rows(seed=21)
        columns: list[int] = []
        handle = model.get_output_embeddings().register_forward_pre_hook(
            lambda _m, args: columns.append(args[0].shape[1])
        )
        try:
            with torch.no_grad():
                model(input_ids=ids[:, :5])  # control: a forward without a count runs the head on every column
            control = columns.pop()
            if form == "padded prefill":
                one_position_batch(model, ids, POSITIONS, mask)
            else:
                _collated(model, ids, mask)
        finally:
            handle.remove()
        assert control == 5
        assert columns and all(n == 1 for n in columns), f"[{arch}, {form}] head columns per prefix forward: {columns}"


class TestRefusals:
    @pytest.fixture(scope="class")
    def model(self):
        return _llama()

    def test_gradient_checkpointing_is_refused(self):
        model = _llama()
        model.gradient_checkpointing_enable()
        ids, mask, _ = _rows(seed=1)
        with pytest.raises(RuntimeError, match="drops the cache from a checkpointed layer"):
            one_position_batch(model, ids, POSITIONS, mask)
        with pytest.raises(RuntimeError, match="gradient checkpointing enabled"):
            collate_one_position(model, [], [], [])

    @pytest.mark.parametrize("positions", [(0, 9, 13), (5, 9, 16)])
    def test_a_read_position_without_an_earlier_token_or_past_the_row_is_refused(self, model, positions):
        ids, mask, _ = _rows(seed=1)
        with pytest.raises(ValueError, match="must name a token after the first and within its"):
            one_position_batch(model, ids, positions, mask)

    def test_one_read_position_per_row(self, model):
        ids, mask, _ = _rows(seed=1)
        with pytest.raises(ValueError, match="2 entries for 3 rows"):
            one_position_batch(model, ids, POSITIONS[:2], mask)

    def test_a_row_whose_mask_is_not_contiguous_is_refused(self, model):
        ids, mask, _ = _rows(seed=1)
        mask[0, 3] = 0
        with pytest.raises(ValueError, match="row 0's attention mask is not one contiguous run"):
            one_position_batch(model, ids, POSITIONS, mask)

    def test_a_cache_holding_another_prefix_length_is_refused(self, model):
        ids, _, _ = _rows(seed=1)
        caches = [row_prefix_cache(model, ids[b, : p - 1]) for b, p in enumerate(POSITIONS)]
        with pytest.raises(ValueError, match="row 0's cache holds 4 tokens but its read position is 5"):
            collate_one_position(model, caches, [1, 2, 3], POSITIONS)

    def test_collation_needs_one_cache_token_and_position_per_row(self, model):
        ids, _, _ = _rows(seed=1)
        caches = [row_prefix_cache(model, ids[b, :p]) for b, p in enumerate(POSITIONS)]
        with pytest.raises(ValueError, match="got 3 caches, 2 read tokens and 3 read positions"):
            collate_one_position(model, caches, [1, 2], POSITIONS)

    def test_a_model_without_a_cache_argument_is_refused(self):
        class NoCache(nn.Module):
            def forward(self, input_ids, attention_mask=None, position_ids=None, use_cache=None):
                raise AssertionError("not reached")

        with pytest.raises(TypeError, match="takes neither `cache` nor `past_key_values`"):
            from interpretune.tuning.one_position import _cache_kwarg

            _cache_kwarg(NoCache())


class TestReadEdits:
    """The prefix is the unedited model's: read-position edits are paused for it, and every other edit acts on
    it."""

    def test_an_attached_intervention_without_read_edits_is_refused(self):
        model = _llama()
        root = Root(model)
        attach_intervention(root, "edit", OpIntervention("add", LearnedOperand(HIDDEN, 0.1)), "model.model.layers.1")
        ids, mask, _ = _rows(seed=1)
        with pytest.raises(
            ValueError, match=r"1 intervention\(s\) are attached to LlamaForCausalLM \(OpIntervention\)"
        ):
            one_position_batch(model, ids, POSITIONS, mask)
        with pytest.raises(ValueError, match="name the ones that act at the read position"):
            row_prefix_cache(model, ids[0, :5])

    def test_read_edits_naming_an_unattached_intervention_is_refused(self):
        model = _llama()
        ids, mask, _ = _rows(seed=1)
        with pytest.raises(ValueError, match="read_edits holds 1 intervention.* not attached to LlamaForCausalLM"):
            one_position_batch(model, ids, POSITIONS, mask, read_edits=[OpIntervention("add", LearnedOperand(HIDDEN))])

    def test_the_prefix_built_with_the_read_edit_active_is_wrong(self):
        """The control for the pause: an edit left active while the prefix is built edits every prefix position."""
        model = _llama()
        root = Root(model)
        ids, mask, targets = _rows(seed=21)
        edit = attach_intervention(
            root, "edit", OpIntervention("add", LearnedOperand(HIDDEN, 0.1)), "model.model.layers.1"
        )
        try:
            ref = _full(root, edit, ids, mask, targets)
            right = _one(root, edit, one_position_batch(model, ids, POSITIONS, mask, read_edits=[edit]), targets)
            wrong = _one(root, edit, one_position_batch(model, ids, POSITIONS, mask, read_edits=()), targets)
        finally:
            _detach(root)
        worst = max(_worst(ref, right)[0], 1e-9)
        assert _worst(ref, wrong)[0] > 100 * worst

    def test_a_frozen_edit_on_every_position_edits_the_prefix_too(self):
        """An intervention left out of ``read_edits`` acts on the prefix, as on the full sequence's every
        position."""
        model = _llama()
        root = Root(model)
        ids, mask, targets = _rows(seed=22)
        frozen = attach_intervention(
            root, "frozen", OpIntervention("add", LearnedOperand(HIDDEN, 0.2)), "model.model.layers.0"
        )
        frozen.requires_grad_(False)
        edit = attach_intervention(
            root, "edit", OpIntervention("add", LearnedOperand(HIDDEN, 0.1)), "model.model.layers.1"
        )
        try:
            ref = _full(root, edit, ids, mask, targets)
            got = _one(root, edit, one_position_batch(model, ids, POSITIONS, mask, read_edits=[edit]), targets)
        finally:
            _detach(root)
            from interpretune.tuning.interventions import detach_intervention

            detach_intervention(root, "frozen")
        dl, dg = _worst(ref, got)
        assert dl < TOL and dg < TOL, f"logits {dl:.2e}, gradient {dg:.2e}"

    def test_a_paused_pass_bound_edit_keeps_counting_calls(self, tiny_inkling):
        """Pausing skips the edit, not the hook: after a paused forward the next forward still edits its own
        pass."""
        from interpretune.tuning.interventions import paused_interventions

        root = Root(tiny_inkling)
        ids, mask, _ = _rows(seed=5)
        with torch.no_grad():
            clean = tiny_inkling(input_ids=ids, attention_mask=mask).logits
        edit = _edit(root, SITES["pass 3"], seed=7)
        try:
            with torch.no_grad():
                with paused_interventions([edit]):
                    paused = tiny_inkling(input_ids=ids, attention_mask=mask).logits
                edited = tiny_inkling(input_ids=ids, attention_mask=mask).logits
        finally:
            _detach(root)
        assert torch.equal(paused, clean)
        assert float((edited - clean).abs().max()) > 1e-3

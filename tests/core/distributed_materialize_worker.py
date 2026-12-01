"""One rank of a frozen small Llama placed with ``ddp`` (``tests/core/test_materialize.py``).

With ``--mode materialized``, every rank builds the model's layers 2 and 3, final norm and head from the checkpoint (as
``HFFromPretrainedConfig.materialize`` does) and freezes them; a trainable steering vector sits beside them, and after
placement one frozen loaded weight is thawed, as a later phase of a schedule would. Each rank trains both for
``STEPS`` AdamW steps from its own stored state (its own input), and the values after each step are compared with one
process training the same tensors on both inputs (the mean of the two losses) over the whole model. Every collective
FSDP2 or the placement issues during training is counted, with the elements it moves.

With ``--mode whole``, the whole model is loaded and frozen before placement, then trained and compared the same way.

With ``--mode managed``, the whole model is placed trainable and frozen only afterwards (as a schedule set up after
placement freezes it), and one forward and backward is counted: what FSDP2 moves for the frozen weights it manages.

Writes ``<out_dir>/rank<rank>.json``.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import torch
from torch import nn

START = 2
STEPS = 3
THAWED = "model.layers.3.mlp.down_proj.weight"
ADDRESSES = ["module:model.layers.2", "module:model.layers.3", "module:model.norm", "module:lm_head"]


def suffix(model: nn.Module, state: torch.Tensor, steer: torch.Tensor) -> torch.Tensor:
    """The layers from ``START`` on, the final norm and the head, run from a stored residual state plus
    ``steer``."""
    h = state + steer
    positions = torch.arange(h.shape[1])[None]
    embeddings = model.model.rotary_emb(h, positions)
    for layer in model.model.layers[START:]:
        h = layer(h, position_embeddings=embeddings, attention_mask=None, position_ids=positions)
        h = h[0] if isinstance(h, tuple) else h
    return model.lm_head(model.model.norm(h))


class Holder(nn.Module):
    """The model and a trainable steering vector added to the stored state."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model
        self.steer = nn.Parameter(torch.zeros(model.config.hidden_size))

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return suffix(self.model, state, self.steer)


def _states(checkpoint: str, ranks: int) -> list[torch.Tensor]:
    from transformers import LlamaForCausalLM

    whole = LlamaForCausalLM.from_pretrained(checkpoint).eval()
    with torch.no_grad():
        return [
            whole(torch.tensor([[3 + r, 7, 11, 5, 9]]), output_hidden_states=True).hidden_states[START]
            for r in range(ranks)
        ]


def _full(t: torch.Tensor) -> torch.Tensor:
    from torch.distributed.tensor import DTensor

    return (t.full_tensor() if isinstance(t, DTensor) else t).detach().clone()


def _reference(checkpoint: str, states: list[torch.Tensor]) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """One process, the whole model: the steering vector and the thawed weight after each step on both inputs."""
    from transformers import LlamaForCausalLM

    holder = Holder(LlamaForCausalLM.from_pretrained(checkpoint).eval())
    holder.model.requires_grad_(False)
    thawed = holder.model.get_parameter(THAWED)
    thawed.requires_grad_(True)
    optimizer = torch.optim.AdamW([holder.steer, thawed], lr=1e-2)
    out = []
    for _ in range(STEPS):
        optimizer.zero_grad()
        torch.stack([holder(s).logsumexp(-1).sum() for s in states]).mean().backward()
        optimizer.step()
        out.append((holder.steer.detach().clone(), thawed.detach().clone()))
    return out


class _Counted:
    """Wraps the collectives FSDP2 and the placement call, counting calls and elements by operation, and FSDP2's
    allocation of unsharded parameter storage (``alloc_storage``), which it makes on every unshard even when the
    shard group is one rank and no collective runs."""

    NAMES = ("all_gather_single", "reduce_scatter_single", "all_reduce")

    def __init__(self) -> None:
        import torch.distributed as dist

        self.calls: collections.Counter = collections.Counter()
        self.elements: collections.Counter = collections.Counter()
        self._orig = {name: getattr(dist, name) for name in self.NAMES if hasattr(dist, name)}
        for name, fn in self._orig.items():
            setattr(dist, name, self._wrap(name, fn))
        from torch.distributed.fsdp._fully_shard import _fsdp_param_group

        self._group, self._alloc = _fsdp_param_group, _fsdp_param_group.alloc_storage
        _fsdp_param_group.alloc_storage = self._wrap("alloc_storage", self._alloc)

    def _wrap(self, name, fn):
        def counted(*args, **kwargs):
            tensor = next((a for a in args if isinstance(a, torch.Tensor)), None)
            self.calls[name] += 1
            self.elements[name] += tensor.numel() if tensor is not None else 0
            return fn(*args, **kwargs)

        return counted

    def restore(self) -> None:
        import torch.distributed as dist

        for name, fn in self._orig.items():
            setattr(dist, name, fn)
        self._group.alloc_storage = self._alloc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--mode", choices=("materialized", "whole", "managed"), default="materialized")
    args = parser.parse_args()

    from transformers import AutoConfig, LlamaForCausalLM

    from interpretune.runners.distributed import (
        init_process_group,
        params_on_meta,
        place_module,
        refuse_unsynchronized,
        resolve_placement,
    )
    from interpretune.utils.materialize import load_materialized, materialized_parameters, refuse_unmaterialized
    from interpretune.utils import MisconfigurationException

    run = resolve_placement("ddp")
    assert run is not None
    init_process_group(run)
    states = _states(args.checkpoint, run.world_size)
    if args.mode in ("whole", "managed"):
        model = LlamaForCausalLM.from_pretrained(args.checkpoint).eval()
    else:
        with params_on_meta():
            model = LlamaForCausalLM._from_config(AutoConfig.from_pretrained(args.checkpoint))
        model.eval()
        names = materialized_parameters(model, ADDRESSES)
        load_materialized(model, args.checkpoint, names, torch.device("cpu"), model.dtype)
        refuse_unmaterialized(model, ADDRESSES)
    holder = Holder(model)
    if args.mode != "managed":
        model.requires_grad_(False)
    place_module(holder, run)
    if args.mode == "managed":
        model.requires_grad_(False)
    frozen_elements = sum(p.numel() for n, p in holder.named_parameters() if n != "steer" and not p.is_meta)
    out: dict = {
        "steer_type": type(holder.steer).__name__,
        "meta_params": sum(p.is_meta for p in holder.parameters()),
        "steer_elements": holder.steer.numel(),
        "frozen_elements": frozen_elements,
    }
    counted = _Counted()
    if args.mode == "managed":
        holder(states[run.rank]).logsumexp(-1).sum().backward()
    else:
        thawed = holder.model.get_parameter(THAWED)
        thawed.requires_grad_(True)
        out["thawed_type"], out["thawed_elements"] = type(thawed).__name__, thawed.numel()
        optimizer = torch.optim.AdamW([holder.steer, thawed], lr=1e-2)
        refuse_unsynchronized(holder, [optimizer], run)  # FSDP2 manages one, the other's hook averages it
        late = nn.Parameter(torch.zeros(4))  # attached after placement: nothing would synchronize it
        holder.register_parameter("late", late)
        try:
            refuse_unsynchronized(holder, [torch.optim.AdamW([holder.steer, late])], run)
        except MisconfigurationException as err:  # recorded for the test to match
            out["late_refused"] = str(err)
        del holder.late
        placed = []
        for _ in range(STEPS):
            optimizer.zero_grad()
            holder(states[run.rank]).logsumexp(-1).sum().backward()
            optimizer.step()
            placed.append((_full(holder.steer), _full(thawed)))
        counted.restore()
        reference = _reference(args.checkpoint, states)
        out["steer_diffs"] = [(p[0] - r[0]).abs().max().item() for p, r in zip(placed, reference, strict=True)]
        out["thawed_diffs"] = [(p[1] - r[1]).abs().max().item() for p, r in zip(placed, reference, strict=True)]
        out["steer_moved"] = (reference[-1][0] - reference[0][0]).abs().max().item()
    counted.restore()
    out["calls"], out["elements"] = dict(counted.calls), dict(counted.elements)
    Path(args.out_dir, f"rank{run.rank}.json").write_text(json.dumps(out), encoding="utf-8")


if __name__ == "__main__":
    main()

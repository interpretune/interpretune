"""One rank of the two-rank check of the ``'expert_tp'`` style on small experts modules of each layout transformers'
experts decorator declares: the gate and up projections concatenated or interleaved in ``gate_up_proj``, and the
stacked weights transposed or not.

Each rank builds the same module twice (seeded), splits one under ``tp`` with an explicit plan, and runs both on the
same routed tokens, through the module's own forward (``eager``) and through transformers' ``grouped_mm`` kernel.
``--control layout`` slices the packed weight as though its layout were the other one.

Writes ``<out_dir>/rank<rank>.json``: per case, the largest distance of the split module's output, its inputs'
gradients (hidden states and routing weights) and its weights' whole gradients from the whole module's.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

# `grouped_mm` needs strides of whole multiples of 16 bytes, so each rank's slice is 8 fp32 columns
EXPERTS, HIDDEN, INTERMEDIATE, TOKENS, TOP_K = 4, 16, 16, 10, 2


def experts_class(concatenated: bool, transposed: bool) -> type[nn.Module]:
    from transformers.integrations.moe import use_experts_implementation

    @use_experts_implementation(is_concatenated=concatenated, is_transposed=transposed)
    class Experts(nn.Module):
        def __init__(self, config: SimpleNamespace) -> None:
            super().__init__()
            self.num_experts = EXPERTS
            generator = torch.Generator().manual_seed(0)
            gate_up = (HIDDEN, 2 * INTERMEDIATE) if transposed else (2 * INTERMEDIATE, HIDDEN)
            down = (INTERMEDIATE, HIDDEN) if transposed else (HIDDEN, INTERMEDIATE)
            self.gate_up_proj = nn.Parameter(torch.randn(EXPERTS, *gate_up, generator=generator))
            self.down_proj = nn.Parameter(torch.randn(EXPERTS, *down, generator=generator))

        def _apply_gate(self, gate_up: torch.Tensor) -> torch.Tensor:
            gate, up = gate_up.chunk(2, dim=-1) if concatenated else (gate_up[..., ::2], gate_up[..., 1::2])
            return nn.functional.silu(gate) * up

        def forward(
            self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
        ) -> torch.Tensor:
            out = torch.zeros_like(hidden_states)
            for expert in range(self.num_experts):
                token, slot = torch.where(top_k_index == expert)
                gate_up, down = self.gate_up_proj[expert], self.down_proj[expert]
                h = self._apply_gate(hidden_states[token] @ (gate_up if transposed else gate_up.T))
                h = h @ (down if transposed else down.T)
                out = out.index_add(0, token, h * top_k_weights[token, slot, None])
            return out

    return Experts


class Holder(nn.Module):
    def __init__(self, experts: nn.Module) -> None:
        super().__init__()
        self.experts = experts

    def forward(self, *args: torch.Tensor) -> torch.Tensor:
        return self.experts(*args)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--control", choices=("layout",), default=None)
    args = parser.parse_args()

    import interpretune.runners.distributed as distributed
    from interpretune.runners.distributed import init_process_group, place_module, resolve_placement

    run = resolve_placement("tp")
    assert run is not None
    init_process_group(run)
    if args.control == "layout":
        check = distributed._ExpertTensorParallel.check
        distributed._ExpertTensorParallel.check = lambda self, *a: (*check(self, *a)[:2], not check(self, *a)[2])  # type: ignore
    generator = torch.Generator().manual_seed(1)
    hidden = torch.randn(TOKENS, HIDDEN, generator=generator)
    index = torch.stack([torch.randperm(EXPERTS, generator=generator)[:TOP_K] for _ in range(TOKENS)])
    weights = torch.rand(TOKENS, TOP_K, generator=generator).softmax(-1)
    probe = torch.randn(TOKENS, HIDDEN, generator=generator)
    record: dict[str, dict[str, float]] = {}
    for concatenated, transposed, kernel in itertools.product((True, False), (False, True), ("eager", "grouped_mm")):
        cls = experts_class(concatenated, transposed)
        config = SimpleNamespace(_experts_implementation=kernel)
        placed, whole = Holder(cls(config)), Holder(cls(config))
        place_module(placed, run, tp_plan={r"experts$": {"style": distributed.EXPERT_TP_STYLE}})
        results = {}
        for name, holder in (("placed", placed), ("whole", whole)):
            x, w = hidden.clone().requires_grad_(True), weights.clone().requires_grad_(True)
            out = holder(x, index, w)
            (out * probe).sum().backward()
            grads = {n: p.grad for n, p in holder.experts.named_parameters()}
            grads = {n: g.full_tensor() if hasattr(g, "full_tensor") else g for n, g in grads.items()}
            results[name] = {"output": out.detach(), "hidden_grad": x.grad, "weights_grad": w.grad, **grads}
        case = f"{'concatenated' if concatenated else 'interleaved'}-{'transposed' if transposed else 'plain'}-{kernel}"
        record[case] = {
            n: float((v - results["whole"][n]).abs().max() / results["whole"][n].abs().max())
            for n, v in results["placed"].items()
        }
    Path(args.out_dir, f"rank{run.rank}.json").write_text(json.dumps(record), encoding="utf-8")


if __name__ == "__main__":
    main()

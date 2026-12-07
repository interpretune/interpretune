"""One rank of a run of circuit-tracer attribution through the analysis runner under a distributed placement.

The toy circuit-tracer session (``tests/core/circuit_tracer_toy.py``: the tiny Gemma 2 replacement model, its random
transcoders and a datamodule of a few prompts) runs ``compute_attribution_graph`` through ``AnalysisRunner`` as a user's
analysis config would: the runner joins the process group, builds the session, places the module and writes the store.
Each rank builds its model from a seed of its own, so only the placement's broadcast of rank 0's weights can make the
store equal the one-process run of the toy (``--placement single``, without a launcher), which uses rank 0's seed. The
launcher hides CUDA from every run: the toy is built on a visible accelerator, and its weights would then depend on it.

``--placement tp`` splits the base model across the ranks (``--shard-latents`` shards the transcoders too).
``--placement ddp`` replicates the module and gives each rank its own prompts (``--shard-size 2`` on four ranks shards
each replica across two ranks), with each module circuit-tracer calls directly its own FSDP2 unit.

Writes ``<out_dir>/rank<rank>.pt``: the store's rows (the input strings and the graph columns, as tensors) and what the
placement did to the module's parameters.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

GRAPH_COLUMNS = ("adjacency_matrix", "active_features", "selected_features")
# under 'ddp' each module circuit-tracer calls directly, outside the root's forward, must be its own FSDP2 unit
DDP_PLAN = {f"class:{c}": {} for c in ("Gemma2DecoderLayer", "SingleLayerTranscoder", "JumpReLU", "Gemma2ForCausalLM")}


def store_rows(store) -> dict:
    """The store's input strings and graph columns, one entry per row."""
    dataset = store.dataset.with_format(None)
    rows = {"input_string": list(dataset["input_string"])}
    for column in GRAPH_COLUMNS:
        rows[column] = [torch.tensor(value) for value in dataset[column]]
    return rows


def scale_influences(rank: int) -> None:
    """Stand in for an accelerator's rounding, which the CPU ranks do not have: scale each influence by a factor of
    the rank's own, so that without a shared ranking every rank would attribute other features."""
    from circuit_tracer.attribution import attribute_nnsight

    own = attribute_nnsight.compute_partial_influences
    generator = torch.Generator().manual_seed(rank)

    def scaled(*args, **kwargs):
        influences = own(*args, **kwargs)
        return influences * (torch.rand(influences.shape, generator=generator) + 0.01) if rank else influences

    attribute_nnsight.compute_partial_influences = scaled


def watch_whole_transcoders() -> list[int]:
    """Record, at each batch of attributed features, how many FSDP2 transcoder units are held whole."""
    import gc

    from circuit_tracer.attribution import context_nnsight
    from circuit_tracer.transcoder import SingleLayerTranscoder
    from torch.distributed.fsdp import FSDPModule

    seen: list[int] = []
    transcoders: list[torch.nn.Module] = []
    context = context_nnsight.AttributionContext
    compute_batch = context.compute_batch

    def watched(self, *args, **kwargs):
        if not seen:
            transcoders.extend(m for m in gc.get_objects() if isinstance(m, SingleLayerTranscoder))
        units = [m for m in transcoders if isinstance(m, FSDPModule)]
        seen.append(sum(not hasattr(m.W_enc, "full_tensor") for m in units))
        return compute_batch(self, *args, **kwargs)

    context.compute_batch = watched
    return seen


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--placement", choices=("single", "tp", "ddp"), required=True)
    parser.add_argument("--seed", type=int, default=670, help="rank 0's model seed; rank r builds from seed + r")
    parser.add_argument("--shard-latents", action="store_true", help="under tp, shard the transcoders too")
    parser.add_argument("--shard-size", type=int, default=1, help="under ddp, the ranks each replica is sharded across")
    parser.add_argument("--max-feature-nodes", type=int, default=None, help="cap each graph's features")
    parser.add_argument(
        "--influence-noise", action="store_true", help="scale the influences each rank but the first ranks features by"
    )
    args = parser.parse_args()

    import os

    import interpretune as it
    import interpretune.analysis  # registers the op wrappers
    from interpretune.config import AnalysisCfg, AnalysisRunnerCfg
    from interpretune.runners import AnalysisRunner
    from tests.core.circuit_tracer_toy import toy_circuit_tracer_session, toy_replacement_model_loading

    rank = int(os.environ.get("RANK", "0"))
    out_dir = Path(args.out_dir)
    whole_units = watch_whole_transcoders()
    if args.influence_noise:
        scale_influences(rank)
    with toy_replacement_model_loading(seed=args.seed + rank):
        run_cfg = AnalysisRunnerCfg(
            it_session=toy_circuit_tracer_session(args.max_feature_nodes),
            analysis_cfgs=[AnalysisCfg(target_op=it.compute_attribution_graph)],
            cache_dir=out_dir / f"rank{rank}" / "cache",
            max_epochs=1,
            placement=args.placement,
            shard_latents=args.shard_latents,
            fsdp_shard_size=args.shard_size,
            fsdp_plan=DDP_PLAN if args.placement == "ddp" else None,
        )
        runner = AnalysisRunner(run_cfg)
        store = runner.run_analysis()
    module, run = runner.run_cfg.module, runner.dist_run
    dtensors = {n: p for n, p in module.named_parameters() if type(p.data).__name__ == "DTensor"}
    record = {
        "rows": store_rows(store),
        "dtensor_params": sorted(dtensors),
        "sharded_transcoder_params": sorted(
            n for n, p in dtensors.items() if "transcoders." in n and p.to_local().shape != p.shape
        ),
        "mesh_shape": list(run.mesh.shape) if run is not None and run.mesh is not None else None,
        "writes_outputs": run is None or run.writes_outputs,
        "whole_transcoders_in_backward": whole_units,
    }
    torch.save(record, out_dir / f"rank{rank}.pt")


if __name__ == "__main__":
    main()

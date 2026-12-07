"""Circuit-tracer attribution end to end through the analysis runner: ``compute_attribution_graph`` named in an
analysis config, run by ``AnalysisRunner`` on a toy circuit-tracer session in one process and under the runner's
distributed placements, against the store one process writes.

Every run is a subprocess of ``distributed_ct_runner_worker.py`` with CUDA hidden, the one-process reference included:
the toy is built on a visible accelerator, and its weights would then depend on the host.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

from interpretune.utils import _CT_AVAILABLE, _FTS_AVAILABLE

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKER = Path(__file__).with_name("distributed_ct_runner_worker.py")
INTEGER_COLUMNS = ("active_features", "selected_features")

pytestmark = pytest.mark.skipif(not _CT_AVAILABLE, reason="circuit-tracer is not installed")


def _launch(out_dir: Path, *extra: str, nproc: int = 0) -> list[dict]:
    """Run the worker (under ``torch.distributed.run`` on ``nproc`` ranks, or as one process when ``nproc`` is 0)
    and return each rank's record."""
    out_dir.mkdir()
    env = {k: v for k, v in os.environ.items() if k not in ("WORLD_SIZE", "RANK", "LOCAL_RANK")}
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(REPO_ROOT), env.get("PYTHONPATH")) if p)
    worker = [str(WORKER), "--out-dir", str(out_dir), *extra]
    launcher = ["-m", "torch.distributed.run", "--standalone", "--nproc-per-node", str(nproc)] if nproc else []
    proc = subprocess.run([sys.executable, *launcher, *worker], env=env, capture_output=True, text=True, timeout=900)
    assert proc.returncode == 0, f"run failed:\n{proc.stdout[-3000:]}\n{proc.stderr[-6000:]}"
    return [torch.load(out_dir / f"rank{rank}.pt", weights_only=False) for rank in range(max(nproc, 1))]


def _relative_diff(got: torch.Tensor, want: torch.Tensor) -> float:
    return float((got.double() - want.double()).abs().max() / want.double().abs().max())


def assert_same_store(rows: dict, reference: dict) -> None:
    """``rows`` hold the reference's prompts in its order, the same graph nodes, and its edges up to the rounding
    of a different summation order (a split matmul, or another thread count)."""
    assert rows["input_string"] == reference["input_string"]
    for column in INTEGER_COLUMNS:
        for got, want in zip(rows[column], reference[column], strict=True):
            assert torch.equal(got, want), column
    for got, want in zip(rows["adjacency_matrix"], reference["adjacency_matrix"], strict=True):
        assert got.shape == want.shape and _relative_diff(got, want) < 1e-5


@pytest.fixture(scope="module")
def one_process_store(tmp_path_factory):
    (record,) = _launch(tmp_path_factory.mktemp("ct_runner") / "single", "--placement", "single")
    return record["rows"]


def test_attribution_runs_through_the_analysis_runner(one_process_store, tmp_path):
    """The op runs in the runner's loop, which holds grad mode off for an op that does not declare `requires_grad`;
    attribution's backward passes need it.

    Each prompt gives a graph with active features, and the store compares as different for a model built from another
    seed, so equal stores below mean equal models.
    """
    rows = one_process_store
    assert len(rows["input_string"]) == 4 and len(set(rows["input_string"])) == 4
    assert all(len(features) > 0 for features in rows["active_features"])
    (other,) = _launch(tmp_path / "other_seed", "--placement", "single", "--seed", "671")
    with pytest.raises(AssertionError):
        assert_same_store(other["rows"], rows)


@pytest.mark.skipif(sys.platform != "linux", reason="gloo ranks under torch.distributed.run, on Linux only")
@pytest.mark.skipif(not dist.is_available(), reason="torch.distributed is unavailable")
@pytest.mark.skipif(not _FTS_AVAILABLE, reason="the tensor-parallel plan and the FSDP2 plan grammar are FTS's")
@pytest.mark.parametrize(
    ("extra", "nproc", "writers", "mesh_shape"),
    [
        pytest.param(("--placement", "tp"), 2, [True, False], [2], id="tp"),
        pytest.param(("--placement", "tp", "--shard-latents"), 2, [True, False], [2], id="tp_shard_latents"),
        pytest.param(("--placement", "ddp"), 2, [True, True], [2, 1], id="ddp"),
        pytest.param(
            ("--placement", "ddp", "--shard-size", "2"), 4, [True, False, True, False], [2, 2], id="ddp_fsdp_shard_2"
        ),
    ],
)
def test_attribution_under_a_placement_gives_the_one_process_store(
    one_process_store, tmp_path, extra, nproc, writers, mesh_shape
):
    """Every rank returns the store one process writes, row for row, although each rank built its model from a seed
    of its own: under ``tp`` the ranks compute every graph together on the split base model (and with
    ``shard_latents`` on sharded transcoders too), under ``ddp`` each lockstep group takes its own prompts on a
    replica (sharded across its ranks with ``fsdp_shard_size``), and one rank per group writes."""
    records = _launch(tmp_path / "placed", *extra, nproc=nproc)
    for record in records:
        assert_same_store(record["rows"], one_process_store)
        assert record["mesh_shape"] == mesh_shape
        # the base model's parameters are placed (split under tp, FSDP2's DTensors under ddp), not just the transcoders
        assert any("transcoders." not in name for name in record["dtensor_params"])
    assert [record["writes_outputs"] for record in records] == writers
    sharded = "--shard-latents" in extra or "--shard-size" in extra
    assert all(bool(record["sharded_transcoder_params"]) == sharded for record in records)
    # sharded transcoders are gathered around the calls that read them, not held whole for the backward passes (#1343)
    assert all(record["whole_transcoders_in_backward"] for record in records)
    if sharded:
        assert all(not any(record["whole_transcoders_in_backward"]) for record in records)


@pytest.mark.skipif(sys.platform != "linux", reason="gloo ranks under torch.distributed.run, on Linux only")
@pytest.mark.skipif(not dist.is_available(), reason="torch.distributed is unavailable")
@pytest.mark.skipif(not _FTS_AVAILABLE, reason="the tensor-parallel plan and the FSDP2 plan grammar are FTS's")
def test_tp_ranks_attribute_the_features_one_rank_ranks(tmp_path):
    """With fewer feature nodes than active features, circuit-tracer ranks features to choose them, and the ranks
    share each backward pass, so they must choose alike even when their influences differ (#1342)."""
    capped = ("--max-feature-nodes", "48")
    (reference,) = _launch(tmp_path / "single", "--placement", "single", *capped)
    assert all(len(f) == 48 for f in reference["rows"]["selected_features"])
    assert all(len(f) > 48 for f in reference["rows"]["active_features"])
    for record in _launch(tmp_path / "tp", "--placement", "tp", "--influence-noise", *capped, nproc=2):
        assert_same_store(record["rows"], reference["rows"])


@pytest.mark.parametrize(
    ("env", "device", "want"),
    [
        ({"WORLD_SIZE": "2", "LOCAL_RANK": "1"}, "cuda", "cuda:1"),
        ({"WORLD_SIZE": "2", "LOCAL_RANK": "1"}, "cuda:0", "cuda:0"),
        ({"WORLD_SIZE": "2", "LOCAL_RANK": "1"}, "cpu", "cpu"),
        ({"WORLD_SIZE": "1", "LOCAL_RANK": "0"}, "cuda", "cuda"),
        ({}, "cuda", "cuda"),
    ],
)
def test_a_bare_cuda_is_the_ranks_own_accelerator(monkeypatch, env, device, want):
    from interpretune.adapters.circuit_tracer.adapter import _requested_device

    for name in ("WORLD_SIZE", "LOCAL_RANK"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert _requested_device(device) == want


def test_a_replacement_model_left_on_two_devices_is_moved_whole():
    """Nnsight can load the base model on another device than the transcoders (#1342); the meta device stands in
    for the second accelerator."""
    from interpretune.adapters.circuit_tracer.adapter import _place_replacement_model
    from tests.core.circuit_tracer_toy import tiny_gemma2_replacement_model

    model = tiny_gemma2_replacement_model()
    model._module.transcoders.to("meta")
    assert {p.device.type for p in model._module.parameters()} == {"cpu", "meta"}
    _place_replacement_model(model, "meta")
    assert {t.device.type for t in [*model._module.parameters(), *model._module.buffers()]} == {"meta"}
    assert model.attribution_device.type == "meta"

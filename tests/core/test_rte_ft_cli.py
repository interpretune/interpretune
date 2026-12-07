"""The RTE phased fine-tuning example (#765) runs from the interpretune CLI alone, on the core loop and on
Lightning, with the same outcome (#847).

The ``speediedan/rte`` component ships the session configuration (``rte_ft.gpt2.core``), the schedule
(``ft_schedules/rte_ft.gpt2.yaml``) and one CLI run configuration per training-loop interface
(``runs/rte_ft.gpt2.{core,lightning}.yaml``): ``FTSCoreCallback`` with a ``PlateauTransition`` and a ``BestCheckpoint``,
and the ``FinetuningScheduler`` callback with ``FTSEarlyStopping`` and ``FTSCheckpoint``. Each run configuration is run
as shipped, plus a recorder callback and CPU-sized limits. Both must thaw the same parameters each epoch, transition in
the same epochs, and keep the same best checkpoint. The run is long enough for one transition by
``max_transition_epoch`` and one by a validation-loss plateau.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from tests.runif import RunIf

pytest.importorskip(
    "finetuning_scheduler.core.tuning_scheduler", reason="finetuning-scheduler predates TuningScheduler"
)
pytest.importorskip("lightning")

LIMITS = {"max_epochs": 6, "limit_train_batches": 2, "limit_val_batches": 2}
# a large `min_delta` makes the second phase plateau within a CPU-sized run
MIN_DELTA = 2.0
# parameters thawed in each phase of the GPT-2 schedule
THAWED_BY_DEPTH = {0: 26, 1: 74, 2: 148}


def _publish_rte(monkeypatch) -> str:
    """The revision of a local publish of the pinned ``rte`` component, with its ``rte_boolq.py``.

    Every reference the run makes names this revision: a cache warmed at a pinned Hub revision (as CI's is) resolves an
    unrevisioned reference to the pin, which need not carry ``rte_ft``.
    """
    from interpretune.hub.components import local_publish
    from tests.rte_component import rte_component_source, rte_entrypoint_src

    monkeypatch.setenv("IT_TRUST_REMOTE_CODE", "1")
    return local_publish(rte_component_source(), "speediedan/rte", entrypoint_src=rte_entrypoint_src())


@pytest.fixture
def rte_component(monkeypatch):
    """The published component's revision, for a run with no GPU visible."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    return _publish_rte(monkeypatch)


@pytest.fixture
def rte_component_gpu(monkeypatch):
    """The published component's revision, for a run on the visible GPU."""
    return _publish_rte(monkeypatch)


def _run_config(interface: str, revision: str, tmp_path: Path, record: Path) -> Path:
    """The shipped run configuration for ``interface`` at ``revision``, with its references pinned to that
    revision, a recorder and the CPU-sized plateau threshold."""
    from interpretune.hub.components import resolve_component_file

    shipped = resolve_component_file(f"hub://speediedan/rte@{revision}/runs/rte_ft.gpt2.{interface}.yaml")
    text = shipped.read_text(encoding="utf-8").replace("hub://speediedan/rte/", f"hub://speediedan/rte@{revision}/")
    cfg = yaml.safe_load(text)
    cfg["session_ref"] = f"{cfg['session_ref']}@{revision}"
    if interface == "core":
        callbacks = cfg["run_cfg"]["callbacks"]
        callbacks[0]["init_args"]["tuning_scheduler_kwargs"]["transition"]["init_args"]["min_delta"] = MIN_DELTA
        recorder = "tests.core.rte_ft_record.CoreEpochRecorder"
    else:
        callbacks = cfg["trainer"]["callbacks"]
        callbacks[1]["init_args"]["min_delta"] = MIN_DELTA
        recorder = "tests.core.rte_ft_record.LightningEpochRecorder"
    callbacks.append({"class_path": recorder, "init_args": {"out": str(record)}})
    path = tmp_path / f"rte_ft.gpt2.{interface}.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def _run(interface: str, revision: str, tmp_path: Path, monkeypatch, bf16_mixed: bool = False, gpu: bool = False):
    from interpretune.base.components.cli import core_cli_main, l_cli_main

    work = tmp_path / interface
    work.mkdir()
    monkeypatch.chdir(work)  # checkpoints are written relative to the working directory
    record = work / "record.json"
    args = ["--config", str(_run_config(interface, revision, work, record))]
    registered: dict = {"datamodule_cfg": {"dataset_path": str(work / "dataset")}}
    if gpu:  # the shipped session is CPU-sized, and names the CPU
        hf_cfg = {"pretrained_kwargs": {"device_map": "cuda:0", "dtype": "float32"}}
        registered["module_cfg"] = {"init_args": {"hf_from_pretrained_cfg": {"init_args": hf_cfg}}}
    args += ["--registered_cfg", json.dumps(registered)]
    # the bf16-mixed run's transitions land by epoch 3 (below), so it needs one epoch fewer than the fp32 run's 6
    limits = {**LIMITS, "max_epochs": 5} if bf16_mixed else LIMITS
    if interface == "core":
        args += [f"--run_cfg.{k}={v}" for k, v in limits.items()]
        if bf16_mixed:
            args += ["--run_cfg.precision=bf16-mixed", "--run_cfg.accumulate_grad_batches=2"]
        core_cli_main(run_mode="train", args=args)
    else:
        args += [f"--trainer.{k}={v}" for k, v in limits.items()]
        if bf16_mixed:
            args += ["--trainer.precision=bf16-mixed", "--trainer.accumulate_grad_batches=2"]
        if gpu:
            args.append("--trainer.accelerator=gpu")
        l_cli_main(run_mode=True, args=["fit", *args])
    result = json.loads(record.read_text(encoding="utf-8"))
    epochs = result["epochs"]
    result["transition_epochs"] = [e["epoch"] for prev, e in zip(epochs, epochs[1:]) if e["depth"] != prev["depth"]]
    return result


def test_the_core_loop_and_lightning_agree_phase_by_phase(rte_component, clean_cli_env, tmp_path, monkeypatch):
    core = _run("core", rte_component, tmp_path, monkeypatch)
    lightning = _run("lightning", rte_component, tmp_path, monkeypatch)
    # phase 0 ends at its `max_transition_epoch` (2); phase 1 on a validation-loss plateau
    assert core["transition_epochs"] == lightning["transition_epochs"] == [2, 5]
    assert core["final_depth"] == lightning["final_depth"] == 2
    assert core["best_depth"] == lightning["best_depth"] == 2
    assert [e["thawed"] for e in core["epochs"]] == [e["thawed"] for e in lightning["epochs"]]
    assert [len(e["thawed"]) for e in core["epochs"]] == [26, 26, 74, 74, 74, 148]
    assert [e["val_loss"] for e in core["epochs"]] == pytest.approx(
        [e["val_loss"] for e in lightning["epochs"]], rel=1e-5
    )
    assert core["best_score"] == pytest.approx(lightning["best_score"], rel=1e-5)


def _transitions_by_the_rule(val_losses: list[float]) -> list[int]:
    """The epochs the configured rule changes phase in, for a three-phase run with these validation losses.

    A phase ends after one epoch (``patience: 1``) whose loss is not more than ``MIN_DELTA`` below the best so far, and
    phase 0 no later than its ``max_transition_epoch`` (2).
    """
    best, transitions = float("inf"), []
    for epoch, loss in enumerate(val_losses[:-1]):
        improved = loss + MIN_DELTA < best
        best = loss if improved else best
        if len(transitions) < 2 and (not improved or (not transitions and epoch + 1 == 2)):
            transitions.append(epoch + 1)
    return transitions


def _check_bf16_hosts(core: dict, lightning: dict) -> None:
    """Both hosts agree, and change phase in the epochs the recorded losses and the configured rule give."""
    assert core["transition_epochs"] == lightning["transition_epochs"]
    assert core["transition_epochs"] == _transitions_by_the_rule([e["val_loss"] for e in core["epochs"]])
    assert core["final_depth"] == lightning["final_depth"] == 2
    assert core["best_depth"] == lightning["best_depth"] == 2
    assert [e["thawed"] for e in core["epochs"]] == [e["thawed"] for e in lightning["epochs"]]
    assert [len(e["thawed"]) for e in core["epochs"]] == [THAWED_BY_DEPTH[e["depth"]] for e in core["epochs"]]
    assert [e["val_loss"] for e in core["epochs"]] == pytest.approx(
        [e["val_loss"] for e in lightning["epochs"]], rel=1e-3
    )


@RunIf(min_cuda_gpus=1, bf16_cuda=True, min_gpu_mem_gb=5.5)
def test_the_hosts_agree_in_bf16_mixed_with_accumulation(rte_component_gpu, clean_cli_env, tmp_path, monkeypatch):
    """bf16-mixed with two-step accumulation on both hosts: the same thawed sets and transition epochs, and
    validation loss within bf16 tolerance rather than exact.

    It runs on a GPU, where bf16 is the realistic configuration: a CPU without native bf16 emulates it, and the two
    CLI runs then take from half an hour to over an hour.

    With accumulation over the CPU-sized limit of 2 batches, each epoch is one optimizer step on the two batches' mean
    loss rather than two steps, so the loss trajectory differs from the fp32 run's. Phase 1's first epoch improves on
    the best loss by almost exactly ``MIN_DELTA``, so whether it counts as an improvement, and the phase 2 transition
    lands at epoch 4 rather than 3, depends on the last bits of bf16 kernels. The expected epochs therefore come from
    the recorded losses and the configured rule, not from one stack's outcome.
    """
    core = _run("core", rte_component_gpu, tmp_path, monkeypatch, bf16_mixed=True, gpu=True)
    lightning = _run("lightning", rte_component_gpu, tmp_path, monkeypatch, bf16_mixed=True, gpu=True)
    assert core["devices"] == lightning["devices"] == ["cuda:0"]
    _check_bf16_hosts(core, lightning)


def _bf16_record(val_losses: list[float], transitions: list[int]) -> dict:
    """What a host records for a bf16 run with these losses that changes phase in these epochs."""
    depths = [sum(epoch >= t for t in transitions) for epoch in range(len(val_losses))]
    epochs = [
        {"epoch": i, "depth": depth, "thawed": [f"p{n}" for n in range(THAWED_BY_DEPTH[depth])], "val_loss": loss}
        for i, (depth, loss) in enumerate(zip(depths, val_losses))
    ]
    return {"epochs": epochs, "transition_epochs": transitions, "final_depth": depths[-1], "best_depth": depths[-1]}


# one GPU's losses on two PyTorch versions: epoch 2 is 1.945 and 2.078 below the best loss, either side of `MIN_DELTA`
BF16_RUNS = {
    "below_min_delta": ([10.3671875, 10.0703125, 8.421875, 4.541015625, 2.650390625], [2, 3]),
    "above_min_delta": ([10.5703125, 10.03125, 8.4921875, 6.80859375, 3.83203125], [2, 4]),
}


@pytest.mark.parametrize("run", BF16_RUNS)
def test_the_bf16_check_accepts_the_rule_and_refuses_a_wrong_phase_change_or_host(run):
    """The GPU comparison's checks pass on a recorded run and fail on planted errors.

    Each run passes with the phase changes its losses call for. It fails when both hosts change phase an epoch off, and
    when the hosts differ in their losses, phase changes or thawed parameters.
    """
    losses, transitions = BF16_RUNS[run]
    good = _bf16_record(losses, transitions)
    _check_bf16_hosts(good, _bf16_record(losses, transitions))
    wrong = _bf16_record(losses, [2, 7 - transitions[1]])  # 3 for 4 and 4 for 3, on both hosts
    with pytest.raises(AssertionError):
        _check_bf16_hosts(wrong, wrong)
    with pytest.raises(AssertionError):
        _check_bf16_hosts(good, wrong)
    with pytest.raises(AssertionError):
        _check_bf16_hosts(good, _bf16_record([*losses[:-1], losses[-1] * 1.01], transitions))
    other = _bf16_record(losses, transitions)
    other["epochs"][-1]["thawed"] = other["epochs"][-1]["thawed"][:-1]
    with pytest.raises(AssertionError):
        _check_bf16_hosts(good, other)


def _torchrun(revision: str, work: Path, cli: Path, meta_init_load: str | None) -> list[dict]:
    """Each rank's record of the shipped core run, launched through the CLI under ``torchrun`` on two ranks with
    ``placement: fsdp2`` and a plan sharding each GPT-2 block, built on the meta device when ``meta_init_load`` is
    given (and loaded that way)."""
    work.mkdir()
    cfg = _run_config("core", revision, work, work / "record_rank{rank}.json")
    registered: dict = {"datamodule_cfg": {"dataset_path": str(work / "dataset")}}
    if meta_init_load:
        hf_cfg = {"meta_init": True, "meta_init_load": meta_init_load}
        registered["module_cfg"] = {"init_args": {"hf_from_pretrained_cfg": {"init_args": hf_cfg}}}
    args = [str(cli), "--run_command", "train", "--config", str(cfg), "--registered_cfg", json.dumps(registered)]
    args += [f"--run_cfg.{k}={v}" for k, v in LIMITS.items()]
    args += ["--run_cfg.placement=fsdp2", "--run_cfg.fsdp_plan", json.dumps({"class:GPT2Block": {}})]
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node", "2", "--no-python", *args]
    env = {k: v for k, v in os.environ.items() if k not in ("WORLD_SIZE", "RANK", "LOCAL_RANK")}
    # each rank imports `tests.*` (the recorder), which a subprocess finds only through PYTHONPATH
    repo_root = Path(__file__).resolve().parents[2]
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(repo_root), env.get("PYTHONPATH")) if p)
    proc = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True, timeout=1500)
    assert proc.returncode == 0, f"torchrun failed:\n{proc.stdout[-3000:]}\n{proc.stderr[-6000:]}"
    return [json.loads((work / f"record_rank{rank}.json").read_text(encoding="utf-8")) for rank in range(2)]


@pytest.mark.skipif(sys.platform != "linux", reason="two gloo ranks under torch.distributed.run, on Linux only")
def test_the_cli_runs_the_phased_core_loop_under_torchrun_with_an_fsdp2_plan(rte_component, clean_cli_env, tmp_path):
    """The shipped core run configuration, launched through the interpretune CLI under ``torchrun`` on two ranks
    with ``placement: fsdp2`` and a plan sharding each GPT-2 block, runs every phase as one process does, and does
    so identically when the model is built on the meta device (``meta_init``) and loaded either from rank 0's copy
    or by each rank from its own slices of the checkpoint files (``meta_init_load: dcp``).

    Each rank thaws the same parameters each epoch and transitions in the same epochs as the one-process run above
    (whose thawed counts are asserted there), every parameter ends as a ``DTensor``, and the ranks agree on the
    validation metrics and the best checkpoint, since the loop averages metrics across ranks. The meta-built run's
    validation losses equal the plain run's exactly: its weights, its tied LM head and its buffers all came from the
    checkpoint, through every phase including the last, which trains the embeddings.
    """
    # the console script installed beside this interpreter, launched as the docs show (`torchrun --no-python`)
    cli = Path(sys.executable).with_name("interpretune")
    if not cli.exists():
        pytest.skip(f"no `interpretune` console script beside {sys.executable}")
    plain = _torchrun(rte_component, tmp_path / "plain", cli, meta_init_load=None)
    meta = _torchrun(rte_component, tmp_path / "meta", cli, meta_init_load="rank0")
    streamed = _torchrun(rte_component, tmp_path / "dcp", cli, meta_init_load="dcp")
    for record in (*plain, *meta, *streamed):
        epochs = record["epochs"]
        transitions = [e["epoch"] for prev, e in zip(epochs, epochs[1:]) if e["depth"] != prev["depth"]]
        assert transitions == [2, 5]
        assert [len(e["thawed"]) for e in epochs] == [26, 26, 74, 74, 74, 148]
        assert record["final_depth"] == record["best_depth"] == 2
        assert record["param_types"] == ["DTensor"]
    for records in (plain, meta, streamed):
        assert [e["thawed"] for e in records[0]["epochs"]] == [e["thawed"] for e in records[1]["epochs"]]
        assert [e["val_loss"] for e in records[0]["epochs"]] == [e["val_loss"] for e in records[1]["epochs"]]
        assert records[0]["best_score"] == records[1]["best_score"]
    assert [e["val_loss"] for e in meta[0]["epochs"]] == [e["val_loss"] for e in plain[0]["epochs"]]
    assert [e["val_loss"] for e in streamed[0]["epochs"]] == [e["val_loss"] for e in plain[0]["epochs"]]


def _test_metrics(stdout: str) -> dict[str, float]:
    """The metrics the core test loop printed at its epoch end (rank 0's, averaged across ranks)."""
    lines = [line for line in stdout.splitlines() if line.startswith("Test epoch end: ")]
    assert len(lines) == 1, f"expected one test epoch end report:\n{stdout[-3000:]}"
    return yaml.safe_load(lines[0].removeprefix("Test epoch end: "))


def _test_config(revision: str, work: Path) -> Path:
    """The shipped core run configuration at ``revision``, without its tuning callbacks (a test run trains
    nothing)."""
    from interpretune.hub.components import resolve_component_file

    shipped = resolve_component_file(f"hub://speediedan/rte@{revision}/runs/rte_ft.gpt2.core.yaml")
    cfg = yaml.safe_load(shipped.read_text(encoding="utf-8"))
    cfg["session_ref"] = f"{cfg['session_ref']}@{revision}"
    cfg["run_cfg"].pop("callbacks")
    path = work / "rte_test.gpt2.core.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


@pytest.mark.skipif(sys.platform != "linux", reason="two gloo ranks under torch.distributed.run, on Linux only")
def test_the_cli_runs_the_test_loop_under_torchrun_with_an_fsdp2_plan(
    rte_component, clean_cli_env, tmp_path, capsys, monkeypatch
):
    """``--run_command test`` launched through the CLI under ``torchrun`` on two ranks, sharded with FSDP2 and built on
    the meta device, reports the metrics one process reports over the same samples.

    The test step generates its answer, and generation calls the Hugging Face model directly rather than through the
    interpretune module's forward, which is where FSDP2 gathers a unit's parameters. Each rank tests every other
    sample (``DistributedSampler`` without shuffling), so two ranks of two batches cover the first four batches of the
    one-process run, and the averaged accuracy over equal shares is the one-process accuracy.
    """
    from interpretune.base.components.cli import core_cli_main

    cli = Path(sys.executable).with_name("interpretune")
    if not cli.exists():
        pytest.skip(f"no `interpretune` console script beside {sys.executable}")
    single, sharded = tmp_path / "single", tmp_path / "sharded"
    single.mkdir()
    sharded.mkdir()
    dataset = {"datamodule_cfg": {"dataset_path": str(tmp_path / "dataset")}}
    monkeypatch.chdir(single)
    args = ["--config", str(_test_config(rte_component, single)), "--registered_cfg", json.dumps(dataset)]
    core_cli_main(run_mode="test", args=[*args, "--run_cfg.limit_test_batches=4"])
    expected = _test_metrics(capsys.readouterr().out)

    hf_cfg = {"meta_init": True, "meta_init_load": "rank0"}
    registered = {**dataset, "module_cfg": {"init_args": {"hf_from_pretrained_cfg": {"init_args": hf_cfg}}}}
    args = [str(cli), "--run_command", "test", "--config", str(_test_config(rte_component, sharded))]
    args += ["--registered_cfg", json.dumps(registered), "--run_cfg.limit_test_batches=2"]
    args += ["--run_cfg.placement=fsdp2", "--run_cfg.fsdp_plan", json.dumps({"class:GPT2Block": {}})]
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node", "2", "--no-python", *args]
    env = {k: v for k, v in os.environ.items() if k not in ("WORLD_SIZE", "RANK", "LOCAL_RANK")}
    proc = subprocess.run(cmd, cwd=sharded, env=env, capture_output=True, text=True, timeout=1500)
    assert proc.returncode == 0, f"torchrun failed:\n{proc.stdout[-3000:]}\n{proc.stderr[-6000:]}"
    metrics = _test_metrics(proc.stdout)
    assert metrics.keys() == expected.keys()
    assert metrics["accuracy"] == pytest.approx(expected["accuracy"])

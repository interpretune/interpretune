# Tuning: nnsight

[Tuning](tuning.md) describes how every composition declares and attaches its Fine-Tuning Scheduler view.

A local, dispatched nnsight composition registers the nnsight model's HF module on the Interpretune module as `hf_model`
(in `register_tunable_modules()`), so the optimizer, checkpoints and the default view, venngram's composed view mounted
at `hf_model`, reach its parameters. nnsight builds the model through its own constructor, so a `lora_cfg` or
`bitsandbytesconfig` in `hf_from_pretrained_cfg` is not applied
([interpretune#942](https://github.com/interpretune/interpretune/issues/942)). A composition
executing remotely (NDIF) has no local weights to tune, and one built with `dispatch=False` keeps its weights on the
meta device; both are refused, each with its reason.

The view's names are the module's own, under `hf_model` (`hf_model.transformer.h.9.attn.c_attn.weight` on GPT-2), and
the map places them, so an address written for the core/HF or TransformerLens composition of the same model selects the
same tensors here: `layers:-3: & component:attn.*` is the top three blocks' attention on each.

The paths to fuller local nnsight tuning, such as tuning applied through nnsight's own tracing, are tracked in
[interpretune#814](https://github.com/interpretune/interpretune/issues/814).

## Remote (NDIF) tuning in bounded sessions

A served model's own weights are never tuned remotely. What a remote session can train is what it creates itself:
adapter or intervention tensors, applied to the frozen base inside the session, with their optimizer and loop built
there too. This follows nnsight's
[remote training pattern](https://github.com/ndif-team/nnsight/blob/main/docs/patterns/remote-training.md): a tensor
or optimizer built on the client never reaches the server's copy, and only plain tensors come back.

A session is bounded, so `interpretune.tuning.remote` runs training as a sequence of chunks:

- `RemoteChunkState` is what a chunk starts from and returns: each role's tensor, the optimizer's state, the step, the
  data cursor and the RNG state, as plain tensors (`to_portable()` / `from_portable()`).
- `RemoteIdentity` is what every chunk of a run agrees on: the served model's repository and revision, each role's
  shape and dtype, and the schedule version. Only `adapter:<name>` and `intervention:<name>` roles are accepted.
- `run_remote_chunk(model, state, batches, apply_roles, loss_fn, ...)` runs one chunk inside `model.session(...)`:
  one trace per batch applies the roles and computes the loss, and the optimizer steps after it. `train_roles` limits a
  chunk to one phase's roles; the rest keep their values.
- `RemoteCheckpointLedger` commits a returned chunk only on top of the last committed one. A second return of the same
  chunk is a no-op, and a chunk produced for another revision or layout, a gap, or a step that went backwards is
  refused. A chunk that fails or never returns leaves the committed state as it was, and the next one starts from it.

```python
from interpretune.tuning.remote import RemoteCheckpointLedger, RemoteChunkState, RemoteIdentity, run_remote_chunk

params = {"intervention:steer": torch.zeros(hidden_size)}
start = RemoteChunkState(RemoteIdentity.for_params(repo_id, revision, params), chunk_index=0, step=0, params=params)
ledger = RemoteCheckpointLedger(start)


def apply_roles(model, roles):
    site = model.transformer.h[0]  # GPT-2
    hidden = site.output
    site.output = hidden + roles["intervention:steer"].to(hidden.dtype)


def loss_fn(model, batch):
    return -model.lm_head.output[:, -1].float().log_softmax(-1)[:, target_id].mean()


def edit_device(model):
    return model.transformer.h[0].output.device


for chunk in chunks:  # each chunk is a few batches: one bounded remote job
    returned, losses = run_remote_chunk(model, ledger.committed, chunk, apply_roles, loss_fn,
                                        optimizer_kwargs={"lr": 1e-2}, activation_device=edit_device, remote=True)
    ledger.commit(returned)
```

A decoder block may return its hidden states as a tensor rather than a tuple: indexing `output[0]` then selects the
first batch row alone, so check what the site's module returns before editing it.

An NDIF sandbox may expose base parameters on the meta device while its forward activations live on CUDA.
`activation_device` reads the actual device in a setup trace on the chunk's first batch. The chunk places all
trainable tensors on that device and refuses meta placement. Use a deterministic forward for parity across
chunk sizes. A hosted GPT-2 probe verified that an untrusted session can update a steering vector placed this way.
[Hosted probe](https://github.com/interpretune/interpretune/issues/775#issuecomment-7350976030)

### Fixed-step schedules

`interpretune.tuning.remote_schedule.compile_remote_schedule` builds a bounded plan on the client using
Fine-Tuning Scheduler and Venngram. Phases cumulatively thaw tensors selected by `role:adapter[:name]` and
`role:intervention[:name]`. The plan accepts only role selectors and increasing global `max_transition_step`
boundaries. The final phase ends at `total_steps`. All phases use one AdamW configuration and learning rate.
The schedule identity binds those settings to the checkpoint. The ordinary remote tunable view continues to
refuse attaching a local optimizer to the model.

```python
from interpretune.tuning.remote_schedule import compile_remote_schedule

params = {"intervention:steer": torch.zeros(hidden_size), "adapter:offset": torch.zeros(hidden_size)}
schedule = {
    0: {"params": ["role:intervention:steer"], "max_transition_step": 2},
    1: {"params": ["role:adapter:offset"]},
}
plan = compile_remote_schedule(schedule, repo_id, revision, params, total_steps=4, lr=1e-2)
ledger = RemoteCheckpointLedger(RemoteChunkState(plan.identity, chunk_index=0, step=0, params=params))


def apply_scheduled_roles(model, roles):
    apply_roles(model, roles)
    site = model.transformer.h[1]
    hidden = site.output
    site.output = hidden + roles["adapter:offset"].to(hidden.dtype)


for start, stop in ((0, 2), (2, 4)):
    returned, losses = plan.run_chunk(
        model, ledger.committed, batches[start:stop], apply_scheduled_roles, loss_fn, activation_device=edit_device
    )
    ledger.commit(returned)
```

The runner accepts a chunk that ends at or before the current phase boundary. Resume with the same plan,
a checkpoint reconstructed with `RemoteChunkState.from_portable()` and batches starting at its data cursor.
The client validates the plan and phase, and the remote session runs the existing tensor-only chunk.
The fixed-step path is exercised against a local FTS run, including optimizer state across chunk boundaries.

Concrete example usage for this adapter is to come; it is tracked in [interpretune#812](https://github.com/interpretune/interpretune/issues/812).

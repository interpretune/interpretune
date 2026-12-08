# Tuning: interventions

[Tuning](tuning.md) describes how every composition declares and attaches its finetuning-scheduler view.

An *intervention* applies an op (`add`, `scale`, `reject`, `patch`, ...: venngram's op registry) to a site's activations, as [Interpretune Intervention APIs](interpretune_intervention_apis.md) describes. Kinds of intervention differ in the op and in where its operand comes from: a constant or a dose (a zero ablation), a value computed from the model (a concept direction, another run's activation), a [latent model](tuning_latent_models.md)'s reconstruction, or parameters of its own. `interpretune.tuning.interventions` is the seam for the last kind, *trainable* interventions, whose operand a schedule tunes. A steering vector is the `add` op with a learned vector; a learned per-unit gain is `scale`; a learned edit that depends on its input, a low-rank term and a bias, is `low_rank_affine`. Any trainable intervention can be attached at a site, on any backend but circuit-tracer (below), and scheduled by role.

## The seam

- **`OpIntervention(op, operand, scale_factor=1.0)`**: applies `op` at every position with the operand's tensor (times `scale_factor`), through the same op math the analysis ops use (`apply_op`, its out-of-place form, so gradients reach the operand). `operand` is a module returning the tensor, or a shape (an `int` for one vector over the site's last axis, or a tuple such as `(n_heads, d_head)` for a per-head operand), for a `LearnedOperand` that starts where the op is the identity (`0` for `add`, `1 / scale_factor` for `scale`), so attaching it changes nothing until it trains. The ops applied so far are `add`, `scale` and `low_rank_affine` ([below](#an-edit-that-depends-on-its-input)); other registered ops are refused.
- **A steering vector** is `OpIntervention("add", d_model)`: its learned direction is the operand's tensor, `operand.value`.
- **`attach_intervention(root, name, intervention, site, frozen=False)`**: registers the intervention as `interventions.<name>` on the module (so it is in the module's state dict and reachable by its view) and splices it in with a forward hook on the module at `site`, whose output (the first element of a tuple output) becomes `intervention(output)`. `detach_intervention(root, name)` removes it.
- **Sites** are venngram site addresses, which name a site once for every backend: `point:hook_resid_post & layers:12` attaches at block 12's residual output on each of them. A module name under the interpretune module also works, but names the site on one composition only: `model.model.layers.12` on a core module, `hf_model.model.layers.12` on an nnsight module, or a TransformerLens bridge's hook point such as `model.blocks.12.hook_out`. Interpretune resolves an address on the composition (`interpretune.tuning.sites.resolve_site`): a TransformerLens composition through the hook points it exposes, in any spelling the activation-point vocabulary knows, and a core/HF or nnsight composition through its architecture's component map, under the model PEFT wraps when `lora_cfg` wraps it. An address that resolves to a module's input (`point:hook_resid_pre & layers:12`, block 12's residual input) is rewritten before that module runs. An address must select exactly one site of an activation's value, and a point the composition cannot place is refused, naming it. An address may reference a named set of an address book (`@resid13`), so one shared book names the site on every backend: pass the book's sets (`interpretune.tuning.sites.book_sets(book)`) as `attach_intervention(..., sets=)`, or give a configured intervention its book (`InterventionCfg(site="@resid13", book="steering.yaml")`, a local path or a venngram store reference). A book entry that names units (`steer: "point:mlp.out.hook_in & layers:0 & units:[1, 6]"`) gives the splice its units too: `@steer` configures the same two-unit `UnitIntervention` as the literal address. The shipped configurations, examples and notebooks still to move to addresses are tracked in [#876](https://github.com/interpretune/interpretune/issues/876).
- **Roles:** an attached intervention's tensors take venngram's role `intervention:<name>`, as a PEFT adapter's take `adapter:<name>`. A schedule selects one intervention with `role:intervention:<name>` and every intervention with `role:intervention`. Every interpretune module declares these roles in its cooperative `tunable_roles()`, which its venngram view reads, so no mixin is needed. A frozen intervention takes a role that says whether its value is saved: `frozen="fitted"` for one computed in the run (a mean-difference direction, say), which Fine-Tuning Scheduler checkpoints and never optimizes, so a resumed run keeps it; `frozen="artifact"` for one loaded from a published or saved source, which is reloaded from that source rather than checkpointed, and which a later stage may promote to `latent:<name>`. Both are applied in every forward pass and never trained. `frozen=True` is refused, because it does not say which.
- **Placement:** an attached intervention takes the layer and component of the module at its site, so `role:intervention & layers:12:` selects the interventions spliced at layers 12 and above. Interpretune modules declare these placements with those of their [latent models](tuning_latent_models.md), in their cooperative `tunable_placements()`.

Interventions without parameters (an ablation, a patch, a dose of a concept direction) need no role and no seam: the analysis ops apply them during a pass.

## An edit that depends on its input

`add` moves every input by the same vector. `low_rank_affine` moves each position's activation $x$, a row of $d$ entries, by an amount computed from it:

$$
x' = x + s \odot ((((x - m) \oslash s) A) B) + b
$$

where $A$ is a down factor ($d \times r$), $B$ an up factor ($r \times d$), $b$ a bias, $m$ and $s$ optional normalization statistics, and $\odot$ and $\oslash$ act elementwise. Without $m$ and $s$ it is $x' = x + (x A) B + b$. venngram defines the op and its operand kind (`low_rank_map`, with parts `down`, `up`, `bias`, `mean` and `scale`), and its conformance vectors are checked against interpretune's executor.

`OpIntervention("low_rank_affine", (d_model, rank))` trains one: its operand is a `LearnedLowRankMap` whose `up` and `bias` start at zero, so attaching it changes nothing, and whose `down` starts small and random, so the first step's gradient reaches `up`. `LearnedLowRankMap(d_model, rank, bias=False)` drops the bias, and `mean=` and `scale=` fix the statistics, which are saved with the operand and never trained (`scale` divides the activation, so a zero or non-finite entry is refused). The operand's value is a `LowRankMap` (`interpretune.analysis.backends`), the operand an analysis payload passes to apply the same edit with `op: low_rank_affine`. A trained map travels as a venngram treatment: `export_book` writes the spec with its map as a `low_rank_map` operand, and `treatment_interventions` reads it back.

The op has no dose, so a `scale_factor` other than `1.0` is refused, as are `copies` (an `add` or `scale` operand stacks its copies on a leading axis; a map of several tensors has none), unit selections, and a `positions` list, which carries one operand row per position. Edit every position, the last token, or one position per row (`row_positions`, below).

**On a circuit-tracer composition** an intervention's role is merged with the transcoders' (only a conflicting declaration is refused), its site must be a module of the model circuit-tracer runs, and attribution sees it in the forward pass but never reaches its gradient: [Tuning: circuit-tracer](tuning_circuit_tracer.md#interventions-and-other-latent models-beside-the-transcoders). circuit-tracer's own interventions (`feature_intervention_forward`, and `model_fwd_intervention` on concept directions; [circuit-tracer backend support](circuit_tracer_backend_support.md)) carry no parameters, so they need no role.

## From a configuration

Every interpretune module attaches the interventions its configuration declares (`tuning_interventions`, a list of `InterventionCfg`) once its model is built and every module a site may name is registered, before its view is attached. So a steered run needs no module code, on any backend and on either training-loop interface:

```yaml
module_cfg:
  class_path: interpretune.config.module.ITConfig
  init_args:
    tuning_interventions:
      - name: steer
        site: "point:hook_resid_post & layers:12"  # block 12's residual output, on every backend
```

`op` is `add` (the default, a steering vector), `scale` or `low_rank_affine`, `shape` defaults to the model's hidden size (`config.hidden_size`, or a TransformerLens model's `cfg.d_model`; `low_rank_affine` needs both sides of its down factor, `shape: [d_model, rank]`), and `scale_factor` is a fixed multiplier on the operand. A configured intervention is always tunable: one attached frozen would start at the identity and never change. To hold a trained operand fixed, refreeze it in a later stage (below). To apply a precomputed one, attach it in code with `frozen="fitted"` for a value computed in the run or `frozen="artifact"` for one loaded from a saved source.

## Selected units

A configured site address may select explicit units as well as one site:

```yaml
tuning_interventions:
  - name: selected_neurons
    site: "point:mlp.out.hook_in & layers:12 & units:[431, 1007]"
    op: add
```

This attaches a `UnitIntervention` with two learned values. Its operand starts at the identity, trains under
`role:intervention:selected_neurons`, and changes only those two units. It does not allocate or optimize a full-width
vector. `scale` learns gains the same way. A configured unit splice names one layer and explicit nonnegative indices;
use one entry per layer. The actual activation width is checked during the forward pass, rather than guessed from the
largest selected index. A `shape`, if supplied, must agree with the selected count.

In code, `UnitIntervention(op, units, operand=...)` also accepts a fixed tensor or a module returning its operand.
`replace` needs an explicit operand. `clamp` takes bounds and no operand, and bounds the selected model coordinates.
Attach fixed interventions with the appropriate frozen role. A unit address on `attach_intervention` must name the
same units as its `UnitIntervention`; attaching a full-width intervention to such an address is refused.

All four modes share the analysis surface's selected-coordinate executor and preserve the complement's autograd path.
See [direct unit payloads](interpretune_intervention_apis.md#direct-unit-payloads) for analysis and normalized doses.

A `UnitIntervention` acts on the selected units' activations at its site. To tune the parameters that produce those
units instead, use a unit adapter (`attach_unit_adapter`, under
[parameter targets](interpretune_intervention_apis.md#parameter-targets)): a trainable delta over the units' weight
slices, which applies at every token and is part of the tensor an export writes.

## Attaching them in code

Attach interventions in `register_tunable_modules()`, which runs once the model exists and before the view is built:

```python
from interpretune.tuning.interventions import OpIntervention, attach_intervention


class MySteeredModule(MyModule):
    def register_tunable_modules(self) -> None:
        super().register_tunable_modules()
        d_model = self.model.config.hidden_size
        attach_intervention(self, "steer", OpIntervention("add", d_model), "point:hook_resid_post & layers:12")
```

## One position per row, from a prefix cache

When an edit acts at one position of each row and the loss reads that same position (a run-on readout's read position,
say), the earlier positions do not depend on the edit and the later ones never reach it. A step can then run each
row's read token alone, reading the earlier tokens from a cache built without gradients, instead of the whole
sequence, which does about $T$ times the work for prompts of $T$ tokens. The read position's logits and the edit's
gradient equal the full sequence's:

```python
from interpretune.tuning.one_position import one_position_batch

read = OpIntervention("low_rank_affine", (d_model, 32))
edit = attach_intervention(self, "read", read, "point:state.active & layers:15 & passes:3")
...
batch = one_position_batch(self.model, input_ids, read_positions, attention_mask, read_edits=[edit])
logits = self.model(**batch).logits[:, -1]  # each row's read position
```

`read_edits` names the edits that act at the read position. They are paused while the prefix is built, so the cache is
the unedited model's, and every other attached intervention edits the prefix as it edits a full sequence. Leave their
`row_positions` unset: the forward holds one column per row. To build each item's prefix once and reuse it across
epochs, `row_prefix_cache` builds one row's cache and `collate_one_position` collates a batch of them per step.
Gradient checkpointing is refused, since transformers drops a checkpointed layer's cache while gradients are enabled,
and so is a cache whose layers a copy cannot replay. The hybrid caches of models with short convolutions, such as
Inkling 2 Mini's, are supported.

## Schedules: phases as stages

finetuning-scheduler's per-phase `refreeze` and `restore` keys let each phase be a stage of the experiment, rather than a step of gradually thawing more. Here the steering vector trains alone. Then a second stage holds it fixed and tunes the last four blocks, starting from where the steering stage ended:

```yaml
0:
  params: ["role:intervention:steer"]
  max_transition_epoch: 2
1:
  params: ["role:base & layers:-4:"]
  refreeze: ["role:intervention:steer"]
  restore: none
```

`layers:-4:` needs the layer structure a venngram component map gives the module's view. Where no published map describes the model, the view addresses tensors by name and role only, and a stage names its blocks by regex instead (for example `model\.model\.layers\.(2[4-7])\..*`). `refreeze` and `restore` run on the core loop; the Lightning callback refuses both keys.

## Several fits in one pass

Cross-validation folds, seeds and learning-rate arms are independent fits of one intervention over the same frozen
model. With `copies` set, they train together: the operand gets a leading copy axis, each batch row carries the copy it
trains, and the frozen model runs once over every copy's rows. Copy $k$ trains exactly as its own fit would, to
floating-point reduction order, because the base is frozen and nothing else couples the copies:

- **Rows.** `ZippedFitLoaders` takes each fit's loader (its rows, its seeded generator) and stacks one batch from each
  per step, with the copy of each row under `copy_index`. Each fit's loader runs on its own stream, so copy $k$ sees
  the batches its fit would see, step by step. Pad every fit's sequences to one fixed length, so rows stack.
- **Loss.** `per_copy_loss` sums each copy's mean loss: the gradient for copy $k$ is then its own fit's.
- **Clipping.** `clip_grad_norm_per_copy` clips each copy by its own norm, in the module's `on_before_optimizer_step`
  hook (the core loop calls it where Lightning does). A Trainer's `gradient_clip_val` is refused.
- **What may train.** A phase that thaws anything but copies operands (a base tensor, a single-copy intervention), or
  an optimizer whose update is not elementwise (only torch's `SGD`, `Adam`, `AdamW`, `RMSprop` and `Adagrad` are
  accepted), is refused by name when training starts and at every phase transition.

```python
from interpretune.tuning.interventions import (
    ZippedFitLoaders, bind_rows, clip_grad_norm_per_copy, intervention_copies, per_copy_loss
)


# configured with `tuning_interventions: [{name: steer, site: ..., copies: 5}]`, and a datamodule whose
# train_dataloader() returns ZippedFitLoaders([fold_0_loader, ..., fold_4_loader])
class MyFoldsModule(MyModule):
    def training_step(self, batch, batch_idx):
        rows = batch["copy_index"].tolist()
        bind_rows(self, row_copies=rows)
        row_losses = self.row_losses(batch)  # one loss per row, shape (batch,)
        loss, per_copy = per_copy_loss(row_losses, rows, intervention_copies(self))
        self.log_dict({f"loss_copy_{k}": v for k, v in enumerate(per_copy)})
        return loss

    def on_before_optimizer_step(self, optimizer):
        clip_grad_norm_per_copy(self, max_norm=1.0)
```

`split_copies(module, "steer")` returns each trained copy as its own single-copy intervention, for whatever exports one.
The copies agree with separate fits per optimizer step: anything paced by epochs follows the zipped loader's epochs,
and a model with active dropout draws one random stream for all the rows, so pace these fits by steps and run the frozen
model without dropout.

### One fit per device

When the copies do not fit one pass (or a fit should keep its own process), run the fits side by side instead:
`interpretune.runners.fits.dispatch_fits` runs each fit as its own process with `CUDA_VISIBLE_DEVICES` set to its
slot, one fit per device at a time. A fit is a command line plus an output directory, so the same dispatcher runs an
interpretune CLI fit or a component's script, and each output directory receives the fit's `fit.log` and
`fit_record.json` (its command, devices, start, end and exit status):

```yaml
# python -m interpretune.runners.fits folds.yaml
devices: ["0", "1"]
fits:
  - {name: fold0, argv: [python, fit.py, --fold, "0", --out, runs/fold0], output_dir: runs/fold0}
  - {name: fold1, argv: [python, fit.py, --fold, "1", --out, runs/fold1], output_dir: runs/fold1}
  - {name: all_rows, argv: [python, fit.py, --out, runs/all_rows], output_dir: runs/all_rows, devices: 2}
```

A fit whose executed layers span two devices asks for `devices: 2` and takes a pair. Fits start in the order given, and
a fit waiting for its devices holds back the ones after it, so a two-device fit is never starved. A fit asking for more
devices than there are is refused before anything starts; a failed fit is recorded, the others run on, and the command
exits non-zero naming it.

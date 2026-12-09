```{include} ../../tuning.md
```

## See it run

Tutorials in the {external+examples:doc}`examples gallery <gallery>` that use this page:

- {external+examples:doc}`notebooks/tuning/role_kinds_tuning`: runs every role kind in one CPU-sized staged schedule.
- {external+examples:doc}`notebooks/tuning/sae_lora_tuning`: tunes LoRA adapters around a frozen, spliced SAE.
- {external+examples:doc}`notebooks/tuning/one_schedule_tuning`: runs one address schedule on the core/HF, TransformerLens and nnsight compositions, with a parity check.
- {external+examples:doc}`notebooks/tuning/interp_engine_tuning`: runs one address schedule through a Hub-delivered adapter.
- {external+examples:doc}`notebooks/tuning/circuit_tracer_tuning`: tunes a base model under its frozen transcoders, then re-fits them.
- {external+examples:doc}`notebooks/neuron_finder/neuron_finder`: screens, steers and tunes MLP neurons.
- {external+examples:doc}`notebooks/bsf_blocks/bsf_blocks`: uses block-sparse featurizer blocks as steering and tuning targets.

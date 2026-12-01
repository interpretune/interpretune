"""Build a Hugging Face model that holds only the modules a computation runs
(``HFFromPretrainedConfig.materialize``).

A run that starts mid-model (from a stored activation at one layer, with the model frozen) executes only the layers
after it, the final norm and the head. Such a model is built on the meta device, and only the tensors of the
materialized modules are read from the checkpoint, onto one device. Every other parameter stays on the meta device and
its module refuses to be called, so a computation that reaches it fails rather than computing on empty weights.

The model is not truncated: layer indices, the tunable view and site addresses keep their original numbering.

The checkpoint is read through transformers' own loading function, which applies the model's key renamings and weight
converters (merging, splitting and dequantizing tensors) exactly as ``from_pretrained`` does, and reads a tensor only
when it is in the state dict it is given. The state dict passed holds only the checkpoint keys whose renamed target is a
materialized parameter, so the other tensors are never read. ``from_pretrained`` itself is not used: its last step
allocates every parameter it did not load and initializes it, which is the memory this avoids.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from typing import Any

import torch

from interpretune.utils.exceptions import MisconfigurationException

# the safetensors opener, a module attribute so a test can count the tensors a load reads
_safe_open: Any = None
# set on each module that refuses calls (its weights were not loaded), and on each parameter read from the checkpoint
UNMATERIALIZED = "_it_unmaterialized"
FROM_CHECKPOINT = "_it_from_checkpoint"


def _opener() -> Any:
    if _safe_open is not None:
        return _safe_open
    from safetensors import safe_open

    return safe_open


def materialized_parameters(model: torch.nn.Module, addresses: Sequence[str]) -> set[str]:
    """The names of ``model``'s parameters that ``addresses`` select, each a venngram address (``layers:13:``,
    ``module:lm_head``) or a parameter's own name, resolved on ``model``'s tunable view.

    Raises:
        MisconfigurationException: If an address selects no tensor, or the addresses select only some of a module's
            own parameters (a module is materialized whole, so that calling it either works or is refused).
    """
    from interpretune.tuning.views import default_view
    from interpretune.tuning.weights import resolve_weight_targets

    view = default_view(model)
    params = dict(model.named_parameters())
    chosen: set[str] = set()
    for address in addresses:
        try:
            names = resolve_weight_targets(model, address, view=view)
        except ValueError as err:
            raise MisconfigurationException(
                f"`materialize` entry {address!r} selects no tensor of {type(model).__name__}: {err}"
            ) from err
        chosen.update(n for n in names if n in params)
    if not chosen:
        raise MisconfigurationException(
            f"`materialize` ({list(addresses)}) selects no parameter of {type(model).__name__}."
        )
    for path, module in model.named_modules():
        own = [f"{path}.{n}" if path else n for n, p in module.named_parameters(recurse=False)]
        picked = [n for n in own if n in chosen]
        if picked and len(picked) != len(own):
            missing = ", ".join(sorted(set(own) - set(picked))[:3])
            raise MisconfigurationException(
                f"`materialize` selects some but not all of `{path}`'s own parameters (not {missing}). A module is"
                " materialized whole: select it by `module:` or by layer."
            )
    return chosen


def _checkpoint_keys(path: str) -> dict[str, list[str]]:
    """The checkpoint's tensor keys by safetensors file."""
    index = os.path.join(path, "model.safetensors.index.json")
    single = os.path.join(path, "model.safetensors")
    if os.path.isfile(index):
        with open(index, encoding="utf-8") as f:
            weight_map = json.load(f)["weight_map"]
        by_file: dict[str, list[str]] = {}
        for key, file in weight_map.items():
            by_file.setdefault(os.path.join(path, file), []).append(key)
        return by_file
    if os.path.isfile(single):
        with _opener()(single, framework="pt") as f:
            return {single: list(f.keys())}
    raise MisconfigurationException(
        f"`materialize` reads safetensors files, but {path} holds neither `model.safetensors` nor"
        " `model.safetensors.index.json`."
    )


def load_materialized(
    model: torch.nn.Module, path: str, names: set[str], device: torch.device, dtype: torch.dtype | None = None
) -> None:
    """Load ``model``'s parameters ``names`` from the safetensors checkpoint in ``path`` onto ``device``, reading
    only their tensors, and move every buffer to ``device``. ``model`` was built with its parameters on the meta
    device (:func:`interpretune.runners.distributed.params_on_meta`).

    Raises:
        MisconfigurationException: If ``model`` is not a ``PreTrainedModel``, or a selected parameter is supplied by
            no checkpoint key (a parameter tied to one stored under another module's name, for one), or the load
            reports a conversion error or a shape mismatch.
    """
    from transformers import PreTrainedModel, conversion_mapping, core_model_loading
    from transformers.modeling_utils import LoadStateDictConfig

    if not isinstance(model, PreTrainedModel):
        raise MisconfigurationException(
            f"`materialize` loads through transformers' checkpoint conversion, which needs a `PreTrainedModel`, not a"
            f" {type(model).__name__}."
        )
    transforms = conversion_mapping.get_model_conversion_mapping(model)
    renamings = [t for t in transforms if isinstance(t, core_model_loading.WeightRenaming)]
    converters = [t for t in transforms if isinstance(t, core_model_loading.WeightConverter)]
    if len(renamings) + len(converters) != len(transforms):
        other = {type(t).__name__ for t in transforms} - {"WeightRenaming", "WeightConverter"}
        raise MisconfigurationException(
            f"`materialize` knows transformers' key renamings and weight converters, but {type(model).__name__}'s"
            f" conversion mapping also has {', '.join(sorted(other))}."
        )
    meta_state = model.state_dict()
    prefix = getattr(model, "base_model_prefix", None) or None
    handles, state = [], {}
    try:
        for file, keys in _checkpoint_keys(path).items():
            wanted = [
                k
                for k in keys
                if core_model_loading.rename_source_key(k, renamings, converters, prefix, meta_state)[0] in names
            ]
            if not wanted:
                continue
            handle = _opener()(file, framework="pt")
            handle.__enter__()
            handles.append(handle)
            state.update({k: handle.get_slice(k) for k in wanted})
        load_config = LoadStateDictConfig(
            device_map={"": device},
            dtype=dtype,
            dtype_plan=model._get_dtype_plan(dtype) if dtype is not None else {},
            weight_mapping=renamings + converters,  # renamings apply first anyway, then at most one converter
        )
        info, _ = core_model_loading.convert_and_load_state_dict_in_model(model, state, load_config)
    finally:
        for handle in handles:
            handle.__exit__(None, None, None)
    unloaded = sorted(names & set(info.missing_keys))
    if unloaded or info.mismatched_keys or info.conversion_errors:
        problems = [f"no checkpoint key supplies {', '.join(unloaded[:3])}"] if unloaded else []
        problems += [f"shape mismatches: {sorted(info.mismatched_keys)[:3]}"] if info.mismatched_keys else []
        problems += (
            [f"conversion errors: {dict(list(info.conversion_errors.items())[:3])}"] if info.conversion_errors else []
        )
        raise MisconfigurationException(
            f"`materialize` could not load {type(model).__name__}'s selected parameters from {path}:"
            f" {'; '.join(problems)}."
            " A parameter tied to another is stored under that one's name: materialize the module that stores it too."
        )
    for name, param in model.named_parameters():
        if name in names:
            setattr(param, FROM_CHECKPOINT, True)  # every rank reads the same values, so a placement need not send them
    for module in model.modules():
        for name, buf in module._buffers.items():
            if buf is not None and buf.device != device:
                module._buffers[name] = buf.to(device)


def refuse_unmaterialized(model: torch.nn.Module, addresses: Sequence[str]) -> list[str]:
    """Make each module that holds unloaded parameters refuse to be called, and return their paths: a module owning
    a parameter left on the meta device, and a module all of whose parameters are on it (a whole unloaded layer),
    so a call into an unloaded layer is refused at the layer, before its forward reads any argument."""
    refused = []
    for path, module in model.named_modules():
        own = any(p.is_meta for p in module.parameters(recurse=False))
        params = list(module.parameters())
        if own or (params and all(p.is_meta for p in params)):

            def refuse(mod: torch.nn.Module, args: Any, *, _path: str = path) -> None:
                raise MisconfigurationException(
                    f"`{_path or type(mod).__name__}` was not materialized (`hf_from_pretrained_cfg.materialize`:"
                    f" {list(addresses)}), so it holds no weights. A computation that calls it needs it materialized."
                )

            module.register_forward_pre_hook(refuse)
            setattr(module, UNMATERIALIZED, True)
            refused.append(path)
    return refused


def unloaded_parameters(module: torch.nn.Module) -> list[torch.nn.Parameter]:
    """The parameters a ``materialize`` build left on the meta device: those owned by modules that refuse calls.

    A placement leaves them where they are, since no computation reads them.
    """
    return [
        p
        for m in module.modules()
        if getattr(m, UNMATERIALIZED, False)
        for p in m.parameters(recurse=False)
        if p.is_meta
    ]

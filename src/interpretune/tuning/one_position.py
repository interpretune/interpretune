"""Train an edit at one position per batch row from a prefix cache, computing that position alone.

When a trainable edit acts at one position of each row and the loss reads that same position, causal attention makes
every other position irrelevant to the gradient: later positions never reach it, and earlier positions do not depend on
the edit, so their keys, values and recurrent states at every layer are the unedited model's. The edit's gradient is
therefore exact from a forward and backward over that one position, reading the earlier positions from a cache built
without gradients. Run over the full sequence instead, a step does about $T$ times the needed work ($T$ the padded
prompt length) and keeps every position's activations for the backward.

:func:`one_position_batch` builds such a batch from token ids and one read position per row: the rows' prefixes
(the tokens before each read position) are left-padded to a common length and run once without gradients, with the
padding mask and each row's own position ids, and the returned forward arguments run every row's read token in one
column, with the mask extended by that column, the read position as its position id, and the prefix cache.
:func:`row_prefix_cache` and :func:`collate_one_position` split the same construction for a cache built once per item
and reused across epochs: each row's prefix cache is built alone, then collated into one batch per step.

The edit seam is unchanged: an intervention attached with :func:`~interpretune.tuning.interventions.attach_intervention`
(a pass-bound site included) edits the one column the forward holds, so its ``row_positions`` stays ``None``. The
forward runs every layer in the same order as the full sequence's, so a pass-bound site's call count is unchanged. The
read position's logits are the forward's last (and only) column.

The prefix must be the unedited model's, so the edits that act at the read position are named in ``read_edits`` and
paused while the prefix is built (:func:`~interpretune.tuning.interventions.paused_interventions`); any other attached
intervention edits the prefix as it edits a full sequence (a frozen edit that is part of the model, say). Which kind an
attached intervention is cannot be told from the model, so building a prefix while any is attached and ``read_edits``
is not given is refused.

Two conditions make the forward silently wrong, so both are refused: gradient checkpointing (``transformers`` drops the
cache from a checkpointed layer with only a warning, so the read token would run without its context), and a cache
whose layers a forward writes into in place without a copy that clones them
(:func:`~interpretune.analysis.backends.prefix_cache.fresh_prefix_cache`). Position ids are always passed: a model
that derives them from the cache length would read the padded columns' count instead of each row's position.
"""

from __future__ import annotations

import inspect
from collections.abc import Sequence
from contextlib import AbstractContextManager, nullcontext
from typing import Any

import torch
from torch import nn

from interpretune.analysis.backends.prefix_cache import fresh_prefix_cache
from interpretune.tuning.interventions import hooked_interventions, paused_interventions

__all__ = ["collate_one_position", "one_position_batch", "row_prefix_cache"]


def _cache_kwarg(model: nn.Module) -> str:
    """The name ``model``'s forward takes its cache under: ``cache`` from ``transformers`` 5.24,
    ``past_key_values`` before."""
    params = inspect.signature(model.forward).parameters
    for name in ("cache", "past_key_values"):
        if name in params:
            return name
    raise TypeError(
        f"{type(model).__name__}.forward takes neither `cache` nor `past_key_values`, so it cannot run a read position "
        "from a prefix cache"
    )


def _prefix_logits_kwargs(model: nn.Module) -> dict[str, int]:
    """Ask the prefix forward for one column of logits when the model's forward takes a count, since the prefix pass
    keeps only its cache: the full head is a ``(batch, prefix, vocab)`` fp32 tensor (2.3 GiB for three rows of 1,039
    tokens over Inkling 2 Mini's 201,024, and its logit softcap allocates as much again). A model whose forward takes
    no count builds the full logits, which is correct but not lean."""
    params = inspect.signature(model.forward).parameters
    for name in ("logits_to_keep", "num_logits_to_keep"):
        if name in params:
            return {name: 1}
    return {}


def _refuse_checkpointing(model: nn.Module) -> None:
    if getattr(model, "is_gradient_checkpointing", False):
        raise RuntimeError(
            f"{type(model).__name__} has gradient checkpointing enabled, and transformers drops the cache from a "
            "checkpointed layer while gradients are enabled, so the read position would run without its context; "
            "disable gradient checkpointing for one-position training"
        )


def _prefix_context(model: nn.Module, read_edits: Sequence[nn.Module] | None) -> AbstractContextManager:
    """The context the prefix forward runs in: the read-position edits paused, every other attached one active."""
    hooked = hooked_interventions(model)
    if read_edits is None:
        if hooked:
            kinds = ", ".join(type(i).__name__ for i in hooked)
            raise ValueError(
                f"{len(hooked)} intervention(s) are attached to {type(model).__name__} ({kinds}); name the ones that "
                "act at the read position in `read_edits` (pass () if none does). Those are paused while the prefix "
                "is built, and the others edit the prefix as they edit a full sequence."
            )
        return nullcontext()
    edits = list(read_edits)
    if stray := [type(e).__name__ for e in edits if all(e is not h for h in hooked)]:
        raise ValueError(
            f"read_edits holds {len(stray)} intervention(s) not attached to {type(model).__name__}: {stray}"
        )
    return paused_interventions(edits)


def _returned_cache(output: Any, model: nn.Module) -> Any:
    cache = getattr(output, "cache", None)
    if cache is None:
        cache = getattr(output, "past_key_values", None)
    if cache is None:
        raise TypeError(f"{type(model).__name__} returned no cache for `use_cache=True`, so it has no prefix to hold")
    return cache


def _row_tokens(input_ids: torch.Tensor, attention_mask: torch.Tensor | None) -> list[torch.Tensor]:
    """Each row's tokens without its padding, on either side."""
    if input_ids.ndim != 2:
        raise ValueError(f"input_ids must be (batch, sequence), got shape {tuple(input_ids.shape)}")
    if attention_mask is None:
        return list(input_ids)
    if attention_mask.shape != input_ids.shape:
        raise ValueError(
            f"attention_mask shape {tuple(attention_mask.shape)} does not match input_ids {tuple(input_ids.shape)}"
        )
    rows = []
    for b, (ids, mask) in enumerate(zip(input_ids, attention_mask.bool())):
        kept = torch.nonzero(mask).flatten()
        if kept.numel() and int(kept[-1] - kept[0]) + 1 != kept.numel():
            raise ValueError(
                f"row {b}'s attention mask is not one contiguous run of tokens, so its positions are unclear"
            )
        rows.append(ids[mask])
    return rows


def _check_positions(read_positions: Sequence[int], lengths: Sequence[int]) -> tuple[int, ...]:
    positions = tuple(int(p) for p in read_positions)
    if len(positions) != len(lengths):
        raise ValueError(f"read_positions has {len(positions)} entries for {len(lengths)} rows; give one per row")
    for b, (p, n) in enumerate(zip(positions, lengths)):
        if not 1 <= p < n:
            raise ValueError(
                f"row {b}'s read position {p} must name a token after the first and within its {n} tokens: position 0 "
                "has no earlier tokens to cache, so run it as a full sequence"
            )
    return positions


def _read_step(
    model: nn.Module, cache: Any, read_tokens: torch.Tensor, positions: tuple[int, ...], prefix_mask: torch.Tensor
) -> dict[str, Any]:
    """The forward arguments that run every row's read token in one column from ``cache``."""
    device = prefix_mask.device
    return {
        "input_ids": read_tokens.reshape(-1, 1).to(device),
        "attention_mask": torch.cat([prefix_mask, prefix_mask.new_ones((prefix_mask.shape[0], 1))], dim=1),
        "position_ids": torch.tensor(positions, device=device, dtype=torch.long)[:, None],
        _cache_kwarg(model): cache,
        "use_cache": True,
    }


def one_position_batch(
    model: nn.Module,
    input_ids: torch.Tensor,
    read_positions: Sequence[int],
    attention_mask: torch.Tensor | None = None,
    *,
    read_edits: Sequence[nn.Module] | None = None,
    pad_token_id: int = 0,
) -> dict[str, Any]:
    """Forward arguments that run each row's token at its read position alone, from a prefix cache of the earlier
    tokens built without gradients.

    The prefixes (each row's tokens before its read position) are left-padded to the longest and run once under
    ``torch.no_grad()``, with the padding mask and each row's own position ids. Pass the result to ``model``; its
    logits' last column is each row's read position, and an attached intervention edits that column.

    Args:
        model: The ``transformers`` causal language model, on the device of ``input_ids``.
        input_ids: ``(batch, sequence)`` token ids, padded on either side.
        read_positions: One position per row, counted in that row's own tokens from zero (its position id). It must
            have an earlier token: position 0 has nothing to cache.
        attention_mask: ``(batch, sequence)`` with ones on each row's tokens (one contiguous run), or ``None`` when no
            row is padded.
        read_edits: The attached interventions that act at the read position, paused while the prefix is built;
            required (``()`` when none is) whenever an intervention is attached to ``model``.
        pad_token_id: The token the left padding holds; masked out, so any id in the vocabulary serves.

    Returns:
        ``input_ids`` ``(batch, 1)``, ``attention_mask`` ``(batch, prefix + 1)``, ``position_ids`` ``(batch, 1)``, the
        prefix cache (under ``cache`` or ``past_key_values``, as the model's forward names it) and ``use_cache``.

    Raises:
        ValueError: the shapes disagree, a row's mask is not contiguous, a read position has no earlier token or lies
            past the row's tokens, or interventions are attached and ``read_edits`` is missing or names another.
        RuntimeError: ``model`` has gradient checkpointing enabled.
        TypeError: ``model`` takes or returns no cache, or returns one a copy cannot replay.
    """
    _refuse_checkpointing(model)
    context = _prefix_context(model, read_edits)
    rows = _row_tokens(input_ids, attention_mask)
    positions = _check_positions(read_positions, [len(r) for r in rows])
    width, device = max(positions), input_ids.device
    prefix = torch.full((len(rows), width), pad_token_id, dtype=input_ids.dtype, device=device)
    mask = torch.zeros((len(rows), width), dtype=torch.long, device=device)
    position_ids = torch.zeros((len(rows), width), dtype=torch.long, device=device)
    for b, (tokens, p) in enumerate(zip(rows, positions)):
        prefix[b, width - p :] = tokens[:p]
        mask[b, width - p :] = 1
        position_ids[b, width - p :] = torch.arange(p, device=device)
    with torch.no_grad(), context:
        output = model(
            input_ids=prefix,
            attention_mask=mask,
            position_ids=position_ids,
            use_cache=True,
            **_prefix_logits_kwargs(model),
        )
    cache = fresh_prefix_cache(_returned_cache(output, model))
    read_tokens = torch.stack([tokens[p] for tokens, p in zip(rows, positions)])
    return _read_step(model, cache, read_tokens, positions, mask)


def row_prefix_cache(
    model: nn.Module, prefix_ids: torch.Tensor, *, read_edits: Sequence[nn.Module] | None = None
) -> Any:
    """One row's prefix cache: ``prefix_ids`` (the row's tokens before its read position, unpadded) run alone under
    ``torch.no_grad()``, to keep beside the row and collate per step with :func:`collate_one_position`.

    ``read_edits`` is as for :func:`one_position_batch`: the attached interventions paused while the prefix runs.

    Raises:
        ValueError: ``prefix_ids`` is not a nonempty 1D tensor, or interventions are attached and ``read_edits`` is
            missing or names another.
        TypeError: ``model`` returns no cache, or one a copy cannot replay.
    """
    if prefix_ids.ndim != 1 or not prefix_ids.numel():
        raise ValueError(f"prefix_ids must be one row's nonempty 1D token ids, got shape {tuple(prefix_ids.shape)}")
    with torch.no_grad(), _prefix_context(model, read_edits):
        output = model(input_ids=prefix_ids[None], use_cache=True, **_prefix_logits_kwargs(model))
    cache = _returned_cache(output, model)
    fresh_prefix_cache(cache)  # refuse a cache a step could not replay now, not at the first collation
    return cache


def _left_pad(tensor: torch.Tensor, length: int) -> torch.Tensor:
    """Zero-pad a ``(1, heads, seq, dim)`` key or value tensor on the left of its sequence axis to ``length``."""
    if (pad := length - tensor.shape[-2]) <= 0:
        return tensor
    return torch.cat([tensor.new_zeros((*tensor.shape[:-2], pad, tensor.shape[-1])), tensor], dim=-2)


def _stack_states(rows: list[Any], attr: str, index: int) -> torch.Tensor | None:
    states = [getattr(r, attr)[index] for r in rows]
    if all(s is None for s in states):
        return None
    if any(s is None for s in states):
        raise ValueError(
            f"the row caches disagree on whether {attr}[{index}] is set, so they come from different models"
        )
    return torch.cat(states, dim=0)


def _collate_layer(layer: Any, rows: list[Any], width: int, state_types: tuple[type, ...]) -> None:
    """Fill ``layer`` (a copy of the first row's) with every row's entries, as if their prefixes had been left-
    padded to ``width`` and masked."""
    if getattr(rows[0], "keys", None) is not None:
        window = getattr(layer, "sliding_window", None)
        # a sliding layer holds at most its window's last `window - 1` columns of the padded prefix
        kept = min(width, window - 1) if window is not None else width
        layer.keys = torch.cat([_left_pad(r.keys, kept) for r in rows], dim=0)
        layer.values = torch.cat([_left_pad(r.values, kept) for r in rows], dim=0)
        if window is not None:
            layer.cumulative_length = width
    if type(layer) in state_types:
        # a convolution state is the window of the last inputs (zeros before the sequence), the same for padded and
        # unpadded prefixes, so the rows' states stack as they are
        layer.conv_states = {i: _stack_states(rows, "conv_states", i) for i in rows[0].conv_states}
        layer.recurrent_states = {i: _stack_states(rows, "recurrent_states", i) for i in rows[0].recurrent_states}


def collate_one_position(
    model: nn.Module, caches: Sequence[Any], read_tokens: Sequence[int] | torch.Tensor, read_positions: Sequence[int]
) -> dict[str, Any]:
    """Forward arguments that run each row's read token from its own prefix cache (:func:`row_prefix_cache`), the
    caches collated into one.

    Row ``b``'s cache must hold exactly its tokens before ``read_positions[b]``. The collated keys and values are
    zero-padded on the left to the longest prefix and masked out; a sliding-window layer keeps its window's last columns
    of that length; convolution and recurrent states stack as they are.

    Args:
        model: The causal language model the caches were built with.
        caches: One batch-size-1 cache per row.
        read_tokens: Each row's token at its read position.
        read_positions: Each row's read position, which is its prefix length.

    Returns:
        The same forward arguments as :func:`one_position_batch`.

    Raises:
        ValueError: the counts disagree, a cache holds more than one row or a prefix of another length than its read
            position, or the caches differ in structure.
        RuntimeError: ``model`` has gradient checkpointing enabled.
        TypeError: a cache holds a layer a copy cannot replay.
    """
    from interpretune.analysis.backends.prefix_cache import _state_layer_types

    _refuse_checkpointing(model)
    positions = tuple(int(p) for p in read_positions)
    tokens = torch.as_tensor(read_tokens).flatten()
    if not (len(caches) == len(positions) == tokens.numel()) or not caches:
        raise ValueError(
            f"got {len(caches)} caches, {tokens.numel()} read tokens and {len(positions)} read positions; give one of "
            "each per row"
        )
    caches = [fresh_prefix_cache(c) for c in caches]
    for b, (cache, p) in enumerate(zip(caches, positions)):
        if (length := cache.get_seq_length()) != p:
            raise ValueError(f"row {b}'s cache holds {length} tokens but its read position is {p}; they must agree")
        if len(cache.layers) != len(caches[0].layers):
            raise ValueError(f"row {b}'s cache has {len(cache.layers)} layers and row 0's {len(caches[0].layers)}")
    batches = {t.shape[0] for c in caches for layer in c.layers for t in _layer_tensors(layer)}
    if batches - {1}:
        raise ValueError(f"each row cache must hold one row; got batch sizes {sorted(batches)}")
    width, state_types = max(positions), _state_layer_types()
    collated = fresh_prefix_cache(caches[0])
    for i, layer in enumerate(collated.layers):
        _collate_layer(layer, [c.layers[i] for c in caches], width, state_types)
    device = tokens.device
    for layer in collated.layers:
        if (keys := getattr(layer, "keys", None)) is not None:
            device = keys.device
            break
    mask = torch.zeros((len(positions), width), dtype=torch.long, device=device)
    for b, p in enumerate(positions):
        mask[b, width - p :] = 1
    return _read_step(model, collated, tokens, positions, mask)


def _layer_tensors(layer: Any) -> list[torch.Tensor]:
    found = [t for t in (getattr(layer, "keys", None), getattr(layer, "values", None)) if isinstance(t, torch.Tensor)]
    for attr in ("conv_states", "recurrent_states"):
        found += [t for t in (getattr(layer, attr, None) or {}).values() if isinstance(t, torch.Tensor)]
    return found

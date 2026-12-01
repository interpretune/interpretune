"""A prefix key/value cache handed to a model backend's traces, and the batch keys that carry it.

An attribution that scores one position can run its forward and backward pass on that position alone, reading the
rest of the sequence from a key/value cache built beforehand without gradients. A batch carries the cache under
``past_key_values``. A backend either honours it on every trace it runs, or refuses the batch by name: a dropped cache
runs the scored tokens without their context and returns plausible, wrong values.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

#: The batch keys that carry a prefix cache to the model's forward, beside the tokens and the attention mask.
PREFIX_CACHE_KEYS = ("past_key_values", "use_cache", "cache_position")


def carries_prefix_cache(batch: Any) -> bool:
    """Whether ``batch`` hands the model a prefix key/value cache."""
    return isinstance(batch, Mapping) and batch.get("past_key_values") is not None


def _replayable_layer_types() -> tuple[type, ...]:
    from transformers.cache_utils import DynamicLayer, DynamicSlidingWindowLayer

    return DynamicLayer, DynamicSlidingWindowLayer


def _state_layer_types() -> tuple[type, ...]:
    """The linear-attention cache layers (alone, or beside a dynamic attention layer) that a copy can replay once
    their convolution and recurrent states are cloned.

    They exist only in the ``transformers`` releases that added them.
    """
    from transformers import cache_utils

    names = (
        "LinearAttentionLayer",
        "LinearAttentionAndFullAttentionLayer",
        "LinearAttentionAndSlidingWindowAttentionLayer",
    )
    return tuple(kind for name in names if (kind := getattr(cache_utils, name, None)) is not None)


#: A linear-attention layer's per-state bookkeeping, which a forward rewrites entry by entry.
_STATE_FLAGS = (
    "is_conv_states_initialized",
    "is_recurrent_states_initialized",
    "has_previous_state",
    "conv_kernel_size",
)


def _fresh_layer(layer: Any, state_types: tuple[type, ...]) -> Any:
    fresh = copy.copy(layer)
    if type(layer) in state_types:
        # a forward writes these states in place (`copy_`), so each copy needs its own
        fresh.conv_states = {i: None if t is None else t.clone() for i, t in layer.conv_states.items()}
        fresh.recurrent_states = {i: None if t is None else t.clone() for i, t in layer.recurrent_states.items()}
        for flags in _STATE_FLAGS:
            setattr(fresh, flags, dict(getattr(layer, flags)))
    return fresh


def fresh_prefix_cache(cache: Any) -> Any:
    """A copy of ``cache`` that one forward pass can extend without changing the cache the caller holds.

    A forward pass appends its own keys and values to the cache it is handed, and a trace may run the model more than
    once, so each forward starts from this copy and every one of them reads the same prefix. For the keys and values
    only the cache's structure is copied: a dynamic layer extends itself by concatenating into new tensors and
    reassigning them, so the copy shares the prefix tensors and costs no memory.

    That holds only for the dynamic layers (``DynamicLayer``, ``DynamicSlidingWindowLayer``). A linear-attention layer
    (``LinearAttentionLayer``, or one beside a dynamic attention layer, as a hybrid model such as Inkling 2 Mini
    builds) also holds convolution and recurrent states, which a forward overwrites in place, so the copy clones those
    states (one window of the last inputs per state, a small tensor) and their flags. Any other cache is refused rather
    than copied on a guess: a static cache writes into its preallocated tensors in place, so a copy sharing them would
    let one forward overwrite the prefix the next one reads.

    Raises:
        TypeError: ``cache`` is not a ``transformers`` ``Cache``, offloads its layers, or holds a layer of another kind.
    """
    from transformers.cache_utils import Cache

    if not isinstance(cache, Cache):
        raise TypeError(
            f"past_key_values must be a transformers Cache (a DynamicCache); got {type(cache).__name__}. Build the "
            "prefix with `use_cache=True` and pass the `past_key_values` the forward returns."
        )
    if getattr(cache, "offloading", False):
        raise TypeError(
            f"a prefix cache that offloads its layers ({type(cache).__name__} with offloading=True) moves its tensors "
            "between devices during a forward, so it cannot be replayed for every trace; build it without offloading"
        )
    state_types = _state_layer_types()
    replayable = (*_replayable_layer_types(), *state_types)
    if other := sorted({type(layer).__name__ for layer in cache.layers if type(layer) not in replayable}):
        raise TypeError(
            f"a prefix cache can hold only {[kind.__name__ for kind in replayable]} layers, which a copy can extend "
            f"without writing into the prefix; got {other}. A static cache writes in place, so build the prefix with "
            "the model's default (dynamic) cache."
        )
    fresh = copy.copy(cache)
    fresh.layers = [_fresh_layer(layer, state_types) for layer in cache.layers]
    return fresh


def prefix_cache_kwargs(batch: Mapping[str, Any]) -> dict[str, Any]:
    """The forward arguments that hand ``batch``'s prefix cache, freshly copied, to one forward pass.

    Empty when the batch carries no cache. ``use_cache`` defaults to ``True``, since a model told not to use its cache
    ignores the one it is handed.
    """
    if not carries_prefix_cache(batch):
        return {}
    kwargs = {key: batch[key] for key in PREFIX_CACHE_KEYS if batch.get(key) is not None}
    kwargs["past_key_values"] = fresh_prefix_cache(batch["past_key_values"])
    kwargs.setdefault("use_cache", True)
    return kwargs


def refuse_prefix_cache(batch: Any, backend: str) -> None:
    """Refuse, by name, a batch carrying a prefix cache that ``backend`` cannot honour.

    Raises:
        NotImplementedError: ``batch`` carries ``past_key_values``.
    """
    if carries_prefix_cache(batch):
        raise NotImplementedError(
            f"the {backend} backend cannot run a trace from a prefix key/value cache (`past_key_values` in the batch); "
            "dropping it would score the tokens without their context. Pass the whole sequence, or use the nnsight "
            "model backend, which runs each trace from the cache."
        )

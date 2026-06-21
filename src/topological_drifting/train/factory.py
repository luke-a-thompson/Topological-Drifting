"""Model factory for topological drifting.

A single entry point that sizes a model to a signal domain. The model maps a
flattened 0-cochain (optionally time-augmented) to a drift/velocity of the same
size, matching the conventions used by the training loop and losses.
"""

from __future__ import annotations

from jax import Array

from topological_drifting.models import MLP


def make_mlp(
    signal_size: int,
    *,
    width_size: int = 256,
    depth: int = 3,
    time_conditioned: bool = True,
    key: Array,
) -> MLP:
    """Build an MLP drift model for a domain with ``signal_size`` cells.

    When ``time_conditioned`` is set the model takes an extra scalar time input,
    so flow-matching losses can pass ``concat([x_t, t])``.
    """

    in_size = signal_size + (1 if time_conditioned else 0)
    return MLP(in_size, signal_size, width_size, depth, key=key)

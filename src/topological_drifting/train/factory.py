"""Model factory for topological drifting.

A single entry point that sizes a model to a signal domain. The model maps a
flattened 0-cochain or latent vector to a generated signal of the same size,
matching the conventions used by the drifting loss.
"""

from __future__ import annotations

from jax import Array

from topological_drifting.models import MLP


def make_mlp(
    signal_size: int,
    *,
    width_size: int = 256,
    depth: int = 3,
    key: Array,
) -> MLP:
    """Build an MLP drift model for a domain with ``signal_size`` cells."""

    return MLP(signal_size, signal_size, width_size, depth, key=key)

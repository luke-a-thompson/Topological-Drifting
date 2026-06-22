"""Loss helpers for topological drifting."""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jax import Array

from topological_drifting.train.drift_geometries import DriftGeometry, SourceSampler


def generate(
    model: eqx.Module,
    batch: dict[str, Array],
    key: Array,
    *,
    target: str,
    source: str | None = None,
    sampler: SourceSampler | None = None,
    noise_scale: float = 1.0,
) -> tuple[Array, Array]:
    """Map a batch's source signal to generated samples paired with the target.

    The source convention is shared by the drifting loss and the Wasserstein
    evaluators: use the ``source`` field when given, else draw from ``sampler``
    if provided, else standard Gaussian noise shaped like ``target``. ``model``
    acts on a single example and is vmapped over the batch axis here.
    """

    pos = batch[target].astype(jnp.float32)
    if source is not None:
        model_input = batch[source].astype(jnp.float32)
    elif sampler is not None:
        model_input = sampler(key, pos.shape[0], pos.shape[1:], pos.dtype)
    else:
        model_input = noise_scale * jr.normal(key, pos.shape, dtype=pos.dtype)
    return jax.vmap(model)(model_input), pos


def compute_drift_field(
    x_bd: Array,
    ypos_bd: Array,
    yneg_bd: Array,
    geometry: DriftGeometry,
    temp: float = 0.05,
    eps: float = 1e-12,
    mask: Array | None = None,
) -> Array:
    """Compute V_pq(x) using a pluggable geometry.

    ``mask`` marks valid samples, shared by ``x``, ``ypos`` and ``yneg`` (the
    drifting use pairs the same batch against itself). Padded rows and targets
    are pushed to infinite distance so they carry no kernel mass.
    """

    n_x = x_bd.shape[0]
    n_neg = yneg_bd.shape[0]

    targets = jnp.concatenate([yneg_bd, ypos_bd], axis=0)

    dist = geometry.distance(x_bd, targets)
    if mask is not None:
        target_mask = jnp.concatenate([mask, mask], axis=0)
        dist = jnp.where(mask[:, None] & target_mask[None, :], dist, jnp.inf)

    # Remove self-neighbor influence for paired generated batches.
    if n_x == n_neg:
        self_mask = jnp.eye(n_x, n_neg, dtype=bool)
        dist = dist.at[:, :n_neg].set(jnp.where(self_mask, jnp.inf, dist[:, :n_neg]))

    kernel = jnp.exp(-dist / temp)

    row_mass = jnp.sum(kernel, axis=-1, keepdims=True)
    col_mass = jnp.sum(kernel, axis=-2, keepdims=True)
    normalizer = jnp.sqrt(jnp.maximum(row_mass * col_mass, eps))
    normalized_kernel = kernel / normalizer

    k_neg = normalized_kernel[:, :n_neg]
    k_pos = normalized_kernel[:, n_neg:]

    pos_coeff = k_pos * jnp.sum(k_neg, axis=-1, keepdims=True)
    neg_coeff = k_neg * jnp.sum(k_pos, axis=-1, keepdims=True)

    disp = geometry.displacement(x_bd, targets)
    disp_neg = disp[:, :n_neg]
    disp_pos = disp[:, n_neg:]

    return jnp.einsum("bn,bn...->b...", pos_coeff, disp_pos) - jnp.einsum(
        "bn,bn...->b...", neg_coeff, disp_neg
    )


def drifting_sample_loss(
    gen: Array,
    pos: Array,
    geometry: DriftGeometry,
    *,
    mask: Array | None = None,
    temp: float = 0.05,
) -> Array:
    """Return per-sample stop-gradient drifting losses.

    The value is the squared geodesic gap to the retracted drift target
    ``update(gen, V)``. Because that target is stopped, gradients flow only
    through ``gen`` and point along the mean-shift drift direction. For
    Euclidean geometry this reduces to ``||V(gen)||^2``.
    """

    drift = compute_drift_field(gen, pos, gen, geometry, temp=temp, mask=mask)
    target = jax.lax.stop_gradient(geometry.update(gen, drift, 1.0))
    return geometry.paired_sq_distance(gen, target)


def drifting_loss(
    model: eqx.Module,
    batch: dict[str, Array],
    mask: Array,
    key: Array,
    *,
    geometry: DriftGeometry,
    target: str = "x1",
    source: str | None = None,
    temp: float = 0.05,
    noise_scale: float = 1.0,
) -> Array:
    """Mask-aware drifting loss for an Equinox generator.

    If ``source`` is provided, the model maps that batch field to generated
    samples. Otherwise it maps Gaussian noise with the same shape as ``target``.
    """

    gen, pos = generate(
        model, batch, key, target=target, source=source, noise_scale=noise_scale
    )
    per_sample = drifting_sample_loss(gen, pos, geometry, mask=mask, temp=temp)
    weight = mask.astype(per_sample.dtype)
    return jnp.sum(per_sample * weight) / jnp.maximum(jnp.sum(weight), 1.0)

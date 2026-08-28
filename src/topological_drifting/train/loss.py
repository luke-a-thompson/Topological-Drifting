"""Loss helpers for topological drifting."""

import math
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jax import Array

from topological_drifting.train.drift_geometries import DriftGeometry, SourceSampler


class _FieldInputs(NamedTuple):
    dist_neg: Array
    dist_pos: Array
    valid_neg: Array
    valid_pos: Array
    disp_neg: Array
    disp_pos: Array
    feature_scale: Array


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
    mask: Array | None = None,
    normalize_distances: bool = False,
    kernel_normalization: str = "y",
    exclude_self: bool = False,
) -> Array:
    """Compute the paper's finite-batch drifting field in a chosen geometry.

    ``mask`` marks valid samples, shared by ``x``, ``ypos`` and ``yneg`` (the
    drifting use pairs the same batch against itself). Padded rows and targets
    carry no kernel mass. Set ``exclude_self`` when ``yneg`` is the same
    generated cohort as ``x``; the paper applies a large diagonal distance
    penalty before constructing the affinity.
    """

    inputs = _prepare_field_inputs(
        x_bd,
        ypos_bd,
        yneg_bd,
        geometry,
        mask=mask,
        normalize_distances=normalize_distances,
        exclude_self=exclude_self,
    )
    return _field_at_temperature(
        inputs,
        temp=temp,
        kernel_normalization=kernel_normalization,
    )


def _prepare_field_inputs(
    x: Array,
    ypos: Array,
    yneg: Array,
    geometry: DriftGeometry,
    *,
    mask: Array | None,
    normalize_distances: bool,
    exclude_self: bool,
) -> _FieldInputs:
    """Compute temperature-independent distances and displacements once."""

    negative_count = yneg.shape[0]
    targets = jnp.concatenate([yneg, ypos], axis=0)
    dist = geometry.distance(x, targets)
    dist_neg = dist[:, :negative_count]
    dist_pos = dist[:, negative_count:]
    displacement = geometry.displacement(x, targets)
    disp_neg = displacement[:, :negative_count]
    disp_pos = displacement[:, negative_count:]
    if mask is not None:
        if not (
            x.shape[0] == ypos.shape[0] == yneg.shape[0] == mask.shape[0]
        ):
            raise ValueError("A shared mask requires equal batch dimensions.")
        valid_pairs = mask[:, None] & mask[None, :]
        valid_neg = valid_pairs
        valid_pos = valid_pairs
    else:
        valid_neg = jnp.ones_like(dist_neg, dtype=bool)
        valid_pos = jnp.ones_like(dist_pos, dtype=bool)

    if normalize_distances:
        dist = jnp.concatenate([dist_neg, dist_pos], axis=1)
        valid = jnp.concatenate([valid_neg, valid_pos], axis=1)
        mean_distance = jnp.sum(jnp.where(valid, dist, 0.0)) / jnp.maximum(
            jnp.sum(valid), 1
        )
        mean_distance = jax.lax.stop_gradient(mean_distance)
        kernel_scale = jnp.maximum(mean_distance, 1e-3)
        feature_size = math.prod(x.shape[1:])
        feature_scale = jnp.maximum(
            mean_distance / math.sqrt(feature_size),
            1e-3,
        )
        dist_neg = dist_neg / kernel_scale
        dist_pos = dist_pos / kernel_scale
    else:
        feature_scale = jnp.asarray(1.0, dtype=x.dtype)

    if exclude_self:
        if x.shape[0] != yneg.shape[0]:
            raise ValueError(
                "Self-exclusion requires equal query and negative counts."
            )
        # Match the released implementation: this remains a valid affinity
        # entry but receives a large normalized-distance penalty.
        dist_neg = dist_neg + 100.0 * jnp.eye(x.shape[0], dtype=dist_neg.dtype)

    return _FieldInputs(
        dist_neg=dist_neg,
        dist_pos=dist_pos,
        valid_neg=valid_neg,
        valid_pos=valid_pos,
        disp_neg=disp_neg,
        disp_pos=disp_pos,
        feature_scale=feature_scale,
    )


def _field_at_temperature(
    inputs: _FieldInputs,
    *,
    temp: float,
    kernel_normalization: str,
) -> Array:
    """Apply the canonical joint positive/negative affinity at one temperature."""

    if temp <= 0:
        raise ValueError("temp must be positive.")
    if kernel_normalization not in {"y", "xy"}:
        raise ValueError("kernel_normalization must be either 'y' or 'xy'.")

    logits = -jnp.concatenate([inputs.dist_neg, inputs.dist_pos], axis=1) / temp
    valid = jnp.concatenate([inputs.valid_neg, inputs.valid_pos], axis=1)
    affinity = _masked_softmax(logits, valid, axis=1)
    if kernel_normalization == "xy":
        transpose_affinity = _masked_softmax(logits, valid, axis=0)
        affinity = jnp.sqrt(jnp.clip(affinity * transpose_affinity, min=1e-6))
        affinity = jnp.where(valid, affinity, 0.0)

    negative_count = inputs.dist_neg.shape[1]
    affinity_neg = affinity[:, :negative_count]
    affinity_pos = affinity[:, negative_count:]
    pos_coeff = affinity_pos * jnp.sum(affinity_neg, axis=-1, keepdims=True)
    neg_coeff = affinity_neg * jnp.sum(affinity_pos, axis=-1, keepdims=True)

    return jnp.einsum("bn,bn...->b...", pos_coeff, inputs.disp_pos) - jnp.einsum(
        "bn,bn...->b...", neg_coeff, inputs.disp_neg
    )


def _masked_softmax(logits: Array, valid: Array, *, axis: int) -> Array:
    """Softmax over valid entries, returning zero for fully masked slices."""

    any_valid = jnp.any(valid, axis=axis, keepdims=True)
    masked_logits = jnp.where(valid, logits, -jnp.inf)
    masked_logits = jnp.where(any_valid, masked_logits, 0.0)
    weights = jax.nn.softmax(masked_logits, axis=axis)
    return jnp.where(valid & any_valid, weights, 0.0)


def drifting_sample_loss(
    gen: Array,
    pos: Array,
    geometry: DriftGeometry,
    *,
    mask: Array | None = None,
    temp: float = 0.05,
    temps: tuple[float, ...] | None = None,
    normalize_distances: bool = False,
    kernel_normalization: str = "y",
    normalize_drift: bool = False,
    eps: float = 1e-8,
) -> Array:
    """Return per-sample stop-gradient drifting losses.

    The value is the squared geodesic gap to the retracted drift target
    ``update(gen, V)``. Because that target is stopped, gradients flow only
    through ``gen`` and point along the mean-shift drift direction. For
    Euclidean geometry this reduces to ``||V(gen)||^2``.
    """

    feature_size = math.prod(gen.shape[1:])
    if feature_size == 0:
        raise ValueError("Samples must have at least one feature.")
    if temps is not None and not temps:
        raise ValueError("temps must contain at least one temperature.")

    old_gen = jax.lax.stop_gradient(gen)
    inputs = _prepare_field_inputs(
        old_gen,
        pos,
        old_gen,
        geometry,
        mask=mask,
        normalize_distances=normalize_distances,
        exclude_self=True,
    )
    scaled_gen = gen / inputs.feature_scale
    old_scaled_gen = old_gen / inputs.feature_scale

    def normalize(field: Array) -> Array:
        drift_target = geometry.update(old_scaled_gen, field, 1.0)
        mean_sq_norm = (
            geometry.paired_sq_distance(old_scaled_gen, drift_target)
            / feature_size
        )
        if mask is None:
            mean_sq_norm = jnp.mean(mean_sq_norm)
        else:
            weight = mask.astype(mean_sq_norm.dtype)
            mean_sq_norm = (
                jnp.sum(mean_sq_norm * weight)
                / jnp.maximum(jnp.sum(weight), 1.0)
            )
        drift_scale = jnp.sqrt(jnp.maximum(mean_sq_norm, eps))
        return field / jax.lax.stop_gradient(drift_scale)

    drift = None
    for drift_temp in (temp,) if temps is None else temps:
        field = _field_at_temperature(
            inputs,
            temp=drift_temp,
            kernel_normalization=kernel_normalization,
        )
        field = field / inputs.feature_scale
        if normalize_drift:
            field = normalize(field)
        drift = field if drift is None else drift + field
    assert drift is not None
    target = jax.lax.stop_gradient(
        geometry.update(old_scaled_gen, drift, 1.0)
    )
    return geometry.paired_sq_distance(scaled_gen, target) / feature_size


def drifting_loss(
    model: eqx.Module,
    batch: dict[str, Array],
    mask: Array,
    key: Array,
    *,
    geometry: DriftGeometry,
    target: str = "x1",
    source: str | None = None,
    sampler: SourceSampler | None = None,
    temp: float = 0.05,
    temps: tuple[float, ...] | None = None,
    noise_scale: float = 1.0,
    normalize_distances: bool = False,
    kernel_normalization: str = "y",
    normalize_drift: bool = False,
) -> Array:
    """Mask-aware drifting loss for an Equinox generator.

    Source construction follows :func:`generate`: an empirical field, an
    analytic sampler, or standard Gaussian noise.
    """

    gen, pos = generate(
        model,
        batch,
        key,
        target=target,
        source=source,
        sampler=sampler,
        noise_scale=noise_scale,
    )
    per_sample = drifting_sample_loss(
        gen,
        pos,
        geometry,
        mask=mask,
        temp=temp,
        temps=temps,
        normalize_distances=normalize_distances,
        kernel_normalization=kernel_normalization,
        normalize_drift=normalize_drift,
    )
    weight = mask.astype(per_sample.dtype)
    return jnp.sum(per_sample * weight) / jnp.maximum(jnp.sum(weight), 1.0)


def trajectory_drifting_loss(
    model: eqx.Module,
    batch: dict[str, Array],
    mask: Array,
    key: Array,
    *,
    geometry: DriftGeometry,
    intermediate_weight: float = 0.25,
    target: str = "x1",
    source: str | None = None,
    sampler: SourceSampler | None = None,
    temp: float = 0.05,
    temps: tuple[float, ...] | None = None,
    noise_scale: float = 1.0,
    normalize_distances: bool = False,
    kernel_normalization: str = "y",
    normalize_drift: bool = False,
) -> Array:
    """Drifting loss on the final state plus light trajectory supervision.

    The final state retains unit weight. Earlier refinement states share
    ``intermediate_weight`` in total, so changing the number of inference
    steps does not silently increase the auxiliary objective's strength.
    """

    if intermediate_weight < 0.0:
        raise ValueError("intermediate_weight must be non-negative.")
    if not hasattr(model, "trajectory"):
        raise TypeError("trajectory_drifting_loss requires model.trajectory().")

    pos = batch[target].astype(jnp.float32)
    if source is not None:
        model_input = batch[source].astype(jnp.float32)
    elif sampler is not None:
        model_input = sampler(key, pos.shape[0], pos.shape[1:], pos.dtype)
    else:
        model_input = noise_scale * jr.normal(key, pos.shape, dtype=pos.dtype)

    stages = jax.vmap(model.trajectory)(model_input)
    losses = tuple(
        drifting_sample_loss(
            stage,
            pos,
            geometry,
            mask=mask,
            temp=temp,
            temps=temps,
            normalize_distances=normalize_distances,
            kernel_normalization=kernel_normalization,
            normalize_drift=normalize_drift,
        )
        for stage in stages
    )
    per_sample = losses[-1]
    if len(losses) > 1 and intermediate_weight > 0.0:
        per_sample = per_sample + intermediate_weight * (
            sum(losses[:-1]) / (len(losses) - 1)
        )
        per_sample = per_sample / (1.0 + intermediate_weight)
    weight = mask.astype(per_sample.dtype)
    return jnp.sum(per_sample * weight) / jnp.maximum(jnp.sum(weight), 1.0)


def componentwise_drifting_loss(
    model: eqx.Module,
    batch: dict[str, Array],
    mask: Array,
    key: Array,
    *,
    geometries: tuple[DriftGeometry, ...],
    component_sizes: tuple[int, ...],
    target: str = "x1",
    source: str | None = None,
    sampler: SourceSampler | None = None,
    temp: float = 0.05,
    temps: tuple[float, ...] | None = None,
    noise_scale: float = 1.0,
    normalize_distances: bool = False,
    kernel_normalization: str = "y",
    normalize_drift: bool = False,
) -> Array:
    """Average independently normalized Drifting losses over Hodge components.

    Unlike applying one block-diagonal metric to the concatenated signal, this
    gives each exact/coexact/harmonic component its own affinities, distance
    scale, and drift normalization. Components are weighted equally so a
    low-dimensional physical subspace cannot disappear inside the ambient
    feature count.
    """

    if not geometries or len(geometries) != len(component_sizes):
        raise ValueError("geometries and component_sizes must be equally non-empty.")
    if any(size <= 0 for size in component_sizes):
        raise ValueError("component_sizes must be positive.")

    gen, pos = generate(
        model,
        batch,
        key,
        target=target,
        source=source,
        sampler=sampler,
        noise_scale=noise_scale,
    )
    if gen.shape[-1] != sum(component_sizes):
        raise ValueError("component_sizes must span the final signal axis.")

    component_losses = []
    start = 0
    for size, geometry in zip(component_sizes, geometries, strict=True):
        stop = start + size
        component_losses.append(
            drifting_sample_loss(
                gen[..., start:stop],
                pos[..., start:stop],
                geometry,
                mask=mask,
                temp=temp,
                temps=temps,
                normalize_distances=normalize_distances,
                kernel_normalization=kernel_normalization,
                normalize_drift=normalize_drift,
            )
        )
        start = stop

    per_sample = sum(component_losses) / len(component_losses)
    weight = mask.astype(per_sample.dtype)
    return jnp.sum(per_sample * weight) / jnp.maximum(jnp.sum(weight), 1.0)

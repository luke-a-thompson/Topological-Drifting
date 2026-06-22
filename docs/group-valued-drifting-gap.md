# Group-valued drifting: features are not kept on the group

## TL;DR

`GroupValuedZeroCochainGeometry` has manifold-correct operations, but the
drifting pipeline never enforces that the node features stay on the group. The
drift **target** momentarily lands on the manifold; the variable actually being
drifted (the model output) does not. Today this is only self-consistent in the
unit test, where inputs are hand-built on the group and no optimization step is
taken.

## What is correct

Given group-valued inputs, the geometry stays on the manifold:

- `update(x, v, s) = x · exp(s·v)` — a proper retraction, so the target lands on G.
- `paired_sq_distance` / `distance` use `log(x⁻¹ y)` — the geodesic gap, correct on G.

## The gap

1. **No group-valued model.** `gen = jax.vmap(model)(x)` is a plain MLP emitting
   unconstrained ℝⁿ. There is no manifold output head (no `exp` of a Lie-algebra
   output, no 6D→SO(3) projection) and no projection step, so `gen` is generic
   ambient values, not group elements.

2. **Only the target touches the group.** In `drifting_sample_loss`, the
   stop-gradient target `stop_grad(g · exp(V))` is retracted onto G, but the
   optimized quantity (`gen`) lives in ambient space and the optimizer
   (Euclidean Adam on MLP weights) does nothing to keep it there.

3. **Ambient inputs break the group ops.** `SO3Group.inverse` (transpose) and
   `SO3Group.log` (`arccos((trace−1)/2)`) assume an orthogonal matrix. On a
   non-rotation the clip keeps values finite but the recovered "angle" is
   meaningless.

## Why the test passes anyway

`tests/test_group_geometry.py` builds `gen = group.exp(...)`, so its inputs are
valid group elements, and it only checks that the loss value and its (ambient)
gradient are finite. It never applies an update to `gen`, so it does not
demonstrate that drifting *keeps* features on the group.

## What "keeping it on the group" requires

- A manifold-valued model head: output a Lie-algebra element and `exp` it (or a
  6D rotation rep + Gram–Schmidt for SO(3)), or project the ambient output onto G.
- A retraction-based / Riemannian update so iterates stay on G. The geometry
  already provides `update` for exactly this — it is currently used only to build
  the target, not to constrain the model output.

The distance / smoothing / (future holonomy) layer is not the problem; the
missing piece is a manifold output parameterization plus a retraction.

"""Wasserstein evaluation helpers should stay small and explicit."""

from __future__ import annotations

import importlib.util

import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from cyreal.sources import ArraySource

from topological_drifting.train import evaluation


class TinyDataset:
    def __init__(self):
        self._arrays = {
            "x0": jnp.asarray([[0.0, 1.0], [2.0, 3.0]], dtype=jnp.float32),
            "x1": jnp.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=jnp.float32),
        }

    def __len__(self):
        return 2

    def make_source(self, ordering="shuffle"):
        return ArraySource(self._arrays, ordering=ordering)

    def as_array_dict(self):
        return self._arrays


class ShiftModel:
    def __call__(self, x):
        return x + 1.0


def test_endpoint_metric_drops_padded_rows(monkeypatch) -> None:
    captured = {}

    def fake_metric(pred, target, **_kwargs):
        captured["shapes"] = (np.asarray(pred).shape, np.asarray(target).shape)
        return {"w1": 0.0, "sqrt_w2": 0.0}

    monkeypatch.setattr(evaluation, "sinkhorn_wasserstein", fake_metric)

    batch = {"x0": jnp.zeros((4, 2)), "x1": jnp.ones((4, 2))}
    mask = jnp.asarray([True, True, False, False])
    evaluation.endpoint_wasserstein(ShiftModel(), batch, mask, jr.PRNGKey(0))

    assert captured["shapes"] == ((2, 2), (2, 2))


def test_endpoint_metric_applies_output_transform(monkeypatch) -> None:
    captured = {}

    def fake_metric(pred, target, **_kwargs):
        captured["pred"] = np.asarray(pred)
        captured["target"] = np.asarray(target)
        return {"w1": 0.0, "sqrt_w2": 0.0}

    monkeypatch.setattr(evaluation, "sinkhorn_wasserstein", fake_metric)

    batch = {"x0": jnp.zeros((1, 2)), "x1": jnp.ones((1, 2))}
    evaluation.endpoint_wasserstein(
        ShiftModel(),
        batch,
        jnp.asarray([True]),
        jr.PRNGKey(0),
        output_transform=lambda array: np.asarray(array) + 10.0,
    )

    assert np.allclose(captured["pred"], [[11.0, 11.0]])
    assert np.allclose(captured["target"], [[11.0, 11.0]])


def test_endpoint_evaluation_runs_over_loader(monkeypatch) -> None:
    calls = []

    def fake_metric(pred, target, **_kwargs):
        pred, target = np.asarray(pred), np.asarray(target)
        calls.append((pred, target))
        return {"w1": float(np.mean(np.abs(pred - target))), "sqrt_w2": 0.0}

    monkeypatch.setattr(evaluation, "sinkhorn_wasserstein", fake_metric)

    result = evaluation.evaluate_endpoint_wasserstein(
        ShiftModel(),
        TinyDataset(),
        key=jr.PRNGKey(0),
        n_samples=512,
        repeats=2,
    )

    assert result["repeats"] == 1
    assert result["n_samples"] == 2
    assert result["target_samples"] == 2
    assert len(calls) == 1
    assert calls[0][0].shape == (2, 2)
    assert result["w1_mean"] == 0.0
    assert result["w1_std"] == 0.0


def test_generation_evaluation_draws_sources_independently_of_target_size(
    monkeypatch,
) -> None:
    seen = []

    def sampler(_key, n_samples, sample_shape, dtype):
        seen.append((n_samples, sample_shape, dtype))
        return jnp.zeros((n_samples, *sample_shape), dtype=dtype)

    def fake_metric(pred, target, **_kwargs):
        assert np.asarray(pred).shape == (5, 2)
        assert np.asarray(target).shape == (2, 2)
        return {"w1": 1.0, "sqrt_w2": 2.0}

    monkeypatch.setattr(evaluation, "sinkhorn_wasserstein", fake_metric)

    result = evaluation.evaluate_endpoint_wasserstein(
        ShiftModel(),
        TinyDataset(),
        key=jr.PRNGKey(1),
        source=None,
        sampler=sampler,
        n_samples=5,
        repeats=3,
    )

    assert seen == [(5, (2,), jnp.float32)] * 3
    assert result["repeats"] == 3
    assert result["n_samples"] == 5
    assert result["target_samples"] == 2
    assert result["w1_mean"] == 1.0
    assert result["sqrt_w2_mean"] == 2.0


def test_analytic_target_is_resampled_each_repeat(monkeypatch) -> None:
    calls = []

    def sampler(_key, n_samples, sample_shape, dtype):
        return jnp.zeros((n_samples, *sample_shape), dtype=dtype)

    def fake_metric(pred, target, **_kwargs):
        calls.append((np.asarray(pred).shape, np.asarray(target).shape))
        return {"w1": 1.0, "sqrt_w2": 2.0}

    monkeypatch.setattr(evaluation, "sinkhorn_wasserstein", fake_metric)

    result = evaluation.evaluate_endpoint_wasserstein(
        ShiftModel(),
        TinyDataset(),
        key=jr.PRNGKey(1),
        source=None,
        sampler=sampler,
        n_samples=2,
        repeats=3,
        resample_target=True,
    )

    assert calls == [((2, 2), (2, 2))] * 3
    assert result["repeats"] == 3
    assert result["n_samples"] == 2
    assert result["target_samples"] == 2


def test_single_cell_phate_uses_paper_daywise_ranking_metric(monkeypatch) -> None:
    class SingleCellDataset:
        phate = np.asarray(
            [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]],
            dtype=np.float32,
        )
        true_times = np.asarray([0, 1, 2, 3, 4])

        def as_array_dict(self):
            return {
                "x0": jnp.zeros((1, 5), dtype=jnp.float32),
                "x1": jnp.zeros((1, 5), dtype=jnp.float32),
            }

        def inverse_transform(self, values):
            return values

    class MassModel:
        def __call__(self, _x):
            return jnp.asarray([4.0, 3.0, 2.0, 1.0, 0.0], dtype=jnp.float32)

    calls = []

    def fake_metric(pred, target, **_kwargs):
        calls.append((np.asarray(pred), np.asarray(target)))
        return {"w1": 0.5, "sqrt_w2": 0.25}

    monkeypatch.setattr(evaluation, "sinkhorn_wasserstein", fake_metric)

    result = evaluation.evaluate_single_cell_phate_wasserstein(
        MassModel(),
        SingleCellDataset(),
    )

    assert result == {
        **{f"W1_{day}": 0.5 for day in range(5)},
        **{f"W2_{day}": 0.25 for day in range(5)},
    }
    assert len(calls) == 5
    assert np.array_equal(calls[0][0], SingleCellDataset.phate[[4]])
    assert np.array_equal(calls[0][1], SingleCellDataset.phate[[0]])


def test_sinkhorn_wasserstein_smoke_when_geomloss_is_installed() -> None:
    if importlib.util.find_spec("geomloss") is None:
        pytest.skip("geomloss is not installed")
    if importlib.util.find_spec("torch") is None:
        pytest.skip("torch is not installed")

    metric = evaluation.sinkhorn_wasserstein(
        np.asarray([[0.0], [1.0]], dtype=np.float32),
        np.asarray([[0.0], [2.0]], dtype=np.float32),
    )
    assert set(metric) == {"w1", "sqrt_w2"}
    assert np.isfinite(metric["w1"])
    assert np.isfinite(metric["sqrt_w2"])

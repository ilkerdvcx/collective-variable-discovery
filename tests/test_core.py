from pathlib import Path

import numpy as np
import pytest

from cvdiscovery import data, kinetics
from cvdiscovery.optimize import optimize
from cvdiscovery.spectral import Settings, evaluate


def test_named_coefficients():
    np.testing.assert_allclose(
        data.project({"b": [1, 2], "a": [0, 1]}, {"a": 0.2, "b": 0.8}), [0.8, 1.8]
    )
    with pytest.raises(ValueError):
        data.project({"a": [1]}, {"b": 1})


def test_state_visits():
    visits = kinetics.persistence([1, 1, 0, 0, 1, 1, 0, 0, 1, -1])
    assert kinetics.count_path(visits, [1, 0, 1]) == 2
    assert len(kinetics.commitment(visits, 2)) == 4
    assert kinetics.landscape([0.49, 0.02, 0.49]) == (2, [1])


def test_masked_energy():
    p, _edges = data.free_energy([[0], [1]], 3, [1, 3])
    assert p.mask[1]
    assert p[0] - p[2] == pytest.approx(np.log(3))


def test_restart_order(tmp_path: Path):
    for i in [10, 8]:
        (tmp_path / f"mmvt.restart{i}.dcd").write_bytes(b"dummy")
    with pytest.raises(ValueError):
        data.restart_files(tmp_path)
    middle = tmp_path / "mmvt.restart9.dcd"
    middle.touch()
    with pytest.raises(ValueError):
        data.restart_files(tmp_path)
    middle.write_bytes(b"dummy")
    assert data.restart_files(tmp_path)[1] == middle


def test_analytic_two_bin():
    result = evaluate([[0], [1], [1], [0]], [0], Settings(2, 1))
    np.testing.assert_allclose(result.generator, [[0.75, -0.75], [-0.75, 0.75]])
    assert result.gap == pytest.approx(1 - np.exp(-1.5))


@pytest.mark.parametrize("bias", [None, [0, 1]])
def test_stationarity(bias):
    x = np.random.default_rng(2).uniform(size=(500, 2))
    v = np.array([3.0, 0.5])
    result = evaluate(x, v, Settings(6), weights=np.linspace(1, 2, len(x)), bias=bias)
    np.testing.assert_array_equal(v, [3, 0.5])
    np.testing.assert_allclose(result.generator.sum(axis=0), 0, atol=1e-13)
    flux = result.generator * result.probability
    np.testing.assert_allclose(flux, flux.T, atol=1e-13)
    np.testing.assert_allclose(result.generator @ result.probability, 0, atol=1e-13)


@pytest.mark.parametrize(
    "x,w",
    [
        ([[1], [1]], None),
        ([[0], [1]], [0, 0]),
        ([[0], [1]], [-1, 2]),
        ([[0], [np.nan]], None),
    ],
)
def test_reject_invalid(x, w):
    with pytest.raises(ValueError):
        evaluate(x, [1], Settings(2, 1), weights=w)


@pytest.mark.parametrize("calibrate", [True, False])
def test_repeat_search(calibrate):
    x = np.random.default_rng(3).uniform(size=(200, 2))
    a, b = [
        optimize(x, Settings(4), seed=4, replicas=1, hops=3, calibrate=calibrate)
        for _ in range(2)
    ]
    np.testing.assert_array_equal(a.coefficients, b.coefficients)
    assert a.gap == b.gap
    assert (a.temperature > 0) == calibrate
    assert a.gap == pytest.approx(
        evaluate(x, a.coefficients / a.coefficients[0], Settings(4)).gap
    )


def test_synthetic_legacy_gap():
    rng = np.random.default_rng(0)
    x = rng.uniform(size=(500, 2))
    weights = rng.uniform(0.1, 1, len(x))
    gap = evaluate(x, [1, 0.12], weights=weights, bias=[0, 1]).gap
    assert gap == pytest.approx(0.006582644740585675, abs=1e-12)

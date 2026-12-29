import numpy as np
import pytest

from cvdiscovery.kinetics import commitment, persistence
from cvdiscovery.optimize import optimize, scan_angles
from cvdiscovery.spectral import EmptyBinError, Settings, evaluate
from cvdiscovery.toy import MEAN, trajectory


def test_default_search_survives_sparse_trials():
    x = trajectory()
    result = optimize(x, seed=17)
    assert result.rejected > 0
    assert result.gap == pytest.approx(
        evaluate(x, result.coefficients / result.coefficients[0]).gap
    )


def test_grid_direction_near_population_axis():
    x = trajectory()
    result = scan_angles(x)
    v = result.coefficients
    cosine = abs(v @ MEAN) / (np.linalg.norm(v) * np.linalg.norm(MEAN))
    assert cosine > np.cos(np.deg2rad(3))
    assert 0 < result.rejected < 180
    assert result.gap > evaluate(x, [1, 0]).gap


def test_units_and_bias():
    x = trajectory(frames=4000)
    factors = np.array([1000.0, 1.0])

    def search(scale):
        return scan_angles(
            x * scale, Settings(8), standardize=True, bias=[0.1, 1.0] / scale
        )

    a, b = search(np.ones(2)), search(factors)
    assert a.gap == pytest.approx(b.gap)
    raw = b.coefficients * factors
    np.testing.assert_allclose(raw / raw[0], a.coefficients / a.coefficients[0])


@pytest.mark.parametrize(
    "method",
    [scan_angles, lambda x, **kw: optimize(x, seed=17, hops=1, replicas=1, **kw)],
)
def test_reject_invalid_search(method):
    x = np.ones((10, 2))
    with pytest.raises(EmptyBinError, match="No valid"):
        method(x)
    with pytest.raises(ValueError, match="constant"):
        method(x, standardize=True)
    with pytest.raises(ValueError, match="weights"):
        method(x, weights=[-1] * 10)


def test_bridge_only_on_request():
    visits = persistence([0] * 4 + [1] + [0] * 4)
    assert commitment(visits, 5).size == 0
    np.testing.assert_array_equal(commitment(visits, 5, max_gap=1), [[0, 8]])
    assert commitment([[0, 4], [1, 2], [0, 4]], 5, max_gap=1).size == 0

import numpy as np
import pytest

from cvdiscovery.toy import projected_mass, trajectory


def test_repeatable_frames():
    np.testing.assert_array_equal(trajectory(7, 100), trajectory(7, 100))
    with pytest.raises(ValueError):
        trajectory(switch=-0.1)


def test_exact_orthogonal_projection():
    from scipy.special import ndtr

    edges = np.array([-np.inf, 0, 0.54, np.inf])
    expected = [0.5, ndtr(1) - 0.5, 1 - ndtr(1)]
    np.testing.assert_allclose(projected_mass(edges, -1 / 0.65), expected)


def test_sample_matches_mixture():
    x = trajectory(switch=0.5)
    edges = np.linspace(-4, 4, 21)
    q = x @ [1, 0.65] / np.hypot(1, 0.65)
    counts, _ = np.histogram(q, edges)
    np.testing.assert_allclose(
        counts / counts.sum(), projected_mass(edges, 0.65), atol=0.006
    )

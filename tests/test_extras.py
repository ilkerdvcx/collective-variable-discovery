import numpy as np
import pytest

from cvdiscovery.descriptors import geometry, information_distance


def test_geometry():
    md = pytest.importorskip("mdtraj")
    topology = md.Topology()
    residue = topology.add_residue("X", topology.add_chain())
    for _ in range(3):
        topology.add_atom("C", md.element.carbon, residue)
    traj = md.Trajectory(np.array([[[1, 0, 0], [0, 0, 0], [0, 2, 0]]]), topology)
    np.testing.assert_allclose(geometry(traj, [1], [2]), 2)
    np.testing.assert_allclose(geometry(traj, [0], [1], [2]), np.pi / 2)
    with pytest.raises(ValueError):
        geometry(traj, [1], [1], [2])


def test_kernel_symmetry():
    pytest.importorskip("sklearn")
    x = np.linspace(0, 1, 30)
    y = x**2
    first = information_distance(x, y, bins=12, bandwidth=0.1)
    assert 0 <= first <= 1
    assert first == pytest.approx(information_distance(y, x, bins=12, bandwidth=0.1))


def test_profile():
    pytest.importorskip("matplotlib")
    from cvdiscovery.plot import profile
    from cvdiscovery.spectral import Settings, evaluate

    fig = profile(evaluate([[0], [1], [1]], [1], Settings(2, 1)))
    np.testing.assert_allclose(
        fig.axes[0].lines[0].get_ydata(), -np.log([1 / 3, 2 / 3])
    )

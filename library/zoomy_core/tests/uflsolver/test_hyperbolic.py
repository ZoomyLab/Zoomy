"""`HyperbolicUFLSolver` on SME(1) in two horizontal dimensions between walls: a lake at rest
stays at rest, a hump of water keeps its mass.  Needs ufl, gmsh and the dolfinx host."""
import numpy as np
import pytest

from zoomy_core.model.boundary_conditions import BoundaryConditions, Wall
from zoomy_core.model.models.closures import Newtonian, StressFree
from zoomy_core.model.models.sme import SME
from zoomy_core.numerics import NumericalSystemModel
from zoomy_core.systemmodel import SystemModel

pytestmark = [pytest.mark.solver, pytest.mark.small]


@pytest.fixture(scope="module")
def nsm():
    return NumericalSystemModel.from_system_model(SystemModel.from_model(SME(
        level=1, dimension=3, closures=[Newtonian(), StressFree()],
        boundary_conditions=BoundaryConditions([Wall(tag="wall")]))))


def _march(host, nsm, amplitude):
    """Run from a hump of height `amplitude` on depth 1; `(Q0, Q, names, volumes)`."""
    from zoomy_core.uflsolver import HyperbolicUFLSolver

    names = [str(s) for s in nsm.state]
    n = host.n_owned
    xy = host.geometry()["centroids"][:n]
    Q0 = np.zeros((n, len(names)))
    Q0[:, names.index("h")] = 1.0 + amplitude * np.exp(-(xy ** 2).sum(axis=1) / 0.1)
    Q = HyperbolicUFLSolver(host, nsm, time_end=0.05, cfl=0.45).run(Q0)[:n]
    return Q0, Q, names, host.geometry()["volume"][:n]


def test_lake_at_rest(square_host, nsm):
    Q0, Q, _, _ = _march(square_host, nsm, 0.0)
    np.testing.assert_allclose(Q, Q0, atol=1e-12)


def test_walls_keep_the_mass(square_host, nsm):
    Q0, Q, names, vol = _march(square_host, nsm, 0.2)
    h = names.index("h")
    assert Q[:, h].max() < Q0[:, h].max() - 0.01          # the hump spread
    assert (Q[:, h] * vol).sum() == pytest.approx((Q0[:, h] * vol).sum(), rel=1e-12)

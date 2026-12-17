"""The UFL lowering of the wave-speed kernel and of the boundary kernels agrees with the NumPy
runtime of the same model.  Needs `ufl` (not a core dependency): skipped without it."""
import numpy as np
import pytest

from zoomy_core.fvm import userfunctions as UF
from zoomy_core.model.boundary_conditions import BoundaryConditions, Wall
from zoomy_core.model.models.closures import Newtonian, StressFree
from zoomy_core.model.models.sme import SME
from zoomy_core.numerics import NumericalSystemModel
from zoomy_core.systemmodel import SystemModel
from zoomy_core.transformation.to_numpy import NumpyRuntimeModel

ufl = pytest.importorskip("ufl")

from zoomy_core.transformation.to_ufl import UFLRuntimeModel, _ufl_gelfand_bound  # noqa: E402

pytestmark = [pytest.mark.solver, pytest.mark.small]


def _value(expr):
    """A UFL expression of literals, evaluated."""
    if not expr.ufl_shape:
        return float(expr(()))
    return np.array([float(expr[i](())) for i in range(expr.ufl_shape[0])])


def test_gelfand_bound_matches_numpy():
    # 2x2, two squarings: evaluating a UFL expression walks it as a tree
    A = np.random.default_rng(1).normal(size=(2, 2))
    args = [float(v) for v in A.ravel()]
    got = _value(_ufl_gelfand_bound(2, 1e-3, *[ufl.as_ufl(v) for v in args]))
    assert got == pytest.approx(float(UF.gelfand_bound(2, 1e-3, *args)), rel=1e-12)


def test_wall_ghost_state_matches_numpy():
    sm = SystemModel.from_model(SME(
        level=1, dimension=3, closures=[Newtonian(), StressFree()],
        boundary_conditions=BoundaryConditions([Wall(tag="wall")])))
    nsm = NumericalSystemModel.from_system_model(sm)
    np_rt, ufl_rt = NumpyRuntimeModel.from_system_model(nsm), UFLRuntimeModel.from_nsm(nsm)
    n, m = len(nsm.state), max(len(nsm.aux_state), 1)
    rng = np.random.default_rng(2)
    Q, A = rng.uniform(0.5, 1.5, n), rng.uniform(0.0, 1.0, m)
    normal, x = np.array([0.6, 0.8]), np.array([0.1, 0.2, 0.0])
    p = [float(v) for v in np_rt.parameters]
    want = np.asarray(np_rt.boundary_ghost_state(
        np.array([0]), 0.0, x[:, None], np.array([0.1]), Q[:, None], A[:, None], p,
        normal[:, None]), float).ravel()
    vec = lambda a: ufl.as_vector([float(v) for v in a])  # noqa: E731
    got = ufl_rt.boundary_ghost_state(0, ufl.as_ufl(0.0), vec(x), ufl.as_ufl(0.1), vec(Q),
                                      vec(A), p, vec(normal))
    got = _value(got if len(got.ufl_shape) == 1 else ufl.as_vector(
        [got[i, 0] for i in range(got.ufl_shape[0])]))
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)

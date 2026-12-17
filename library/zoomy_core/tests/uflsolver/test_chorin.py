"""`ChorinUFLSolver` on VAM(1): a water hump in an open square, a few steps.  The pressure
solves converge and the mass stays.  Needs ufl, gmsh and the dolfinx host."""
import numpy as np
import pytest
import sympy as sp

from zoomy_core.model import initial_conditions as IC
from zoomy_core.model.boundary_conditions import Extrapolation
from zoomy_core.model.models import VAM
from zoomy_core.model.models.closures import Newtonian, StressFree
from zoomy_core.symsolver.strategies.chorin import predictor_nsm
from zoomy_core.systemmodel import SystemModel

pytestmark = [pytest.mark.solver, pytest.mark.small]


def test_vam_hump(square_host):
    from zoomy_core.uflsolver import ChorinUFLSolver

    model = VAM(level=1, dimension=3, boundary_conditions=[Extrapolation(tag="wall")],
                closures=[Newtonian(), StressFree()])
    sm = SystemModel.from_model(model)
    sm.initial_conditions = IC.Constant(constants=lambda n: np.zeros(n))
    sm.aux_initial_conditions = IC.Constant(constants=lambda n: np.zeros(n))
    split = model.chorin_split(sp.Symbol("dt", positive=True), system_model=sm)
    pred = predictor_nsm(split.SM_pred, split.SM_press, split.SM_corr)

    host, names = square_host, [str(s) for s in pred.state]
    n, h = host.n_owned, names.index("h")
    xy, vol = host.geometry()["centroids"][:n], host.geometry()["volume"][:n]
    Q0 = np.zeros((n, len(names)))
    Q0[:, h] = 0.5 + 0.05 * np.exp(-(xy ** 2).sum(axis=1) / 0.1)
    solver = ChorinUFLSolver(host, pred, split.SM_press, split.SM_corr, time_end=3e-3, dt=1e-3)
    Q = solver.run(Q0)[:n]

    assert solver.n_steps == 3 and len(solver.pressure_iterations) == 3
    assert np.abs(Q - Q0).max() > 1e-4                     # it moved
    assert (Q[:, h] * vol).sum() == pytest.approx((Q0[:, h] * vol).sum(), rel=1e-6)

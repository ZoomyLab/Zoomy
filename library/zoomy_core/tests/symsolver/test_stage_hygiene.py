"""A dam break onto a dry or nearly dry bed: h >= 0 and no collapse of the step (SSP-RK2, MOOD).

`dt` bounds the speeds `q/h` of the states it is chosen for.  The model's thin-water hygiene
(`update_variables`: no momentum below `wet_dry_eps`) therefore holds for every state a Riemann
problem sees, not only at the end of the step:

* every RK stage: a thin cell that gained momentum in the first stage was drained by the second,
  even at first order, MOOD's last resort (film 1e-6 m, order 2: h_min -5.7e-3 m);
* every order-2 face state: depth and momentum are limited separately, and a trace with the
  cell's momentum over a vanishing depth collapsed the step of the faces rule.

And no cell is exempt from the Riemann dissipation (order 1, dry bed: h_min -7.4e-4 m with
MalpassetSWE's former wave-speed gate below `wet_dry_eps`).
"""
import numpy as np
import pytest

import zoomy_core.model.boundary_conditions as BC
import zoomy_core.model.initial_conditions as IC
from zoomy_core.mesh import LSQMesh
from zoomy_core.model.models.malpasset import MalpassetSWE
from zoomy_core.numerics import Limiter, NumericalSystemModel, ReconstructionSpec
from zoomy_core.symsolver.discretization.time import CflWaveSpeed
from zoomy_core.symsolver.numpy_backend import SymbolicHyperbolicSolverNumpy
from zoomy_core.symsolver.numpy_backend import runtime as R
from zoomy_core.systemmodel.system_model import SystemModel


@pytest.mark.parametrize("film", [0.0, 1e-6, 5e-3])
@pytest.mark.parametrize("wave_speed", list(CflWaveSpeed))
@pytest.mark.parametrize("order", [1, 2])
def test_dam_break_on_thin_film(order, wave_speed, film, monkeypatch):
    size, depth = 3000.0, 50.0
    sm = SystemModel.from_model(MalpassetSWE(boundary_conditions=BC.BoundaryConditions(
        [BC.Extrapolation(tag=t) for t in ("left", "right", "bottom", "top")])))

    def ic(x):
        b = 0.1 * depth * (np.sin(9 * x[0] / size) * np.cos(7 * x[1] / size) + 1)
        return np.array([b, depth - b if x[0] < 0.4 * size else film, 0.0, 0.0])
    sm.initial_conditions = IC.UserFunction(function=ic)
    nsm = NumericalSystemModel.from_system_model(
        sm, reconstruction=ReconstructionSpec(order=order, limiter=Limiter.minmod))

    steps, h, build = [], [], R.runtime

    def runtime(*args, **kw):
        module = build(*args, **kw)
        reduce_min = module["reduce_min"]

        def spy(x):
            steps.append(float(reduce_min(x)))
            assert steps[-1] > 1e-2, "the step collapses"      # sqrt(g h): 1.7 s
            return steps[-1]
        module["reduce_min"] = spy
        return module
    monkeypatch.setattr(R, "runtime", runtime)
    solver = SymbolicHyperbolicSolverNumpy(
        time_end=50.0, cfl=0.4, time_order=2, dt_write=2.5, cfl_wave_speed=wave_speed,
        on_write=lambda t, Q, *_: h.append(np.min(np.asarray(Q)[1])))
    solver.run(*solver.setup(LSQMesh.create_2d(domain=(0, size, 0, size), nx=16, ny=16), nsm))
    assert steps and len(h) > 10
    assert min(h) >= 0.0

"""JAX Chorin, VAM(1) in 2-D over a bump: `LinearSolver.screened` (flexible GMRES with the
multigrid on the pressure modes) gives the dense LU's solution, on triangles as on a box."""
import numpy as np
import pytest

import zoomy_core.model.boundary_conditions as BC
import zoomy_core.model.initial_conditions as IC
from zoomy_core.mesh import LSQMesh, ensure_lsq_mesh
from zoomy_core.mesh.base_mesh import BaseMesh
from zoomy_core.model.models.closures import Newtonian, StressFree
from zoomy_core.model.models.vam import VAM
from zoomy_core.symsolver.settings import LinearSolver
from zoomy_core.symsolver.strategies.chorin import predictor_nsm
from zoomy_core.systemmodel.system_model import _DT_SYMBOL, SystemModel

pytestmark = [pytest.mark.small, pytest.mark.jax]
NX, NY, LX, LY = 48, 12, 3.0, 0.6


def _triangles(nsm):
    """The box grid's quads cut in two (alternating), the inner vertices moved by up to 10 %."""
    xs, ys = np.linspace(0, LX, NX + 1), np.linspace(0, LY, NY + 1)
    X = np.array(np.meshgrid(xs, ys, indexing="ij")).reshape(2, -1)
    inner = (X[0] > 0) & (X[0] < LX) & (X[1] > 0) & (X[1] < LY)
    X = X + 0.1 * LX / NX * np.random.default_rng(0).uniform(-1, 1, X.shape) * inner
    v = lambda i, k: i * (NY + 1) + k                                # noqa: E731
    i, k = (a.ravel() for a in np.meshgrid(np.arange(NX), np.arange(NY), indexing="ij"))
    a, b, c, d = v(i, k), v(i + 1, k), v(i + 1, k + 1), v(i, k + 1)
    odd = (i + k) % 2 == 1
    cells = np.concatenate([np.where(odd, [a, b, c], [a, b, d]),
                            np.where(odd, [a, c, d], [b, c, d])], axis=1)
    tags = {(v(n, k), v(n, k + 1)): t for k in range(NY) for n, t in ((0, 0), (NX, 1))}
    tags.update({(v(i, n), v(i + 1, n)): t for i in range(NX) for n, t in ((0, 2), (NY, 3))})
    return ensure_lsq_mesh(BaseMesh.from_arrays(
        X, cells, "triangle", face_tags=tags,
        tag_names={0: "left", 1: "right", 2: "bottom", 3: "top"}), nsm)


def _run(solver, mesh):
    """The state after five steps."""
    from zoomy_jax.symsolver.solver import SymbolicChorinSolverJax
    bcs = ([BC.Dirichlet("left", on=f, value=0.0) for f in ("q_x_0", "q_x_1", "r_0", "r_1")]
           + [BC.Dirichlet("right", on=f"P_{i}", value=0.0) for i in range(2)]
           + [BC.Extrapolation(tag=t) for t in ("bottom", "top")])
    model = VAM(level=1, dimension=3, boundary_conditions=bcs,
                closures=[Newtonian(), StressFree()])
    sm = SystemModel.from_model(model)
    sm.initial_conditions = IC.Constant(constants=lambda n: np.zeros(n))
    sm.aux_initial_conditions = IC.Constant(constants=lambda n: np.zeros(n))
    r = model.chorin_split(_DT_SYMBOL, system_model=sm)
    pred = predictor_nsm(r.SM_pred, r.SM_press, r.SM_corr)
    grid = (_triangles(pred) if mesh == "triangles" else
            LSQMesh.create_2d(domain=(0, LX, 0, LY), nx=NX, ny=NY))
    dt = 2e-3
    s = SymbolicChorinSolverJax(time_end=5 * dt * (1 - 1e-9), dt=dt, mood=False,
                                cfl_check_every=0, pressure_linear_solver=solver,
                                pressure_tol=1e-11)
    Q, A = s.setup(grid, pred, r.SM_press, r.SM_corr)
    names = [str(v) for v in s.nsm.state]
    x, y = np.asarray(s.mesh_np.cell_centers)[:2, :Q.shape[1]]
    Q = np.asarray(Q).copy()
    b = 0.1 * np.exp(-((x - 1.5) ** 2 + (y - 0.3) ** 2) / 0.08)
    Q[names.index("b")] = b
    Q[names.index("h")] = 0.34 + 0.05 * np.exp(-(x - 0.9) ** 2 / 0.05) - b
    _, Q, _ = s.run(Q, s.initial_aux(Q, A))
    return names, np.asarray(Q)


@pytest.mark.parametrize("mesh", ["triangles", "box"])
def test_screened_equals_dense(mesh):
    names, ref = _run(LinearSolver.dense, mesh)
    _, Q = _run(LinearSolver.screened, mesh)
    rows = [n for n, s in enumerate(names) if s.startswith("P_")]
    assert np.abs(ref[rows]).max() > 1e-2            # the pressure acts
    for q, r in zip(Q, ref):
        assert np.abs(q - r).max() <= 1e-8 * max(np.abs(ref).max(), np.abs(r).max())

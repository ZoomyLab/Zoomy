"""Solvers written once in UFL: every stage of a step (hyperbolic predictor, pressure solve,
correction, aux refresh) is a UFL form or a pointwise UFL kernel of the model's lowered
operators, on DG0 (finite-volume) fields.  A platform (dolfinx, Firedrake) supplies only a
`UFLHost`: its mesh, spaces, assembly and interpolation.

    host = DolfinxHost("mesh.msh")                   # or FiredrakeHost
    solver = ChorinUFLSolver(host, pred, press, corr, time_end=1.0, dt=1e-3)
    solver.run(initial_state)

The stage structure follows `zoomy_core.symsolver.strategies.chorin.ChorinTemplate`; the
derivative aux is a one-ring least-squares fit written as facet forms
(`zoomy_core.uflsolver.derivatives`).
"""
from zoomy_core.uflsolver.host import UFLHost  # noqa: F401
from zoomy_core.uflsolver.system import UFLSystem  # noqa: F401
from zoomy_core.uflsolver.solvers import ChorinUFLSolver, HyperbolicUFLSolver  # noqa: F401

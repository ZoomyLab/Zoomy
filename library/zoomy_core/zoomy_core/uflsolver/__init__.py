"""Solvers written in UFL on DG0 (finite-volume) fields.  A platform (dolfinx, Firedrake) supplies
only a `UFLHost`: its mesh, spaces, assembly and interpolation.

    host = DolfinxHost("mesh.msh")                   # or FiredrakeHost
    solver = HyperbolicUFLSolver(host, nsm, time_end=1.0)
    solver.run(initial_state)

The derivative aux is a one-ring least-squares fit written as facet forms
(`zoomy_core.uflsolver.derivatives`).
"""
from zoomy_core.uflsolver.host import UFLHost  # noqa: F401
from zoomy_core.uflsolver.system import UFLSystem  # noqa: F401
from zoomy_core.uflsolver.solvers import HyperbolicUFLSolver  # noqa: F401

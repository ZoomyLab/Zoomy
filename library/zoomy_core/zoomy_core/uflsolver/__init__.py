"""Solvers written in UFL on DG0 (finite-volume) fields.  A platform (dolfinx, Firedrake) supplies
only a `UFLHost`: its mesh, spaces, assembly and interpolation.  The derivative aux is a one-ring
least-squares fit written as facet forms (`zoomy_core.uflsolver.derivatives`).
"""
from zoomy_core.uflsolver.host import UFLHost  # noqa: F401

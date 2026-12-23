"""The screened-Poisson form of a pressure split's elliptic block, for a preconditioner.

On a flat bed at constant depth `h` the block is `h S (-lap) + C / h` with constant matrices `S`,
`C` over the pressure modes (times a common constant, `dt / rho`), so with `S^-1 C = T L T^-1`

    block^-1 = T (-lap + L / h^2)^-1 T^-1 S^-1 / h :

one scalar screened Poisson problem per pressure mode.  VAM(1): L = (2.505, 57.495), i.e. the
pressure decays over 0.63 h.  The variable depth enters as `h(x)`; the slope terms are left to the
Krylov iteration.
"""
from typing import NamedTuple

import numpy as np
import sympy as sp


class Screening(NamedTuple):
    """`depth`: the state row of `h`; `T`, `TiSi` = `T^-1 S^-1` and `lam` (the diagonal of `L`),
    unknowns ordered as `press.equation_to_state_index`; `dirichlet`, `periodic`: the boundary
    tags where the pressure is prescribed / periodic."""
    depth: int
    T: np.ndarray
    TiSi: np.ndarray
    lam: np.ndarray
    dirichlet: frozenset
    periodic: frozenset


def screening(press):
    """The `Screening` of the pressure system `press` (`SM_press` of a Chorin split).

    Raises `NotImplementedError` where the block has no such form: no depth role, anisotropic or
    mixed second derivatives, another power of `h`, complex or non-positive `L`.
    """
    from zoomy_core.model.boundary_conditions import Dirichlet, Periodic
    from zoomy_core.model.splitter import build_pressure_linear_operator
    op = build_pressure_linear_operator(press)
    state = list(press.state)
    names = [str(s) for s in state]
    depth = getattr(getattr(press, "roles", None), "depth", None)
    depth = names.index("h") if depth is None else int(depth)
    h = state[depth]
    zero = {s: sp.S.Zero for s in [*state, *press.aux_state] if s != h}
    zero.update({s: sp.S.One / h for s in zero if str(s) == "hinv"})

    def flat(rows, power):
        """`rows * h^power` on the flat state, as numbers (the parameters and dt at 1)."""
        M = sp.Matrix(rows).applyfunc(
            lambda e: sp.simplify(sp.sympify(e).xreplace(zero) * h ** power))
        if h in M.free_symbols:
            raise NotImplementedError(f"screened: the pressure block {M} is not ~ h^{-power}")
        return np.array(M.subs({s: 1 for s in M.free_symbols}), dtype=float)

    axes = sorted({a for key in op.second_derivative for a in key})
    if any(a != b and np.any(flat(m, -1)) for (a, b), m in op.second_derivative.items()):
        raise NotImplementedError("screened: mixed second pressure derivatives")
    S = [-flat(op.second_derivative[(a, a)], -1) for a in axes]
    if not S or any(not np.allclose(s, S[0]) for s in S):
        raise NotImplementedError("screened: anisotropic second pressure derivatives")
    Si = np.linalg.inv(S[0])
    lam, T = np.linalg.eig(Si @ flat(op.A0, 1))
    if np.abs(lam.imag).max() > 1e-9 * np.abs(lam).max() or lam.real.min() <= 0:
        raise NotImplementedError(f"screened: the modes' screening {lam} is not real positive")
    lam, T = lam.real, T.real
    order = np.argsort(lam)
    lam, T = lam[order], T[:, order]
    rows = [int(i) for i in press.equation_to_state_index]
    modes = {str(p) for p in op.P_modes}
    bcs = getattr(getattr(press, "_bc_source", None), "boundary_conditions_list", None) or []

    def prescribed(b):
        """Whether the BC `b` (per field or resolved per slot) prescribes a pressure."""
        slots = getattr(b, "_slot_bc", None)
        if slots is not None:
            return any(isinstance(slots.get(i), Dirichlet) for i in rows)
        o = b.on
        o = {str(v) for v in (o if isinstance(o, (list, tuple, set)) else (o,))}
        return isinstance(b, Dirichlet) and bool(o & modes)
    return Screening(depth, T, np.linalg.inv(T) @ Si, lam,
                     frozenset(b.tag for b in bcs if prescribed(b)),
                     frozenset(b.tag for b in bcs if isinstance(b, Periodic)))


def cross_weight(corner, edge):
    """`g / c` of the nine-point `-lap = c (d_x + d_y) - g d_x d_y` (`d` the second differences,
    `c` their mean weight) whose corner / edge entries sum to `corner` / `edge`: the LSQ second
    derivatives average neighbouring rows (g = 0.4 c on square cells; 0: five points).
    """
    r = corner / edge
    return r / (1 + 2 * r)


def side_tags(mesh, dim):
    """The boundary tags on the sides x-lo, x-hi, y-lo, ... of a box mesh, by outward normal."""
    names = list(mesh.boundary_conditions_sorted_names)
    nums = np.asarray(mesh.boundary_face_function_numbers, dtype=int)
    faces = np.asarray(mesh.boundary_face_face_indices, dtype=int)[:len(nums)]
    normals = np.asarray(mesh.face_normals)[:dim, faces]
    return [{str(names[nums[i]]) for i in np.flatnonzero(np.isclose(normals[ax], s))}
            for ax in range(dim) for s in (-1, 1)]

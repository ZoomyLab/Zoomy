"""The UFL solver of hyperbolic systems.

`HyperbolicUFLSolver` is the first-order finite-volume method of lines of
`zoomy_core.symsolver.discretization.residual` on DG0 fields: per face the Riemann kernel
`numerical_face_sides` gives each side's contribution, the boundary condition's face value is
the outer state of a boundary face's Riemann problem, and the sources are evaluated pointwise
at the cell value.  The face terms are one UFL form:

    R(v) = int_dS ( W_-(Q+, Q-) . v+  +  W_+(Q+, Q-) . v- )  +  sum_tags int_ds W_-(Q, Q_bc) . v
    dQ/dt = -R / |K| + S(Q)
"""
import numpy as np
import ufl

from zoomy_core.symsolver.discretization.time import LANDING_TOL, SSP_RK
from zoomy_core.uflsolver.host import global_extreme, owned
from zoomy_core.uflsolver.system import UFLSystem

_FACET = {"quadrature_degree": 1}     # facet midpoint; the integrands are facet-constant


def _side(W, k, n):
    """Row `k` of a `(2, n)` face kernel result as a UFL vector."""
    if len(W.ufl_shape) == 3:
        return ufl.as_vector([W[k, i, 0] for i in range(n)])
    return ufl.as_vector([W[k, i] for i in range(n)])


class HyperbolicUFLSolver:
    """Explicit SSP-RK march of one system on DG0 fields of a `UFLHost`.

    Args:
        host: the platform.
        nsm: the `NumericalSystemModel` (reconstruction order 1).
        time_end: end time.
        cfl: Courant number of the adaptive step (ignored with `dt`).
        dt: a constant step instead of the CFL step.
        time_order: SSP-RK order of the step.
    """

    def __init__(self, host, nsm, *, time_end, cfl=0.9, dt=None, time_order=1):
        order = int(getattr(getattr(nsm, "reconstruction", None), "order", 1))
        if order != 1:
            raise NotImplementedError(f"reconstruction order {order}: the UFL solvers are "
                                      "first order in space (DG0)")
        self.host = host
        self.time_end, self.cfl, self.dt_fixed = float(time_end), float(cfl), dt
        self.time_order = int(time_order)
        self.time = 0.0
        self.time_c = host.constant(0.0, "time")
        self.dt_c = host.constant(0.0, "dt")
        self.pred = self.system(nsm, "pred")
        live = [k for k in ("diffusion_matrix", "diffusion_matrix_explicit")
                if not self.pred.vanishes(k)]
        if live:
            raise NotImplementedError(f"diffusion slots {live} in the UFL solvers")
        self._face_dQ = self.face_terms(self.pred)
        self._build_cfl(self.pred)

    def system(self, nsm, name):
        """A `UFLSystem` of `nsm` on this solver's host, time and dt."""
        return UFLSystem(nsm, self.host, self.time_c, self.dt_c, name)

    # ── building ────────────────────────────────────────────────────────────
    def face_terms(self, s):
        """The hook of the face terms of system `s`: a callable `() -> dQ` `(cells, rows)` at
        its current state, `-R(Q) / |K|` of the UFL form in the module docstring.  A child
        class assembles them another way (`zoomy_dune.femdg.stage`: femDGOperator over the
        printed C++ Riemann kernel); everything else of the march stays."""
        host = self.host
        v, n = host.test_function(s.V), host.facet_normal()
        Q, A, m = s.Q, s.Qaux, s.n_state
        W = self.face_kernel(s, Q("+"), Q("-"), A("+"), A("-"), n("+"), interior=True)
        form = (ufl.dot(_side(W, 0, m), v("+")) + ufl.dot(_side(W, 1, m), v("-"))) \
            * host.measure("dS")(metadata=_FACET)
        for bid, branch in host.boundary_branches(s.bcs):
            outer = s.ghost(branch, kernel="boundary_conditions", mirror=False)
            Wb = self.face_kernel(s, Q, outer, A, A, n, interior=False)
            form += ufl.dot(_side(Wb, 0, m), v) * host.measure("ds", bid)(metadata=_FACET)
        faces = host.assembler(form, Q, s.V)

        def dQ():
            return -faces() / host.geometry()["volume"][:, None]
        return dQ

    def face_kernel(self, s, q_minus, q_plus, aux_minus, aux_plus, normal, interior):
        """The `(2, n)` face sides of system `s` between the two states (`interior`: a facet of
        two cells, else a boundary facet with the ghost as `q_plus`)."""
        return s.call("numerical_face_sides", q_minus=q_minus, q_plus=q_plus,
                      aux_minus=aux_minus, aux_plus=aux_plus, p=s.parameters, normal=normal)

    def _build_cfl(self, s):
        """The per-cell wave speed `max_n |lambda(Q_K, n)|` over the axis and diagonal
        directions, as a host callable (`UFLHost.cell_wave_speed`)."""
        kernel = "eigenvalues_cfl" if s.has("eigenvalues_cfl") else "eigenvalues"
        dim = self.host.dimension
        dirs = [tuple(1.0 if j == i else 0.0 for j in range(dim)) for i in range(dim)]
        if dim == 2:
            r = 0.5 ** 0.5
            dirs += [(r, r), (r, -r)]
        self._speed = self.host.cell_wave_speed(s, kernel, dirs)

    # ── blocks ──────────────────────────────────────────────────────────────
    def set_time(self, t):
        """The time every kernel reads."""
        self.host.set_constant(self.time_c, float(t))

    def set_dt(self, dt):
        """The `dt` every kernel reads."""
        self.host.set_constant(self.dt_c, float(dt))

    def residual(self, s, implicit_terms=True):
        """`dQ` of the face terms and the sources at the current state of `s` (symsolver
        `residual`): the explicit slot, and the implicit `source` slot too unless a separate
        sub-step takes it (`implicit_terms=False`, the Chorin predictor)."""
        dQ = self._face_dQ()
        for slot in ("source_explicit",) + (("source",) if implicit_terms else ()):
            if s.has(slot):
                dQ = dQ + s.cells(slot)
        return dQ

    def clean_round_off(self, Q, s):
        """Depth round-off below 0 is 0 (`clean_round_off` of symsolver)."""
        depth = getattr(getattr(s.nsm, "roles", None), "depth", None)
        tol = getattr(s.nsm, "depth_round_off", None)
        if depth is not None and tol is not None:
            col = Q[:, int(depth)]
            col[(col < 0) & (col > -float(tol))] = 0.0
        return Q

    def compute_dt(self):
        """`cfl * 2 r_K / (d |lambda|_K)`, min over cells, capped by `dt_max`.  The symsolver
        rule takes the min over faces with both cells' speeds; per cell it differs slightly,
        so runs compared across backends use a constant `dt`."""
        if self.dt_fixed is not None:
            return float(self.dt_fixed)
        lam = self._speed()
        r = self.host.geometry()["inradius"]
        ratio = np.where(lam > 0, r / np.maximum(lam, 1e-300), np.inf)
        dt = self.cfl * 2.0 / self.host.dimension * global_extreme(self.host, ratio, "min")
        dt_max = getattr(self.pred.nsm, "dt_max", None)
        if not np.isfinite(dt):
            dt = np.inf if dt_max is None else float(dt_max)
        return min(dt, float(dt_max)) if dt_max is not None else dt

    # ── the march ───────────────────────────────────────────────────────────
    def step(self, dt):
        """One SSP-RK step (symsolver `explicit_step`): stage aux, residual, update."""
        s, t = self.pred, self.time
        self.set_dt(dt)
        Q0 = np.array(self.host.array(s.Q), copy=True)
        for i, (a, c) in enumerate(SSP_RK[self.time_order]):
            self.set_time(t + float(c) * dt)
            if i > 0:
                s.stage_aux()
            Q = np.array(self.host.array(s.Q), copy=True)
            Q = float(a) * Q0 + (1 - float(a)) * (Q + dt * self.residual(s))
            s.set(Q=self.clean_round_off(Q, s))
        self.advance(dt)

    def advance(self, dt):
        """Close a step: the time, and the full aux of the new state."""
        self.time += dt
        self.set_time(self.time)
        self.pred.full_aux()

    def initialize(self, Q0):
        """Set the state (`(cells, rows)` array or UFL vector) and its full aux at t = 0."""
        if isinstance(Q0, np.ndarray):
            self.pred.set(Q=Q0)
        else:
            self.host.interpolate(Q0, self.pred.Q)
        self.time = 0.0
        self.set_time(0.0)
        self.pred.full_aux()

    def run(self, Q0, callback=None):
        """March from `Q0` to `time_end`; `callback(solver)` after every step.  Returns the
        final `(cells, rows)` state."""
        self.initialize(Q0)
        n = 0
        while self.time < self.time_end:
            dt = self.compute_dt()
            left = self.time_end - self.time
            if not np.isfinite(dt) or dt <= 0:
                raise FloatingPointError(f"t = {self.time:.6g}: dt = {dt}")
            if left <= dt * (1 + LANDING_TOL):
                dt = left
            self.step(dt)
            n += 1
            Q = owned(self.host, self.host.array(self.pred.Q))
            if not np.all(np.isfinite(Q)):
                raise FloatingPointError(f"t = {self.time:.6g}: non-finite state after "
                                         f"step {n}")
            if callback is not None:
                callback(self)
        self.n_steps = n
        return np.array(self.host.array(self.pred.Q), copy=True)

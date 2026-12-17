"""The UFL solvers.

`HyperbolicUFLSolver` is the first-order finite-volume method of lines of
`zoomy_core.symsolver.discretization.residual` on DG0 fields: per face the Riemann kernel
`numerical_face_sides` gives each side's contribution, the boundary condition's face value is
the outer state of a boundary face's Riemann problem, and the sources are evaluated pointwise
at the cell value.  The face terms are one UFL form:

    R(v) = int_dS ( W_-(Q+, Q-) . v+  +  W_+(Q+, Q-) . v- )  +  sum_tags int_ds W_-(Q, Q_bc) . v
    dQ/dt = -R / |K| + S(Q)

`ChorinUFLSolver` is `ChorinTemplate` on that predictor: per SSP-RK stage the aux, an Euler
predictor step, the pressure solve of the `press` system (matrix-free BiCGStab on the affine
residual `R(P) - R(0)`, global inner products) and the correction of the `corr` system.  Each stage is a hook
(`predictor`, `pressure`, `correct`) a child class may override.
"""
import numpy as np
import ufl

from zoomy_core.solver.constants import elliptic_constants
from zoomy_core.symsolver.discretization.time import LANDING_TOL, SSP_RK
from zoomy_core.uflsolver.host import global_extreme, owned
from zoomy_core.uflsolver.krylov import bicgstab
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


class ChorinUFLSolver(HyperbolicUFLSolver):
    """The projection solver of a pressure split `pred` / `press` / `corr` (`ChorinTemplate`,
    standard projection, Lie-explicit predictor sources): per SSP-RK stage the full aux, an
    Euler predictor, the pressure solve and the correction.

    Args:
        pred: the predictor NSM on the full state (`chorin.predictor_nsm`).
        press, corr: the pressure and corrector NSMs.
        pressure_tol: relative residual of the pressure BiCGStab (`None`: `ELLIPTIC_RTOL`).
        pressure_maxit: BiCGStab iterations.
    The solve is accepted up to `max(1e-6, 10 tol)`, as in the numpy backend.
    """

    def __init__(self, host, pred, press, corr, *, cfl=0.9, pressure_tol=None,
                 pressure_maxit=5000, **kw):
        order = int(getattr(getattr(pred, "reconstruction", None), "order", 1))
        super().__init__(host, pred, cfl=cfl / (2 * order - 1), **kw)
        self.press = self.system(press, "press")
        self.corr = self.system(corr, "corr")
        for s in (self.press, self.corr):
            if s.state_names != self.pred.state_names:
                raise ValueError(f"{s.name} state {s.state_names} != predictor state "
                                 f"{self.pred.state_names}")
        self.p_rows = tuple(int(i) for i in press.equation_to_state_index)
        self.c_rows = tuple(int(i) for i in corr.equation_to_state_index)
        ell = elliptic_constants(n_unknowns=len(self.p_rows) * host.n_owned,
                                 tol=pressure_tol).values
        self.pressure_tol = float(ell["c_elliptic_tol"])
        self.pressure_maxit = int(pressure_maxit)
        self.pressure_accept = max(1e-6, 10.0 * self.pressure_tol)
        self.pressure_iterations = []

    def systems(self):
        return [self.pred, self.press, self.corr]

    def step(self, dt):
        """The outer SSP-RK over projection stages (`ChorinTemplate.step`)."""
        s, t = self.pred, self.time
        self.set_dt(dt)
        Q0 = np.array(self.host.array(s.Q), copy=True)
        for i, (a, c) in enumerate(SSP_RK[self.time_order]):
            self.set_time(t + float(c) * dt if i else t)
            Q_stage = self.stage(dt)
            s.set(Q=float(a) * Q0 + (1 - float(a)) * Q_stage)
        self.advance(dt)

    def stage(self, dt):
        """Full aux, predictor, pressure, correction; returns the stage state."""
        self.pred.full_aux()
        Q = self.predictor(dt)
        Q = self.pressure(Q)
        return self.correct(Q)

    def predictor(self, dt):
        """Euler step of the face terms and the explicit source, then the implicit-slot
        source as an explicit Euler sub-step (`ChorinTemplate.predictor` without `imex`)."""
        s = self.pred
        Q = np.array(self.host.array(s.Q), copy=True)
        Q = self.clean_round_off(Q + dt * self.residual(s, implicit_terms=False), s)
        s.set(Q=Q)
        if s.has("source"):
            Q = Q + dt * s.cells("source")
            s.set(Q=Q)
        return Q

    def pressure(self, Q):
        """Solve `press` for its rows with the rest of `Q` frozen: BiCGStab on the affine
        residual `A(P) = R(P) - R(0)` (symsolver `pressure`), over the owned unknowns with global
        inner products (`UFLHost.dot`), so the solve is the same on one rank and on many."""
        p, rows, host = self.press, self.p_rows, self.host
        p.set(Q=Q, Qaux=np.zeros_like(host.array(p.Qaux)))
        p.full_aux()
        aux0 = np.array(host.array(p.Qaux), copy=True)
        own, n_p = host.owned_cells, len(rows)
        nc = len(own)
        at = np.ix_(own, rows)

        def R(P):
            Y = np.array(Q, copy=True)
            Y[at] = P.reshape(nc, n_p)
            p.set(Q=Y, Qaux=aux0)
            p.derivatives.fill()
            return p.cells("source")[own].reshape(-1)

        b = R(np.zeros(nc * n_p))

        def linear(P):
            # the linear part at P / max|P|, scaled back: a tiny iterate added to the O(1)
            # state would lose its digits in R(P) - R(0) (the numpy backend's `linsolve`)
            s = host.reduce(float(np.abs(P).max(initial=0.0)), "max")
            return np.zeros_like(P) if s == 0.0 else s * (R(P / s) - b)
        P, its, _ = bicgstab(linear, -b, host.dot, self.pressure_tol, self.pressure_maxit)
        r = linear(P) + b
        res = float(np.sqrt(host.dot(r, r) / max(host.dot(b, b), 1e-300)))
        self.pressure_iterations.append(its)
        if not np.isfinite(res) or res > self.pressure_accept:
            raise FloatingPointError(f"t = {self.time:.6g}: pressure BiCGStab after {its} "
                                     f"iterations, relative residual {res:.3e} > accept "
                                     f"{self.pressure_accept:.1e}")
        Q = np.array(Q, copy=True)
        Q[at] = P.reshape(nc, n_p)
        return Q

    def correct(self, Q):
        """Overwrite the rows of `corr` by its update formula at the solved pressure."""
        c = self.corr
        c.set(Q=Q, Qaux=np.zeros_like(self.host.array(c.Qaux)))
        c.full_aux()
        Q = np.array(Q, copy=True)
        Q[:, self.c_rows] = c.cells("update_variables")
        self.pred.set(Q=Q)
        return Q

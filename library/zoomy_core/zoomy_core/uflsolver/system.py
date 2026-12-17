"""`UFLSystem`: one `NumericalSystemModel` lowered to UFL on a host.

It owns the system's DG0 state and aux functions and calls its lowered kernels with the
argument groups each kernel declares (`variables`, `aux_variables`, `parameters`, `time`,
`dt`, `position`, `normal`, ...), so no solver hard-codes a signature.  `time` and `dt` are
host constants shared by every system of a solver: changing them does not rebuild a form.
"""
import numpy as np
import ufl

from zoomy_core.transformation.to_ufl import UFLRuntimeModel
from zoomy_core.uflsolver.derivatives import DerivativeAux
from zoomy_core.uflsolver.host import vec


class UFLSystem:
    """The kernels, state and aux of one NSM on a `UFLHost`."""

    def __init__(self, nsm, host, time, dt, name):
        """`time`, `dt`: host constants (`UFLHost.constant`) the kernels read."""
        self.nsm, self.host, self.name = nsm, host, name
        self.time, self.dt = time, dt
        self.runtime = UFLRuntimeModel.from_nsm(nsm)
        numerics = nsm.build_numerics() if getattr(nsm, "riemann", None) is not None else None
        self.numerics = numerics.to_runtime_ufl() if numerics is not None else None
        self.state_names = [str(s) for s in nsm.state]
        self.aux_names = [str(a) for a in nsm.aux_state]
        self.n_state, self.n_aux = len(self.state_names), len(self.aux_names)
        self.parameters = [float(v) for v in self.runtime.parameters]
        self.V = host.dg0(self.n_state)
        # a system without aux still passes an aux argument; one unread row stands in
        self.Vaux = host.dg0(max(self.n_aux, 1))
        self.Q = host.function(self.V, f"{name}_Q")
        self.Qaux = host.function(self.Vaux, f"{name}_Qaux")
        self.bcs = getattr(nsm.sm, "_bc_source", None)
        self._scratch = {}
        self.derivatives = DerivativeAux(self)

    def wave_speed_numpy(self, kernel, directions):
        """A callable `() -> (cells,)`: `max_d max_i |kernel_i(Q_K, d)|` over the unit `directions`
        from the numpy runtime of the same NSM, on the current host arrays; the same expression
        as `UFLHost.cell_wave_speed`'s UFL default without handing it to a code generator."""
        from zoomy_core.transformation.to_numpy import NumpyRuntimeModel

        fn = getattr(NumpyRuntimeModel.from_system_model(self.nsm), kernel)
        host, n_aux = self.host, self.n_aux

        def speed():
            Q = np.ascontiguousarray(host.array(self.Q).T)
            A = np.ascontiguousarray(host.array(self.Qaux).T[:n_aux])
            out = np.zeros(Q.shape[1])
            for d in directions:
                normal = np.repeat(np.asarray(d, float)[:, None], Q.shape[1], axis=1)
                ev = np.abs(np.asarray(fn(Q, A, self.parameters, normal), float).reshape(-1, Q.shape[1]))
                out = np.maximum(out, ev.max(axis=0))
            return out
        return speed

    # ── state and aux ───────────────────────────────────────────────────────
    def set(self, Q=None, Qaux=None):
        """Write `(cells, rows)` arrays into the state and/or aux and refresh their ghosts."""
        for f, a in ((self.Q, Q), (self.Qaux, Qaux)):
            if a is not None:
                self.host.array(f)[:] = a
                self.host.sync(f)

    def cells(self, kernel):
        """`(cells, rows)`: `kernel` at the current state and aux in every cell (the
        `cells` block of symsolver).  The interpolation is built once per kernel.

        A kernel that reads no field (a vanishing source: Manning n = 0, no slip) lowers to
        literals without a mesh, which no platform compiles; its value is the same in every
        cell, so it is evaluated once."""
        if kernel not in self._scratch:
            expr = self.cell_kernel(kernel)
            f = self.host.function(self.host.dg0(expr.ufl_shape[0]), f"{self.name}_{kernel}")
            if ufl.domain.extract_unique_domain(expr) is None:
                row = np.array([float(expr[i]) for i in range(expr.ufl_shape[0])])
                self.host.array(f)[:] = row[None, :]
                self.host.sync(f)
                expr = None
            self._scratch[kernel] = (expr, f)
        expr, f = self._scratch[kernel]
        if expr is not None:
            self.host.interpolate(expr, f)
        return np.array(self.host.array(f), copy=True)

    def stage_aux(self):
        """The pointwise aux of the current state (`update_aux_variables`), which returns
        every aux row (the derivative rows pass through)."""
        if self.has("update_aux_variables"):
            self.set(Qaux=self.cells("update_aux_variables"))

    def full_aux(self):
        """Pointwise aux, then the derivative aux (symsolver `full_aux`)."""
        self.stage_aux()
        self.derivatives.fill()

    # ── kernels ─────────────────────────────────────────────────────────────
    def has(self, kernel):
        """Whether the system carries `kernel` (a non-empty slot of `nsm.call`)."""
        return getattr(self.nsm.call, kernel, None) is not None

    def vanishes(self, kernel):
        """Whether `kernel` is identically zero at the configured parameters: an empty slot, or
        a lowering that reads no field (literals only) with every entry 0 -- e.g. a diffusion
        with `nu = 0`.  A term that reads a field counts as present."""
        if not self.has(kernel):
            return True
        expr = self.call(kernel, variables=self.Q, aux_variables=self.Qaux,
                         parameters=self.parameters, time=self.time, dt=self.dt,
                         position=self.position())
        if ufl.domain.extract_unique_domain(expr) is not None:
            return False
        return all(float(expr[i]) == 0.0 for i in np.ndindex(*expr.ufl_shape))

    def call(self, kernel, **groups):
        """The UFL value of `kernel` at the named argument `groups`.

        The groups are passed positionally in the order the kernel declares; a missing group
        may only trail (the runtime defaults it to 0, exact for a kernel that does not read
        it -- e.g. `boundary_data` of an uncoupled ghost)."""
        kc = getattr(self.nsm.call, kernel)
        keys = list(kc.functions[kc.name].args.keys())
        args = []
        for i, key in enumerate(keys):
            if key not in groups:
                rest = [k for k in keys[i:] if k in groups]
                if rest:
                    raise TypeError(f"{self.name}.{kernel}: group {key!r} missing before "
                                    f"{rest} (declared {keys})")
                break
            args.append(groups[key])
        fn = getattr(self.runtime, kernel, None)
        if fn is None and self.numerics is not None:
            fn = getattr(self.numerics, kernel, None)
        if fn is None:
            raise AttributeError(f"{self.name}: no UFL lowering of {kernel!r}")
        return fn(*args)

    def position(self):
        """The spatial coordinate as the 3-vector the kernels' `position` group expects."""
        x = self.host.spatial_coordinate()
        return ufl.as_vector([x[i] if i < len(x) else 0.0 for i in range(3)])

    def cell_kernel(self, kernel, Q=None, Qaux=None):
        """`kernel(Q, Qaux, p, time, dt, position)` as a UFL vector (state and aux default to
        the system's own functions)."""
        Q = self.Q if Q is None else Q
        Qaux = self.Qaux if Qaux is None else Qaux
        return vec(self.call(kernel, variables=Q, aux_variables=Qaux,
                             parameters=self.parameters, time=self.time, dt=self.dt,
                             position=self.position()))

    def ghost(self, branch, Q=None, Qaux=None, kernel="boundary_ghost_state", mirror=True):
        """The boundary kernel on the boundary facets of branch `branch`: `boundary_ghost_state`
        at the foot of the centroid on the facet (`mirror`, the ghost for gradients and the
        derivative aux) or `boundary_conditions` at the facet point (the outer state of the
        face's Riemann problem), as `boundary_face_branches` / `_bc_at` do in symsolver."""
        Q = self.Q if Q is None else Q
        Qaux = self.Qaux if Qaux is None else Qaux
        host = self.host
        x, n = host.spatial_coordinate(), host.facet_normal()
        xc = host.geometry()["centroid"]
        dn = ufl.dot(x - xc, n)
        if mirror:
            point, distance = xc + dn * n, dn
        else:
            point, distance = x, ufl.sqrt(ufl.dot(x - xc, x - xc))
        position = ufl.as_vector([point[i] if i < len(point) else 0.0 for i in range(3)])
        return vec(self.call(kernel, idx=branch, time=self.time, position=position,
                             distance=distance, variables=Q, aux_variables=Qaux,
                             parameters=self.parameters, normal=n))

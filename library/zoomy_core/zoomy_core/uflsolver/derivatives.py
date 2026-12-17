"""Derivative aux of DG0 fields as facet forms: one-ring least-squares gradients and
Green-Gauss Hessians of a corrected face gradient.

Gradient.  Per cell `K` the gradient `g_K` minimises `sum_f |d_f . g - (U_f - U_K)|^2` over
its facets, `d_f` the offset from the centroid to the neighbour's centroid, or on a boundary
facet to the mirror image of the centroid where `U_f` is the system's ghost
(`boundary_ghost_state`).  So `A_K g_K = b_K` with

    A_K = sum_f d_f d_f^T,        b_K = sum_f d_f (U_f - U_K),

each sum a facet integral of a facet-constant integrand divided by the facet area.  Exact for
linear fields.

Hessian.  `H_K = (1/|K|) sum_f |f| g_f (x) n_f` over all facets of `K`, with the face gradient

    g_f = gbar_f + [(U_N - U_K) - gbar_f . d_f] d_f / |d_f|^2,   gbar_f = (g_K + g_N) / 2,

so `g_f . d_f = U_N - U_K` exactly: neighbours couple directly.  (The fit applied to the fitted
gradient instead, `LSQ o LSQ`, is the wide stencil `(U_{i+2} - 2 U_i + U_{i-2}) / 4h^2` in 1D;
measured on a triangle mesh its Laplacian had wrong-sign eigenvalues, and the pressure solve
blew up.)  On a boundary facet `U_N` is the ghost and `gbar_f = g_K`; without a ghost
`g_f = g_K`.  A linear field gives `g_f = grad U`, so `H_K = grad U (x) sum_f |f| n_f = 0`; a
quadratic is exact where the neighbour pairs are point-symmetric about the facet midpoint
(structured meshes), else O(1) like any Green-Gauss Hessian.  The numpy and C++ backends fit a
quadratic over the vertex ring instead (not a facet stencil), so the two differ at the level of
the discretisation error, not bitwise.
"""
import numpy as np
import ufl

_FACET = {"quadrature_degree": 1}     # the facet midpoint; the integrands are facet-constant


class LSQGradient:
    """The least-squares gradient of rows `rows` of the DG0 function `field`.

    `ghosts`: `[(boundary id, ghost)]`, `ghost` the UFL vector of all rows of `field` at the
    mirror point; boundary facets without a ghost do not enter the fit.
    """

    def __init__(self, host, field, rows, ghosts=()):
        self.host, self.field, self.rows = host, field, tuple(rows)
        dim = host.dimension
        geo = host.geometry()
        xc, x, n, area = (geo["centroid"], host.spatial_coordinate(), host.facet_normal(),
                          host.facet_area())
        dS = host.measure("dS")(metadata=_FACET)
        m = len(self.rows)

        # A: the same for every field and every call (until the mesh adapts: `refresh`)
        VA = host.dg0(dim * dim)
        wA = host.test_function(VA)
        d = xc("-") - xc("+")
        outer = lambda a: ufl.as_vector([a[i] * a[j] for i in range(dim)  # noqa: E731
                                         for j in range(dim)])
        formA = ufl.inner(outer(d), wA("+") + wA("-")) / area("+") * dS
        dB = 2 * ufl.dot(x - xc, n) * n
        for bid, _ in ghosts:
            formA += ufl.inner(outer(dB), wA) / area * host.measure("ds", bid)(metadata=_FACET)
        self.dim = dim
        self._A = host.assembler(formA, None, VA)
        self.refresh()

        # b: linear in `field`
        Vb = host.dg0(m * dim)
        wb = host.test_function(Vb)

        def block(w, i):
            return ufl.as_vector([w[i * dim + k] for k in range(dim)])
        formb = 0
        for i, r in enumerate(self.rows):
            jump = field("-")[r] - field("+")[r]
            formb += ufl.dot(d * jump, block(wb("+"), i) + block(wb("-"), i)) / area("+") * dS
        for bid, ghost in ghosts:
            ds = host.measure("ds", bid)(metadata=_FACET)
            for i, r in enumerate(self.rows):
                formb += ufl.dot(dB * (ghost[r] - field[r]), block(wb, i)) / area * ds
        self._b = host.assembler(formb, field, Vb)
        self.dim, self.m = dim, m

    def refresh(self):
        """The least-squares matrices of the mesh."""
        self.Ainv = np.linalg.pinv(self._A().reshape(-1, self.dim, self.dim))

    def __call__(self):
        """`(cells, len(rows), dim)`: the gradient of each row at the current `field`."""
        b = self._b().reshape(-1, self.m, self.dim)
        return np.einsum("cij,crj->cri", self.Ainv, b)


class GreenGaussHessian:
    """The Hessians of rows `rows` of the DG0 function `field`, from its gradients `grad` (a DG0
    function, `dim` entries per row in the order of `rows`) and the boundary `ghosts`
    (`[(boundary id, ghost)]`, as `LSQGradient`)."""

    def __init__(self, host, field, grad, rows, ghosts=()):
        self.rows = tuple(rows)
        dim, m = host.dimension, len(self.rows)
        geo = host.geometry()
        xc, x, n = geo["centroid"], host.spatial_coordinate(), host.facet_normal()
        dS = host.measure("dS")(metadata=_FACET)
        ds = host.measure("ds")(metadata=_FACET)
        VH = host.dg0(m * dim * dim)
        w = host.test_function(VH)

        def block(f, i, size):
            return ufl.as_vector([f[i * size + k] for k in range(size)])

        def flat(a, b):
            return ufl.as_vector([a[i] * b[j] for i in range(dim) for j in range(dim)])

        def face_gradient(gbar, jump, d):
            return gbar + (jump - ufl.dot(gbar, d)) * d / ufl.dot(d, d)

        d = xc("-") - xc("+")
        form = 0
        for i, r in enumerate(self.rows):
            gK, gN = block(grad("+"), i, dim), block(grad("-"), i, dim)
            g = face_gradient((gK + gN) / 2, field("-")[r] - field("+")[r], d)
            form += (ufl.dot(flat(g, n("+")), block(w("+"), i, dim * dim))
                     + ufl.dot(flat(g, n("-")), block(w("-"), i, dim * dim))) * dS
            # every boundary facet: g_K; a ghost facet adds the correction toward its ghost
            form += ufl.dot(flat(block(grad, i, dim), n), block(w, i, dim * dim)) * ds
        dB = 2 * ufl.dot(x - xc, n) * n
        for bid, ghost in ghosts:
            dsb = host.measure("ds", bid)(metadata=_FACET)
            for i, r in enumerate(self.rows):
                gK = block(grad, i, dim)
                corr = (ghost[r] - field[r] - ufl.dot(gK, dB)) * dB / ufl.dot(dB, dB)
                form += ufl.dot(flat(corr, n), block(w, i, dim * dim)) * dsb
        self._H = host.assembler(form, field, VH)
        self._geo = geo
        self.dim, self.m = dim, m

    def __call__(self):
        """`(cells, len(rows), dim, dim)`: the Hessian of each row at the current fields."""
        H = self._H().reshape(-1, self.m, self.dim, self.dim)
        return H / self._geo["volume"][:H.shape[0], None, None, None]


class DerivativeAux:
    """The `derivative` rows of a system's aux (`nsm.aux_derivatives`), of order 1 and 2:
    `LSQGradient` and `GreenGaussHessian` of its state, both closed by the system's ghosts."""

    def __init__(self, system):
        self.system = system
        host = system.host
        entries = [e for e in (system.nsm.aux_derivatives or [])]
        bad = [e for e in entries if e["kind"] != "derivative" or e["target_kind"] != "state"]
        if bad:
            raise NotImplementedError(
                "uflsolver differentiates state rows only; "
                f"{[(str(e['aux_symbol']), e['kind'], e['target_kind']) for e in bad]}")
        self.targets = []                               # (aux row, state row, multi-index)
        for e in entries:
            mi = tuple(int(k) for k in e["multi_index"])
            if sum(mi) > 2:
                raise NotImplementedError(f"derivative {e['aux_symbol']} of order {sum(mi)} > 2")
            self.targets.append((system.aux_names.index(str(e["aux_symbol"])),
                                 int(e["state_index"]), mi))
        self.rows = tuple(sorted({s for _, s, _ in self.targets}))
        if not self.rows:
            return
        ghosts = []
        if system.has("boundary_ghost_state"):
            ghosts = [(bid, system.ghost(branch))
                      for bid, branch in host.boundary_branches(system.bcs)]
        self.first = LSQGradient(host, system.Q, self.rows, ghosts)
        second = sorted({s for _, s, mi in self.targets if sum(mi) == 2})
        self.second_rows = tuple(second)
        if second:
            dim = host.dimension
            self.G = host.function(host.dg0(len(second) * dim), f"{system.name}_grad")
            self.second = GreenGaussHessian(host, system.Q, self.G, second, ghosts)

    def fill(self):
        """Write every derivative row of the system's aux from its current state."""
        if not self.rows:
            return
        system = self.system
        host = system.host
        grad = self.first()                              # (cells, rows, dim)
        aux = host.array(system.Qaux)
        dim = host.dimension
        for a, s, mi in self.targets:
            if sum(mi) == 1:
                aux[:, a] = grad[:, self.rows.index(s), mi.index(1)]
        if self.second_rows:
            G = host.array(self.G)
            for i, s in enumerate(self.second_rows):
                G[:, i * dim:(i + 1) * dim] = grad[:, self.rows.index(s), :]
            host.sync(self.G)
            hess = self.second()                         # (cells, rows, dim, dim)
            for a, s, mi in self.targets:
                if sum(mi) == 2:
                    k, l = [k for k, c in enumerate(mi) for _ in range(c)]
                    H = hess[:, self.second_rows.index(s)]
                    aux[:, a] = 0.5 * (H[:, k, l] + H[:, l, k])
        host.sync(system.Qaux)

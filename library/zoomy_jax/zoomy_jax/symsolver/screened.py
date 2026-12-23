"""Geometric multigrid for the Chorin pressure block (`zoomy_core.symsolver.screened`): one
V-cycle on the pressure modes `z` (`l = T z`), single precision, the preconditioner of the flexible
GMRES of `LinearSolver.screened`:

    -lap z + B0 z + sum_d Bd dz/dx_d = T^-1 S^-1 r / (s h) .

On a flat bed `B0 = diag(L) / h^2`, one screened Poisson problem per mode; the slope terms couple
the modes cell by cell.  `B` comes from the operator's action on constants and linear functions.

`ScreenedMultigrid` is the whole method, on any mesh; `BoxMultigrid` overrides its grid-dependent
steps (the levels, the derivatives, the transfers, the data layout) on uniform box grids, where
array slices replace the index lists.

References:
    Trottenberg, Oosterlee, Schueller 2001, Multigrid
    Notay 2010, https://etna.math.kent.edu/vol.37.2010/pp123-146.dir/pp123-146.pdf
"""
import jax
import jax.numpy as jnp
import numpy as np

OMEGA, SWEEPS, STOP_CELLS, GATHER_CELLS, PAD = 0.8, 2, 256, 70000, 8
f32 = jnp.float32


def _block_inverse(B0, lap):
    """Per cell `(B0 + lap I)^-1` (Gauss-Jordan) and whether all pivots exceed `0.1 lap`."""
    k = B0.shape[0]
    A = [[B0[p, q] + (lap if p == q else 0.0) for q in range(k)] for p in range(k)]
    X = [[jnp.full(lap.shape, float(p == q)) for q in range(k)] for p in range(k)]
    ok = jnp.ones(lap.shape, dtype=bool)
    for m in range(k):
        good = A[m][m] > 0.1 * lap
        ok = ok & good
        d = jnp.where(good, A[m][m], 1.0)
        A[m], X[m] = [v / d for v in A[m]], [v / d for v in X[m]]
        for p in range(k):
            if p != m:
                t = A[p][m]
                A[p] = [v - t * w for v, w in zip(A[p], A[m])]
                X[p] = [v - t * w for v, w in zip(X[p], X[m])]
    return jnp.stack([jnp.stack(r) for r in X]), ok


# ── any mesh ────────────────────────────────────────────────────────────────
def _pairs(n, i, j, strength):
    """Pairwise aggregates of a graph: mutual strongest neighbours, then the leftovers with their
    strongest neighbour's pair.  Returns `(aggregate of each node, count)`."""
    agg = np.full(n, -1, dtype=np.int64)
    I, J, s = np.concatenate([i, j]), np.concatenate([j, i]), np.concatenate([strength] * 2)
    m, a, b, w = 0, I, J, s
    for _ in range(12):
        live = (agg[a] < 0) & (agg[b] < 0)
        a, b, w = a[live], b[live], w[live]
        if not a.size:
            break
        best = np.full(n, -np.inf)
        np.maximum.at(best, a, w)
        hit = (w == best[a]) & (w == best[b]) & (a < b)
        p, q = a[hit], b[hit]
        _, first = np.unique(p, return_index=True)               # ties: one edge per node
        p, q = p[first], q[first]
        _, first = np.unique(q, return_index=True)
        p, q = p[first], q[first]
        ok = ~np.isin(p, q)
        p, q = p[ok], q[ok]
        agg[p] = agg[q] = m + np.arange(len(p))
        m += len(p)
    left = np.flatnonzero(agg < 0)
    if left.size:
        best = np.full(n, -np.inf)
        ok = (agg[I] < 0) & (agg[J] >= 0)
        np.maximum.at(best, I[ok], s[ok])
        hit = np.flatnonzero(ok & (s == best[I]))
        to = np.full(n, -1, dtype=np.int64)
        to[I[hit]] = agg[J[hit]]
        agg = np.where(agg < 0, to, agg)
        alone = np.flatnonzero(agg < 0)
        agg[alone] = m + np.arange(len(alone))
        m += len(alone)
    return agg, m


def _merge(x, V, i, j, a, agg, m):
    """The graph of the aggregates: centroids, volumes, edges and their area vectors."""
    Vc = np.bincount(agg, V, m)
    xc = np.stack([np.bincount(agg, V * c, m) for c in x]) / Vc
    p, q = agg[i], agg[j]
    keep = p != q
    p, q, a = p[keep], q[keep], a[:, keep]
    flip = p > q
    a = np.where(flip, -a, a)
    p, q = np.where(flip, q, p), np.where(flip, p, q)
    key, inv = np.unique(p * m + q, return_inverse=True)
    ac = np.stack([np.bincount(inv, c, len(key)) for c in a])
    return xc, Vc, key // m, key % m, ac


def _two_point(x, i, j, a):
    """The two-point flux weights of the edges: `a.d / |d|^2`, positive."""
    d = x[:, j] - x[:, i]
    d2 = np.maximum((d ** 2).sum(axis=0), 1e-300)
    return np.maximum((a * d).sum(axis=0), 0.1 * np.sqrt((a ** 2).sum(axis=0) * d2)) / d2


def _ell(n, i, j, *values):
    """Per node its neighbours `(n, width)` (padded with the node) and each `values` pair
    `(towards j, towards i)` alongside (padded with 0)."""
    I, J = np.concatenate([i, j]), np.concatenate([j, i])
    o = np.argsort(I, kind="stable")
    I, J = I[o], J[o]
    count = np.bincount(I, minlength=n)
    slot = np.arange(len(I)) - np.repeat(np.cumsum(count) - count, count)
    W = max(1, int(count.max()) if len(I) else 1)
    cols = np.repeat(np.arange(n)[:, None], W, axis=1)
    cols[I, slot] = J
    out = []
    for u, v in values:
        e = np.zeros((n, W))
        e[I, slot] = np.concatenate([u, v])[o]
        out.append(e)
    return cols, out


def _coarse(x, V, i, j, a, bnd):
    """One coarse level's two-point `-lap` and least-squares gradient on a graph:
    `cols, off (n, W), diag (n), grad (dim, n, W)`; `bnd = (cell, face centre, area, normal)` the
    faces with prescribed pressure."""
    n, dim = len(V), x.shape[0]
    w = _two_point(x, i, j, a)
    d = x[:, j] - x[:, i]
    pairs = [(w, w)] + [(c, -c) for c in d]
    cols, (wt, *dd) = _ell(n, i, j, *pairs)
    diag = wt.sum(axis=1)
    cell, fx, area, nrm = bnd
    dist = np.abs(((fx - x[:, cell]) * nrm).sum(axis=0))
    diag = diag + np.bincount(cell, area / np.maximum(dist, 1e-3 * V[cell] ** (1 / dim)), n)
    D = np.stack(dd)                                              # (dim, n, W)
    d2 = (D ** 2).sum(axis=0)
    om = np.where(d2 > 0, 1.0 / np.where(d2 > 0, d2, 1.0), 0.0)
    M = np.einsum("anw,bnw,nw->nab", D, D, om)
    grad = np.einsum("nab,bnw,nw->anw", np.linalg.pinv(M, rcond=1e-3, hermitian=True), D, om)
    return cols, -wt / V[:, None], diag / V, grad


class ScreenedMultigrid:
    """The preconditioner on any mesh: `factory(mv, h)` gives `M(v)`, `v` the pressure rows
    flattened row-major (rows x cells); `M` is linear, so `jax.linear_transpose` gives its
    adjoint (serial).

    The finest level smooths with the mesh's own least-squares derivatives; the coarse ones are
    aggregates of about four cells with the two-point `-lap`, averages down and the linear
    interpolant (least-squares gradient) up.  Distributed: the ranks share the finest level (halo
    exchange), every rank holds the coarse ones.
    """

    def __init__(self, mesh, scr, topo, lsq, partition=None, halo=None):
        """The mesh's derivative rows and the levels (`_build`).

        Args:
            mesh: this rank's mesh
            scr: the pressure block's `Screening`
            topo, lsq: its topology and least-squares matrices `(cells, rows, monomials)`
            partition, halo: the rank's piece of a distributed run and its halo exchange
        """
        self.scr, self.part, self.halo = scr, partition, halo
        self.nc, self.dim = int(mesh.n_inner_cells), int(mesh.dimension)
        self.n_own = self.nc if partition is None else int(partition.n_own)
        whole = mesh if partition is None else self._whole(partition)
        if partition is not None:
            from mpi4py import MPI
            from zoomy_jax.symsolver.parallel import _mpi4jax
            self._mpi, self._sum, self._comm = _mpi4jax(), MPI.SUM, partition.comm.Clone()
            self._max = MPI.MAX
        xw = self._centers(whole)
        x = self._centers(mesh) - 0.5 * (xw.min(axis=1) + xw.max(axis=1))[:, None]
        self.x = jnp.asarray(x)
        rows = self._derivative_rows(mesh, topo, lsq, x)
        # the cells whose stencils stay off the boundaries and, per own cell, the nearest one
        from scipy.spatial import cKDTree
        n0, good = self.n_own, np.flatnonzero(rows["inner"])
        good = good if good.size else np.arange(n0)
        self.good = jnp.asarray(good)
        self.src = jnp.asarray(good[cKDTree(x[:, good].T).query(x[:, :n0].T)[1]])
        self.levels = self._build(mesh, whole, rows)

    @staticmethod
    def _whole(partition):
        """The global mesh of a distributed run."""
        from zoomy_core.mesh import distributed
        src = partition.source
        return distributed.read_mesh(src.path) if src.is_file else src.mesh

    @staticmethod
    def _centers(mesh):
        """The cell centres `(dim, cells)`."""
        return np.asarray(mesh.cell_centers)[:int(mesh.dimension), :int(
            mesh.n_inner_cells)].astype(float)

    def _derivative_rows(self, mesh, topo, lsq, x):
        """The own cells' least-squares rows: `cols (cells, R)`, the weights `lap` of `-lap` and
        `grad (dim, cells, R)` of the differences `sign u[cols] - u`, and `inner`, the cells whose
        stencils meet no boundary face and no periodic seam."""
        n0, dim = self.n_own, self.dim
        held = np.asarray([n in self.scr.dirichlet
                           for n in mesh.boundary_conditions_sorted_names] + [False])
        nbf = int(mesh.n_boundary_faces)
        fn = np.asarray(mesh.boundary_face_function_numbers, dtype=int)[:nbf]
        owner = np.asarray(mesh.face_cells)[0][np.asarray(mesh.boundary_face_face_indices)[:nbf]]
        nbr = np.asarray(topo.lsq_neighbors)[:n0]
        bdy = np.asarray(topo.lsq_boundary_face_neighbors)[:n0]
        on, f = bdy >= 0, np.maximum(bdy, 0)
        sign = np.where(held[fn[f]], -1.0, 1.0) if nbf else np.ones(bdy.shape)
        bcell = owner[f] if nbf else np.zeros(bdy.shape, dtype=int)
        w = nbr.shape[1]
        A = np.asarray(lsq)[:n0, :w + bdy.shape[1]].copy()
        A[:, w:][~on] = 0.0
        mis = [tuple(int(v) for v in mi) for mi in topo.lsq_monomial_multi_index]
        scale, unit = np.asarray(topo.lsq_scale_factors), np.eye(dim, dtype=int)
        col = lambda mi: A[..., mis.index(tuple(mi))] * scale[mis.index(tuple(mi))]  # noqa: E731
        cols = np.concatenate([nbr, np.where(on, bcell, np.arange(n0)[:, None])], axis=1)
        step = np.abs(x[:, cols] - x[:, :n0, None]).max(axis=(0, 2))
        return dict(cols=cols, lap=-sum(col(2 * e) for e in unit),
                    grad=np.stack([col(e) for e in unit]),
                    sign=np.concatenate([np.ones(nbr.shape), sign], axis=1),
                    inner=~on.any(axis=1) & (step <= 20.0 * np.median(step)))

    # ── the grid-dependent steps (BoxMultigrid overrides them) ──────────────
    def _build(self, mesh, whole, rows):
        """The levels, finest first: each a dict with `diag` (the diagonal of `-lap` per cell),
        `omega` (the damping) and what `_derivatives`, `_average` and `_interpolate` need."""
        from zoomy_core.mesh import distributed
        dim, n0, N = self.dim, self.n_own, int(whole.n_inner_cells)
        x, V = self._centers(whole), np.asarray(whole.cell_volumes)[:N].astype(float)
        # the cell graph: edges, area vectors; the faces with prescribed pressure
        fc, area = np.asarray(whole.face_cells), np.asarray(whole.face_volumes).astype(float)
        nrm = np.asarray(whole.face_normals)[:dim].astype(float)
        f = np.flatnonzero((fc[0] < N) & (fc[1] < N))
        i, j = fc[0][f].astype(np.int64), fc[1][f].astype(np.int64)
        a = nrm[:, f] * area[f]
        a = a * np.where((a * (x[:, j] - x[:, i])).sum(axis=0) < 0, -1.0, 1.0)
        held = np.asarray([n in self.scr.dirichlet
                           for n in whole.boundary_conditions_sorted_names] + [False])
        bf = np.asarray(whole.boundary_face_face_indices)[:int(whole.n_boundary_faces)]
        bf = bf[held[np.asarray(whole.boundary_face_function_numbers, dtype=int)[:len(bf)]]]
        fx = np.asarray(whole.face_centers).astype(float)
        fx = fx[bf, :dim].T if fx.shape[0] == fc.shape[1] else fx[:dim, bf]
        bnd = [fc[0][bf].astype(np.int64), fx, area[bf], nrm[:, bf]]
        mine = np.arange(n0) if self.part is None else (
            np.asarray(self.part.gids if self.part.source.is_file else self.part.cells)[:n0])

        # the finest level: a positive diagonal, the damping from the power iteration
        import scipy.sparse as sps
        w = _two_point(x, i, j, a)
        two = np.bincount(i, w, N) + np.bincount(j, w, N)
        cols, lap, sg = rows["cols"], rows["lap"], rows["sign"]
        own = -lap.sum(axis=1)
        diag = np.maximum(own, 0.25 * two[mine] / V[mine])
        local = cols < n0
        Lm = sps.csr_matrix(((lap * sg)[local], (np.nonzero(local)[0], cols[local])),
                            shape=(n0, n0)) + sps.diags(own)
        v, rho = np.random.default_rng(0).standard_normal(n0), 1.0
        for _ in range(25):
            v = (Lm @ v) / diag
            rho = float(np.abs(v).max())
            v /= rho
        if self.part is not None:
            rho = float(self._comm.allreduce(rho, op=self._max))
        grad = rows["grad"]
        levels = [self._level(cols, lap * sg, own, grad * sg, -grad.sum(axis=-1), diag,
                              min(OMEGA, 4.0 / (3.0 * rho)))]
        rng = np.random.default_rng(1)
        while len(V) > STOP_CELLS and len(i):
            X, VV, ii, jj, aa, agg = x, V, i, j, a, np.arange(len(V))
            for _ in range(2):                                    # pairs of pairs
                curve = np.empty(len(VV), dtype=np.int64)
                curve[distributed.curve_order(X)] = np.arange(len(VV))
                s = _two_point(X, ii, jj, aa) / np.sqrt(VV[ii] * VV[jj])
                s = s * (1.0 + 0.05 * (curve[ii] // 2 == curve[jj] // 2)
                         + 0.02 * rng.random(len(s)))
                g, m = _pairs(len(VV), ii, jj, s)
                X, VV, ii, jj, aa = _merge(X, VV, ii, jj, aa, g, m)
                agg = g[agg]
            if len(VV) > 0.8 * len(V):
                break
            bnd[0] = agg[bnd[0]]
            c_cols, off, dg, gr = _coarse(X, VV, ii, jj, aa, bnd)
            pick = mine if len(levels) == 1 else np.arange(len(V))
            levels[-1].update(
                agg=jnp.asarray(agg[pick]), n_next=len(VV),
                share=jnp.asarray(V[pick] / VV[agg[pick]]),
                delta=jnp.asarray(x[:, pick] - X[:, agg[pick]], f32))
            levels.append(self._level(c_cols, off, dg, gr, -gr.sum(axis=-1), dg, OMEGA))
            x, V, i, j, a = X, VV, ii, jj, aa
        return levels

    @staticmethod
    def _level(cols, off, own, grad, gown, diag, omega):
        """One level's `-lap` (`off`, `own`) and gradient (`grad`, `gown`) rows."""
        return dict(cols=jnp.asarray(cols), off=jnp.asarray(off, f32), own=jnp.asarray(own, f32),
                    grad=jnp.asarray(grad, f32), gown=jnp.asarray(gown, f32),
                    diag=jnp.asarray(diag), omega=omega)

    def _take(self, u):
        """The finest level's array from `(rows, own cells)`."""
        return u

    def _give(self, u):
        """The inverse of `_take`."""
        return u

    def _derivatives(self, u, i):
        """`(-lap u, [du/dx_d])` on level `i`."""
        lv = self.levels[i]
        if i == 0 and self.part is not None:
            U = self.halo(jnp.zeros((u.shape[0], self.nc), u.dtype).at[:, :self.n_own].set(u))
        else:
            U = u
        U = U[:, lv["cols"]]
        return (jnp.sum(lv["off"] * U, axis=-1) + lv["own"] * u,
                [jnp.sum(g * U, axis=-1) + o * u for g, o in zip(lv["grad"], lv["gown"])])

    def _average(self, u, i):
        """Level `i + 1`'s array, the averages of level `i`'s `u`."""
        lv = self.levels[i]
        out = jax.ops.segment_sum((u * lv["share"].astype(u.dtype)).T, lv["agg"],
                                  num_segments=lv["n_next"]).T
        if i == 0 and self.part is not None:
            out = self._mpi.allreduce(out, self._sum, comm=self._comm)
        return out

    def _interpolate(self, e, i):
        """Level `i`'s interpolant of level `i + 1`'s `e`."""
        agg, u = self.levels[i]["agg"], None
        _, grads = self._derivatives(e, i + 1)
        u = e[:, agg]
        for d, g in zip(self.levels[i]["delta"], grads):
            u = u + d * g[:, agg]
        return u

    # ── the method ──────────────────────────────────────────────────────────
    def coefficients(self, mv, h, gsum):
        """`(1 / (s h), B)` per own cell, `B (1 + dim, modes, modes, cells)`: `mv` applied to the
        modes times 1, x_d; `s` (the block's factor dt / rho) from the second derivative of
        x^2 / 2.  A cell whose stencil meets a boundary takes the nearest inner cell's."""
        scr, k, n0, dim, x = self.scr, len(self.scr.lam), self.n_own, self.dim, self.x
        S = np.linalg.inv(scr.T @ scr.TiSi)
        p, q = np.unravel_index(np.argmax(np.abs(S)), S.shape)
        unit, one, own = np.eye(k)[q], jnp.ones_like(h), x[:, :n0]
        pairs = ([(unit, f) for f in (one, x[0], 0.5 * x[0] ** 2)]
                 + [(scr.T[:, m], f) for m in range(k) for f in (one, *x)])
        X = jnp.stack([(jnp.asarray(c)[:, None] * f).reshape(-1) for c, f in pairs])
        out = [v.reshape(k, -1)[:, :n0] for v in jax.lax.map(mv, X)]      # one trace of mv
        z0, z1, z2 = (f[p] for f in out[:3])
        curv = -(z2 - 0.5 * own[0] ** 2 * z0 - own[0] * (z1 - own[0] * z0))
        s = gsum(jnp.sum(curv[self.good])) / (gsum(jnp.sum(h[:n0][self.good])) * S[p, q])
        hi = 1.0 / (s * jnp.maximum(h[:n0], 1e-6))
        B = [[] for _ in range(1 + dim)]
        for m in range(k):
            f0, *fx = out[3 + (1 + dim) * m:3 + (1 + dim) * (m + 1)]
            for b, f in zip(B, [f0] + [f - own[d] * f0 for d, f in enumerate(fx)]):
                b.append(jnp.tensordot(jnp.asarray(scr.TiSi), f * hi, 1)[:, self.src])
        return hi, jnp.stack([jnp.stack(b, axis=1) for b in B])

    def factory(self, mv, h, gsum=lambda x: x):
        """The preconditioner of the operator `mv` (rows x cells, flattened) at the depth `h`
        (cells); `gsum` the sum over the ranks."""
        mv = (lambda f: lambda v: jax.lax.stop_gradient(f(v)))(mv)
        h = jax.lax.stop_gradient(h).reshape(-1)
        hi, B = self.coefficients(mv, h, gsum)
        k, dim, n_lv = len(self.scr.lam), self.dim, len(self.levels)
        data, b = [], self._take(B.reshape((1 + dim) * k * k, -1))
        for i, lv in enumerate(self.levels):
            c = b.reshape(1 + dim, k, k, *b.shape[1:])
            good = jnp.all(jnp.isfinite(c[0]), axis=(0, 1))
            b0 = jnp.nan_to_num(c[0], posinf=0.0, neginf=0.0)
            _, pos = _block_inverse(b0, lv["diag"])
            good = good & pos
            eye = jnp.eye(k).reshape(k, k, *[1] * (b.ndim - 1))
            b0 = jnp.where(good, b0, jnp.abs(b0) * eye)
            inv, _ = _block_inverse(b0, lv["diag"])
            data.append(dict(b0=b0.astype(f32), w=(lv["omega"] * inv).astype(f32),
                             b1=jnp.where(good, c[1:], 0.0).astype(f32)))
            if i + 1 < n_lv:
                b = self._average(b, i)

        dot = lambda M, u: jnp.einsum("pq...,q...->p...", M, u)         # noqa: E731

        def apply(u, i):
            """The level's operator on `u`."""
            y, grads = self._derivatives(u, i)
            y = y + dot(data[i]["b0"], u)
            for b1, g in zip(data[i]["b1"], grads):
                y = y + dot(b1, g)
            return y

        shape, bottom = self.levels[-1]["diag"].shape, None
        n = k * int(np.prod(shape))
        if n <= 4 * k * STOP_CELLS and n_lv > 1:
            E = jnp.eye(n, dtype=f32).reshape(n, k, *shape)
            bottom = jax.vmap(lambda e: apply(e, n_lv - 1).reshape(-1))(E).T
            bottom = jnp.linalg.inv(bottom.astype(h.dtype)).astype(f32)

        def cycle(f, i):
            """One V-cycle from 0 on level `i`."""
            w, last = data[i]["w"], i + 1 == n_lv
            if last and bottom is not None:
                return (bottom @ f.reshape(-1)).reshape(f.shape)
            u = dot(w, f)
            for _ in range((40 if last else SWEEPS) - 1):
                u = u + dot(w, f - apply(u, i))
            if last:
                return u
            u = u + self._interpolate(cycle(self._average(f - apply(u, i), i), i + 1), i)
            for _ in range(SWEEPS):
                u = u + dot(w, f - apply(u, i))
            return u

        T, TiSi = jnp.asarray(self.scr.T), jnp.asarray(self.scr.TiSi)

        def M(v):
            """One V-cycle on the residual `v`."""
            r = jnp.tensordot(TiSi, v.reshape(k, -1)[:, :self.n_own] * hi, 1).astype(f32)
            z = jnp.tensordot(T, self._give(cycle(self._take(r), 0)).astype(v.dtype), 1)
            return jnp.zeros((k, self.nc), v.dtype).at[:, :self.n_own].set(z).reshape(-1)
        return M


# ── uniform box grids ───────────────────────────────────────────────────────
def grid_of(mesh, scr):
    """The uniform 2-D box grid of `mesh`: `(order, (ny, nx), (dy, dx), bc)`, `order` the cells
    with x fastest, `bc[axis] = (lo, hi)` the ghost signs (+1 Neumann, -1 Dirichlet)."""
    from zoomy_core.symsolver.screened import side_tags
    if int(mesh.dimension) != 2:
        raise NotImplementedError("LinearSolver.screened (JAX): 2-D box grids only")
    nc = int(mesh.n_inner_cells)
    cc = np.asarray(mesh.cell_centers)[:2, :nc]
    ux, uy = (np.unique(np.round(c, 9)) for c in cc)
    if len(ux) * len(uy) != nc or min(len(ux), len(uy)) < 2 or not all(
            np.allclose(np.diff(u), u[1] - u[0], rtol=1e-5, atol=0) for u in (ux, uy)):
        raise NotImplementedError("LinearSolver.screened (JAX): uniform box grids only")
    tags = side_tags(mesh, 2)
    if any(t & scr.periodic for t in tags):
        raise NotImplementedError("LinearSolver.screened (JAX): periodic sides")
    sign = [-1.0 if t & scr.dirichlet else 1.0 for t in tags]
    key = lambda c, u: np.searchsorted(u, np.round(c, 9))          # noqa: E731
    return (np.lexsort((key(cc[0], ux), key(cc[1], uy))), (len(uy), len(ux)),
            (float(uy[1] - uy[0]), float(ux[1] - ux[0])),
            ((sign[2], sign[3]), (sign[0], sign[1])))


def slabs(mesh, scr, size):
    """The cell order and the rank offsets `(order, offsets)` of a partition of `mesh` into `size`
    slabs of whole grid columns, for `zoomy_core.mesh.distributed`."""
    order, (ny, nx), _, _ = grid_of(mesh, scr)
    unit = 4 if nx % 4 == 0 else 1
    cols = np.rint(np.arange(size + 1) * (nx // unit) / size).astype(np.int64) * unit
    if np.diff(cols).min() < PAD:
        raise NotImplementedError(f"LinearSolver.screened (JAX): {size} ranks need at least "
                                  f"{PAD} grid columns each, the mesh has {nx}")
    return order.reshape(ny, nx).T.reshape(-1), cols * ny


def _at(u, ax, s):
    """The slice `s` of `u` along the grid axis `ax` (0: y, 1: x), the last two axes."""
    return u[..., s, :] if ax == 0 else u[..., :, s]


def _ghost(u, ax, bc):
    """`u` with one ghost layer along `ax`."""
    lo, hi = bc[ax]
    return jnp.concatenate([lo * _at(u, ax, slice(0, 1)), u, hi * _at(u, ax, slice(-1, None))],
                           axis=u.ndim - 2 + ax)


def _d2(u, ax, bc):
    """`-` the second difference of `u` along `ax`."""
    g = _ghost(u, ax, bc)
    return 2 * u - _at(g, ax, slice(0, -2)) - _at(g, ax, slice(2, None))


def _d1(u, ax, bc):
    """The central difference of `u` along `ax` (not divided by the spacing)."""
    g = _ghost(u, ax, bc)
    return _at(g, ax, slice(2, None)) - _at(g, ax, slice(0, -2))


def _minus_lap(u, c, bc, g=0.0):
    """`-lap u`, nine points: `c[ax] = 1 / spacing^2`, `g` the cross weight (`cross_weight`)."""
    dy = _d2(u, 0, bc)
    return c[0] * dy + c[1] * _d2(u, 1, bc) - g * _d2(dy, 1, bc)


def _diags(shape, bc):
    """The diagonals of the second differences along y and x, on the grid."""
    d = [np.full(n, 2.0) for n in shape]
    for v, (lo, hi) in zip(d, bc):
        v[0] -= lo
        v[-1] -= hi
    return np.broadcast_to(d[0][:, None], shape), np.broadcast_to(d[1][None, :], shape)


def _restrict(u, axes):
    """Pair averages along `axes`."""
    for ax in axes:
        u = 0.5 * (_at(u, ax, slice(0, None, 2)) + _at(u, ax, slice(1, None, 2)))
    return u


def _prolong(u, axes, bc):
    """Linear interpolation to the pairs along `axes`."""
    for ax in axes:
        g, k = _ghost(u, ax, bc), u.ndim - 2 + ax
        a = 0.75 * u + 0.25 * _at(g, ax, slice(0, -2))
        b = 0.75 * u + 0.25 * _at(g, ax, slice(2, None))
        u = jnp.stack([a, b], axis=k + 1).reshape(
            *u.shape[:k], 2 * u.shape[k], *u.shape[k + 1:])
    return u


class BoxMultigrid(ScreenedMultigrid):
    """`ScreenedMultigrid` on a uniform 2-D box grid: grid arrays `(rows, ny, columns)`, the
    nine-point stencil on every level, pairs merged along every even axis.  Distributed: every
    rank owns whole grid columns (`slabs`); the fine levels exchange `PAD` columns once per
    V-cycle, the coarse ones are solved on every rank."""

    def _build(self, mesh, whole, rows):
        order, (ny, nx), d, bc = grid_of(whole, self.scr)
        part = self.part
        if part is None:
            self.order = None if np.array_equal(order, np.arange(self.nc)) else jnp.asarray(order)
            self.inverse = jnp.asarray(np.argsort(order))
            cols = [0, nx]
        else:
            want, offsets = slabs(whole, self.scr, part.size)
            if not (np.array_equal(want, part.source.cell_ids)
                    and np.array_equal(offsets, part.offsets)):
                raise NotImplementedError("not partitioned by slabs")
            cols = [int(o) // ny for o in part.offsets]
        self.rank, self.size = (0, 1) if part is None else (part.rank, part.size)
        self.ny, self.ncol = ny, cols[self.rank + 1] - cols[self.rank]
        self.g = self._cross(rows, d)
        levels, shape, dist = [], (ny, nx), part is not None
        while True:
            cells = shape[0] * shape[1]
            axes = tuple(ax for ax in (0, 1) if shape[ax] % 2 == 0 and shape[ax] >= 4)
            if cells <= STOP_CELLS:
                axes = ()
            dist = (dist and cells > GATHER_CELLS and bool(axes) and min(np.diff(cols)) >= PAD
                    and (1 not in axes or all(c % 2 == 0 for c in cols)))
            pl, pr = ((PAD if self.rank > 0 else 0, PAD if self.rank < self.size - 1 else 0)
                      if dist else (0, 0))
            b = (bc[0], (1.0 if pl else bc[1][0], 1.0 if pr else bc[1][1]))
            lo, hi = cols[self.rank], cols[self.rank + 1]
            c = tuple(1.0 / v ** 2 for v in d)
            dy, dx = _diags((shape[0], hi - lo + pl + pr if dist else shape[1]), b)
            g = self.g * 0.5 * (c[0] + c[1])
            levels.append(dict(
                diag=jnp.asarray(c[0] * dy + c[1] * dx - g * dy * dx), omega=OMEGA, c=c, d=d,
                g=g, bc=b, axes=axes, dist=dist, own=(lo, hi), pad=(pl, pr), nx=shape[1],
                first=lo - pl if dist else 0))
            if not axes:
                return levels
            cols = [c_ // 2 for c_ in cols] if 1 in axes else cols
            shape = tuple(n // 2 if ax in axes else n for ax, n in enumerate(shape))
            d = tuple(2 * v if ax in axes else v for ax, v in enumerate(d))

    def _cross(self, rows, d):
        """The cross weight `g / c` of the mesh's nine-point `-lap`, from an inner cell's row."""
        from zoomy_core.symsolver.screened import cross_weight
        if not rows["inner"].any():
            return 0.0
        i = int(np.flatnonzero(rows["inner"])[rows["inner"].sum() // 2])
        x = np.asarray(self.x)
        off = np.rint(np.abs(x[:, rows["cols"][i]] - x[:, i, None])
                      / np.array([d[1], d[0]])[:, None]).astype(int)
        w = rows["lap"][i]
        edge = w[off.sum(axis=0) == 1].sum()
        return float(np.clip(cross_weight(w[(off == 1).all(axis=0)].sum(), edge), 0.0, 0.45)
                     ) if edge != 0 else 0.0

    def _take(self, u):
        if self.part is None:
            u = u if self.order is None else u[:, self.order]
            return u.reshape(u.shape[0], self.ny, self.ncol)
        return self._load(u.reshape(u.shape[0], self.ncol, self.ny).swapaxes(1, 2), 0)

    def _give(self, u):
        if self.part is None:
            u = u.reshape(u.shape[0], -1)
            return u if self.order is None else u[:, self.inverse]
        return self._strip(u, 0).swapaxes(1, 2).reshape(u.shape[0], -1)

    def _strip(self, u, i):
        """The rank's own columns of level `i`'s `u`."""
        lv = self.levels[i]
        lo, hi = lv["own"] if self.part is not None and not lv["dist"] else (
            lv["pad"][0], u.shape[-1] - lv["pad"][1])
        return u[..., lo:hi]

    def _load(self, u, i):
        """Level `i`'s array from the rank's own columns `u`: with the neighbours' `PAD` columns
        on a distributed level, else the whole grid."""
        lv, r = self.levels[i], self.rank
        if not lv["dist"]:
            lo, hi = lv["own"]
            full = jnp.zeros((*u.shape[:-1], lv["nx"]), u.dtype).at[..., lo:hi].set(u)
            return self._mpi.allreduce(full, self._sum, comm=self._comm)
        pl, pr = lv["pad"]
        buf = jnp.zeros((self.size, *u.shape[:-1], PAD), u.dtype)
        buf = buf.at[r - 1].set(u[..., :PAD]) if pl else buf
        buf = buf.at[r + 1].set(u[..., -PAD:]) if pr else buf
        got = self._mpi.alltoall(buf, comm=self._comm)
        return jnp.concatenate(([got[r - 1]] if pl else []) + [u]
                               + ([got[r + 1]] if pr else []), axis=-1)

    def _derivatives(self, u, i):
        lv = self.levels[i]
        (dy, dx), bc = lv["d"], lv["bc"]
        return (_minus_lap(u, lv["c"], bc, lv["g"]),
                [(0.5 / dx) * _d1(u, 1, bc), (0.5 / dy) * _d1(u, 0, bc)])

    def _average(self, u, i):
        lv = self.levels[i]
        if not lv["dist"]:
            return _restrict(u, lv["axes"])
        return self._load(_restrict(self._strip(u, i), lv["axes"]), i + 1)

    def _interpolate(self, e, i):
        lv, nxt = self.levels[i], self.levels[i + 1]
        e = _prolong(e, lv["axes"], nxt["bc"])
        start = lv["first"] - (2 if 1 in lv["axes"] else 1) * nxt["first"]
        return e[..., start:start + lv["diag"].shape[-1]]


def multigrid(mesh, scr, topo, lsq, partition=None, halo=None):
    """The preconditioner for `mesh`: `BoxMultigrid` where it applies, else
    `ScreenedMultigrid`."""
    try:
        if partition is not None and partition.source.is_file:
            raise NotImplementedError("a mesh file")
        return BoxMultigrid(mesh, scr, topo, lsq, partition, halo)
    except NotImplementedError:
        return ScreenedMultigrid(mesh, scr, topo, lsq, partition, halo)

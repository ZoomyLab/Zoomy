"""`UFLHost`: what a finite-element platform supplies to the UFL solvers.

The solvers only ever build UFL and move cell values between numpy arrays and DG0 functions.
A platform implements the primitives below; the geometry the solvers need (centroids,
volumes, inradii, the boundary-tag routing) is derived here from those primitives, so it is
the same on every platform.

Arrays are `(cells, rows)`: every local cell including ghost cells; the owned ones are the rows
`owned_cells` (`n_owned` of them).  After writing an array the solver calls `sync`, which refreshes the ghost cells.
"""
import re

import numpy as np
import ufl


class UFLHost:
    """A mesh on one platform and the operations of the UFL solvers on it."""

    # ── platform primitives ────────────────────────────────────────────────
    @property
    def dimension(self):
        """Geometric dimension of the mesh."""
        raise NotImplementedError

    @property
    def n_owned(self):
        """Cells this rank owns (the first rows of every array)."""
        raise NotImplementedError

    @property
    def owned_cells(self):
        """`(n_owned,)` the rows of every `(cells, rows)` array that this rank owns.  Default: the
        first `n_owned` (ghosts after them); a host whose index set interleaves them (dune after an
        adaptation) returns the owned indices."""
        return np.arange(self.n_owned)

    def dg0(self, rows):
        """A DG0 space with `rows` components (a vector space even for one row)."""
        raise NotImplementedError

    def function(self, space, name=None):
        """A zero function in `space`."""
        raise NotImplementedError

    def test_function(self, space):
        """The test function of `space` (a platform may need its own `ufl.Argument`)."""
        return ufl.TestFunction(space)

    def constant(self, value, name=None):
        """A scalar UFL constant whose value `set_constant` changes without rebuilding the
        forms that use it."""
        raise NotImplementedError

    def set_constant(self, constant, value):
        """Change the value of a constant made by `constant`."""
        raise NotImplementedError

    def measure(self, kind, tag=None):
        """The domain-attached measure `dx`, `dS` or `ds` (`ds` restricted to the boundary id
        `tag` when given)."""
        raise NotImplementedError

    def spatial_coordinate(self):
        """`ufl.SpatialCoordinate` of the mesh."""
        raise NotImplementedError

    def facet_normal(self):
        """`ufl.FacetNormal` of the mesh."""
        raise NotImplementedError

    def facet_area(self):
        """`ufl.FacetArea` of the mesh."""
        raise NotImplementedError

    def interpolate(self, expr, f):
        """Set the DG0 function `f` to the pointwise UFL expression `expr` (the cell value of
        DG0 inputs; spatial coordinates at the centroid)."""
        raise NotImplementedError

    def dot(self, a, b):
        """The global inner product of two vectors of this rank's owned unknowns."""
        return self.reduce(float(np.dot(a, b)), "sum")

    def cell_wave_speed(self, s, kernel, directions):
        """A callable `() -> (cells,)`: `max_d max_i |kernel_i(Q_K, d)|` over the unit `directions`
        at the current state of `UFLSystem` `s` (the CFL speed).  Default: the lowered kernel as
        UFL, interpolated into a DG0 function.  A host whose code generator cannot take the
        kernel's expression (dune-fem walks it as a tree) evaluates it elsewhere, e.g. in numpy
        (`UFLSystem.wave_speed_numpy`)."""
        import functools

        speeds = []
        for d in directions:
            ev = s.call(kernel, variables=s.Q, aux_variables=s.Qaux, parameters=s.parameters,
                        normal=ufl.as_vector(d))
            ev = ev if len(ev.ufl_shape) == 1 else ufl.as_vector(
                [ev[i, 0] for i in range(ev.ufl_shape[0])])
            speeds += [abs(ev[i]) for i in range(ev.ufl_shape[0])]
        expr = ufl.as_vector([functools.reduce(ufl.max_value, speeds)])
        f = self.function(self.dg0(1), "speed")

        def speed():
            self.interpolate(expr, f)
            return self.array(f)[:, 0]
        return speed

    def assembler(self, form, unknown, space):
        """A callable `() -> (cells, rows)` array: the linear form `form` in the test function
        of `space` assembled at the current value of the function `unknown` (`None`: a form
        that reads no unknown).  Built once, called many times."""
        raise NotImplementedError

    def array(self, f):
        """A writable `(cells, rows)` view of the DG0 function `f`."""
        raise NotImplementedError

    def sync(self, f):
        """Refresh the ghost cells of `f` after its array was written."""
        raise NotImplementedError

    def boundary_ids(self):
        """`{tag name: boundary id}` of the mesh's boundary facets."""
        raise NotImplementedError

    def reduce(self, value, op):
        """Global `min`, `max` or `sum` of a scalar over all ranks."""
        raise NotImplementedError

    # ── geometry, derived once from the primitives ──────────────────────────
    def geometry(self):
        """Centroids (a DG0 function and its array), volumes, perimeters and inradii
        `2 |K| / perimeter` per cell."""
        if getattr(self, "_geometry", None) is None:
            self._geometry = dict(centroid=self.function(self.dg0(self.dimension), "centroid"))
            self._fill_geometry()
        return self._geometry

    def _fill_geometry(self):
        g = self._geometry
        V1 = self.dg0(1)
        self.interpolate(self.spatial_coordinate(), g["centroid"])
        w = self.test_function(V1)
        volume = self.assembler(w[0] * self.measure("dx"), None, V1)()[:, 0]
        perimeter = self.assembler(
            (w("+")[0] + w("-")[0]) * self.measure("dS") + w[0] * self.measure("ds"),
            None, V1)()[:, 0]
        g.update(centroids=self.array(g["centroid"]).copy(), volume=volume, perimeter=perimeter,
                 inradius=2.0 * volume / perimeter)

    def boundary_branches(self, bcs):
        """`[(boundary id, branch)]`: the BC-kernel branch of every tagged boundary, matched
        by tag name like `zoomy_core.model.boundary_conditions.boundary_face_branches` (the
        mesh's own numbers are not branch indices).  A tag without a BC raises."""
        ids = self.boundary_ids()
        tags = [] if bcs is None else list(bcs.list_sorted_function_names)
        if not tags:
            return [(i, 0) for i in sorted(ids.values())]
        missing = [name for name in ids if name not in tags and name != "halo"]
        if missing:
            raise ValueError(f"mesh boundary tags {missing} have no boundary condition "
                             f"(BCs are given for {tags})")
        return [(ids[name], tags.index(name)) for name in sorted(ids, key=ids.get)
                if name in tags]


def vec(expr):
    """A lowered operator is an `(n, 1)` column; UFL does not collapse it."""
    shape = expr.ufl_shape
    if len(shape) == 1:
        return expr
    return ufl.as_vector([expr[i, 0] for i in range(shape[0])])


def scalar(expr):
    """The single entry of a lowered scalar operator."""
    shape = expr.ufl_shape
    return expr if not shape else (expr[0] if len(shape) == 1 else expr[0, 0])


def owned(host, a):
    """The owned rows of the array `a`."""
    return a[host.owned_cells]


def global_extreme(host, a, op):
    """`min` / `max` of an array over the owned cells of every rank."""
    a = owned(host, np.asarray(a))
    local = (a.min() if op == "min" else a.max()) if a.size else (
        np.inf if op == "min" else -np.inf)
    return host.reduce(float(local), op)


def gmsh_physical_names(path, dim):
    """`{name: tag}` of the physical groups of dimension `dim` in a gmsh 2.2 ASCII file (the DUNE
    and Firedrake readers keep the tag numbers as boundary ids but not the names)."""
    text = open(path).read()
    block = re.search(r"\$PhysicalNames\s*\n\s*\d+\s*\n(.*?)\$EndPhysicalNames", text, re.S)
    out = {}
    for line in (block.group(1).strip().splitlines() if block else []):
        d, tag, name = line.split(maxsplit=2)
        if int(d) == dim:
            out[name.strip().strip('"')] = int(tag)
    return out

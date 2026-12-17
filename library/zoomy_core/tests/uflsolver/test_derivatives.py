"""The least-squares gradient of the UFL solvers is exact for a linear field, boundary cells
included (ghost = the field at the mirror point).  Needs ufl, gmsh and the dolfinx host."""
import numpy as np
import pytest

pytestmark = [pytest.mark.solver, pytest.mark.small]


def test_lsq_gradient_of_a_linear_field(square_host):
    host = square_host
    import ufl

    from zoomy_core.uflsolver.derivatives import LSQGradient

    linear = lambda x: 1.0 + 2.0 * x[0] - 3.0 * x[1]  # noqa: E731
    field = host.function(host.dg0(1), "field")
    xc = host.geometry()["centroids"]
    host.array(field)[:, 0] = linear(xc.T)
    x, n = host.spatial_coordinate(), host.facet_normal()
    centroid = host.geometry()["centroid"]
    mirror = centroid + 2 * ufl.dot(x - centroid, n) * n
    ghosts = [(bid, ufl.as_vector([linear(mirror)])) for bid in host.boundary_ids().values()]
    grad = LSQGradient(host, field, [0], ghosts)()[:host.n_owned, 0]
    np.testing.assert_allclose(grad, np.tile([2.0, -3.0], (host.n_owned, 1)), atol=1e-10)

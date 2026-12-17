"""A square gmsh mesh with the boundary tag `wall`, and the dolfinx host the tests run on."""
import pytest


@pytest.fixture
def square_host(tmp_path):
    """`DolfinxHost` on `[-1, 1]^2` triangles; skips without ufl, gmsh, dolfinx or the host."""
    pytest.importorskip("ufl")
    gmsh = pytest.importorskip("gmsh")
    host = pytest.importorskip("zoomy_fenicsx")
    path, h = str(tmp_path / "square.msh"), 0.25
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    rect = gmsh.model.occ.addRectangle(-1, -1, 0, 2, 2)
    gmsh.model.occ.synchronize()
    edges = [t for _, t in gmsh.model.getBoundary([(2, rect)], oriented=False)]
    gmsh.model.addPhysicalGroup(1, edges, 1)
    gmsh.model.setPhysicalName(1, 1, "wall")
    gmsh.model.addPhysicalGroup(2, [rect], 2)
    gmsh.model.setPhysicalName(2, 2, "surface")
    gmsh.option.setNumber("Mesh.MeshSizeMax", h)
    gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
    gmsh.model.mesh.generate(2)
    gmsh.write(path)
    gmsh.finalize()
    return host.DolfinxHost(path)

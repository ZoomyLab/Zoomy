"""The screened-Poisson form of the pressure block (`symsolver.screened`): for VAM(1) on a flat bed
`S^-1 C = T L T^-1` with L = (2.505, 57.495), and the boundary tags it hands to the multigrid."""
import numpy as np
import pytest

import zoomy_core.model.boundary_conditions as BC
from zoomy_core.model.models import VAM
from zoomy_core.model.models.closures import Newtonian, StressFree
from zoomy_core.symsolver.screened import cross_weight, screening
from zoomy_core.systemmodel.system_model import _DT_SYMBOL, SystemModel

pytestmark = pytest.mark.small


@pytest.fixture(scope="module")
def scr():
    bcs = [BC.Periodic(tag="left", periodic_to_physical_tag="right"),
           BC.Periodic(tag="right", periodic_to_physical_tag="left")]
    model = VAM(level=1, dimension=2, closures=[Newtonian(), StressFree()],
                boundary_conditions=BC.BoundaryConditions(bcs))
    split = model.chorin_split(_DT_SYMBOL, system_model=SystemModel.from_model(model))
    return screening(split.SM_press)


def test_modes_of_vam1(scr):
    np.testing.assert_allclose(scr.lam, [2.505, 57.495], atol=1e-3)
    assert np.linalg.cond(scr.T) < 1e3          # a basis of the pressure modes


def test_boundary_tags(scr):
    assert scr.periodic == {"left", "right"} and not scr.dirichlet


def test_cross_weight_of_the_nine_point_laplacian():
    # -lap = c (dx + dy) - g dx dy: corner -g, edge -c + 2 g
    for g in (0.0, 0.4):
        assert cross_weight(-g, -1 + 2 * g) == pytest.approx(g)

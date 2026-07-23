
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..fields import ScalarField
from ..grids.boundaries import set_default_bc
from ..tools.docstrings import fill_in_docstring
from .base import PDEBase, expr_prod

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..backends import BackendBase
    from ..grids.boundaries.axes import BoundariesData
    from ..tools.typing import TNativeArray


class CahnHilliardPDE(PDEBase):

    explicit_time_dependence = False
    default_bc_c = "auto_periodic_neumann"
    """Default boundary condition for order parameter."""
    default_bc_mu = "auto_periodic_neumann"
    """Default boundary condition for chemical potential."""

    @fill_in_docstring
    def __init__(
        self,
        interface_width: float = 1,
        *,
        bc_c: BoundariesData | None = None,
        bc_mu: BoundariesData | None = None,
    ):
        """
        Args:
            interface_width (float):
                The width of the interface between the separated phases. This defines
                a characteristic length in the simulation. The grid needs to resolve
                this length of a stable simulation.
            bc_c:
                The boundary conditions applied to the field.
                {ARG_BOUNDARIES}
            bc_mu:
                The boundary conditions applied to the chemical potential associated
                with the scalar field :math:`c`. Supports the same options as `bc_c`.
        """
        super().__init__()

        self.interface_width = interface_width
        self.bc_c: BoundariesData = set_default_bc(bc_c, self.default_bc_c)
        self.bc_mu: BoundariesData = set_default_bc(bc_mu, self.default_bc_mu)

    @property
    def expression(self) -> str:
        pass

    def evolution_rate(  # type: ignore
        self,
        state: ScalarField,
        t: float = 0,
    ) -> ScalarField:
        pass

    def make_evolution_rate(
        self, state: ScalarField, backend: BackendBase
    ) -> Callable[[TNativeArray, float], TNativeArray]:
        pass

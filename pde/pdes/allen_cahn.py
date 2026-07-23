
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..fields import ScalarField
from ..grids.boundaries import set_default_bc
from ..tools.docstrings import fill_in_docstring
from .base import PDEBase, expr_prod

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..backends import BackendBase
    from ..grids.boundaries.axes import BoundariesData
    from ..tools.typing import TNativeArray


class AllenCahnPDE(PDEBase):

    explicit_time_dependence = False
    default_bc = "auto_periodic_neumann"
    """Default boundary condition used when no specific conditions are chosen."""

    interface_width: float

    @fill_in_docstring
    def __init__(
        self,
        interface_width: float = 1,
        mobility: float = 1,
        *,
        bc: BoundariesData | None = None,
    ):
        """
        Args:
            interface_width (float):
                The (squared) interfacial width γ of the Allen-Cahn equation
            mobility (float):
                The rate at which the structures evolve
            bc:
                The boundary conditions applied to the field.
                {ARG_BOUNDARIES}
        """
        super().__init__()

        self.interface_width = interface_width
        self.mobility = mobility
        self.bc = set_default_bc(bc, self.default_bc)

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

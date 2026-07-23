
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..fields import FieldCollection, ScalarField
from ..grids.boundaries import set_default_bc
from ..tools.docstrings import fill_in_docstring
from .base import PDEBase, expr_prod

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..backends import BackendBase
    from ..grids.boundaries.axes import BoundariesData
    from ..tools.typing import TNativeArray


class KleinGordonPDE(PDEBase):

    explicit_time_dependence = False
    default_bc = "auto_periodic_neumann"
    """Default boundary condition used when no specific conditions are chosen."""

    @fill_in_docstring
    def __init__(
        self,
        speed: float = 1,
        mass: float = 1,
        *,
        bc: BoundariesData | None = None,
    ):
        r"""
        Args:
            speed (float):
                The speed :math:`c` of the wave
            mass (float):
                The mass parameter :math:`\mu`
            bc:
                The boundary conditions applied to the field :math:`u`.
                {ARG_BOUNDARIES}
        """
        super().__init__()

        self.speed = speed
        self.mass = mass
        self.bc = set_default_bc(bc, self.default_bc)

    def get_initial_condition(self, u: ScalarField, v: ScalarField | None = None):
        pass

    @property
    def expressions(self) -> dict[str, str]:
        pass

    def evolution_rate(  # type: ignore
        self,
        state: FieldCollection,
        t: float = 0,
    ) -> FieldCollection:
        pass

    def make_evolution_rate(
        self, state: FieldCollection, backend: BackendBase
    ) -> Callable[[TNativeArray, float], TNativeArray]:
        pass

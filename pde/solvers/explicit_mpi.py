
from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Literal

import numpy as np

from ..tools.math import OnlineStatistics
from .euler import EulerSolver

if TYPE_CHECKING:
    from ..backends.base import BackendBase
    from ..pdes.base import PDEBase
    from ..tools.typing import StepperType, TField


class ExplicitMPISolver(EulerSolver):

    name = "explicit_mpi"
    mpi_run = True

    def __init__(
        self,
        pde: PDEBase,
        decomposition: Literal["auto"] | int | list[int] = "auto",
        *,
        backend: str | BackendBase = "auto",
        adaptive: bool = False,
        tolerance: float = 1e-4,
    ):
        """
        Args:
            pde (:class:`~pde.pdes.base.PDEBase`):
                The partial differential equation that should be solved
            decomposition (str, int, or list of ints):
                Number of subdivision in each direction. Should be a list of length
                `grid.num_axes` specifying the number of nodes for this axis. If one
                value is `-1`, its value will be determined from the number of available
                nodes. A single integer is interpreted as the number of subdivisions
                along one axis. The default value `auto` tries to determine an optimal
                decomposition by minimizing communication between nodes.
            backend (str):
                The backend used for numerical operations
            adaptive (bool):
                Whether to use adaptive time stepping
            tolerance (float):
                Error tolerance for adaptive time stepping
        """
        pde._mpi_synchronization = self._mpi_synchronization
        super().__init__(pde, backend=backend, adaptive=adaptive, tolerance=tolerance)
        self.decomposition = decomposition

    @property
    def _mpi_synchronization(self) -> bool:  # type: ignore
        pass

    def _init_post_step_data(self) -> None:
        pass

    def make_stepper(self, state: TField, dt=None) -> StepperType:
        pass

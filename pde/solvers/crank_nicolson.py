
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .base import ConvergenceError, SolverBase

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..backends.base import BackendBase
    from ..pdes.base import PDEBase
    from ..tools.typing import NumericArray, TField


class CrankNicolsonSolver(SolverBase):

    name = "crank-nicolson"

    def __init__(
        self,
        pde: PDEBase,
        *,
        maxiter: int = 100,
        maxerror: float = 1e-4,
        explicit_fraction: float = 0,
        backend: str | BackendBase = "auto",
    ):
        """
        Args:
            pde (:class:`~pde.pdes.base.PDEBase`):
                The partial differential equation that should be solved
            maxiter (int):
                Maximum number of iterations for the implicit solver
            maxerror (float):
                Maximum error tolerance for the implicit solver
            explicit_fraction (float):
                Fraction of explicit time stepping (0 for fully implicit)
            backend (str):
                The backend used for numerical operations
        """
        super().__init__(pde, backend=backend)
        self.maxiter = maxiter
        self.maxerror = maxerror
        self.explicit_fraction = explicit_fraction

    def _make_single_step_fixed_dt(
        self, state: TField, dt: float
    ) -> Callable[[NumericArray, float], NumericArray]:
        pass

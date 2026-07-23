
from __future__ import annotations

from typing import TYPE_CHECKING

from ..tools.misc import get_array_namespace
from .base import ConvergenceError, SolverBase
from .euler import _DUMMY_FUNCTION, _DUMMY_FUNCTION_2ARGS

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..backends.base import BackendBase
    from ..pdes.base import PDEBase
    from ..tools.typing import NumericArray, TField


class ImplicitSolver(SolverBase):

    name = "implicit"

    def __init__(
        self,
        pde: PDEBase,
        *,
        maxiter: int = 100,
        maxerror: float = 1e-4,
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
            backend (str):
                The backend used for numerical operations
        """
        super().__init__(pde, backend=backend)
        self.maxiter = maxiter
        self.maxerror = maxerror

    def _make_single_step_fixed_dt_deterministic(
        self, state: TField, dt: float
    ) -> Callable[[NumericArray, float], NumericArray]:
        pass

    def _make_single_step_fixed_dt_stochastic(
        self, state: TField, dt: float
    ) -> Callable[[NumericArray, float], NumericArray]:
        pass

    def _make_single_step_fixed_dt(
        self, state: TField, dt: float
    ) -> Callable[[NumericArray, float], NumericArray]:
        pass


from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..tools.misc import get_array_namespace
from .euler import _DUMMY_FUNCTION_2ARGS, EulerSolver

if TYPE_CHECKING:
    from collections.abc import Callable

    from pde.tools.typing import NumericArray, TField

    from ..backends.base import BackendBase
    from ..pdes.base import PDEBase


class MilsteinSolver(EulerSolver):

    name = "milstein"

    def __init__(
        self,
        pde: PDEBase,
        *,
        backend: str | BackendBase = "auto",
        adaptive: bool = False,
        tolerance: float = 1e-4,
    ):
        """
        Args:
            pde (:class:`~pde.pdes.base.PDEBase`):
                The partial differential equation that should be solved
            backend (str):
                The backend used for numerical operations
            adaptive (bool):
                Whether to use adaptive time stepping
            tolerance (float):
                Error tolerance for adaptive time stepping
        """
        super().__init__(pde, backend=backend, adaptive=adaptive, tolerance=tolerance)
        if not pde.use_noise_variance:
            msg = "Milstein solver requires `use_noise_variance` enabled."
            raise RuntimeError(msg)

    def _make_single_step_fixed_dt_stochastic(
        self, state: TField, dt: float
    ) -> Callable[[NumericArray, float], NumericArray]:
        pass

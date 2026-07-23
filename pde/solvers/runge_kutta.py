
from __future__ import annotations

from typing import TYPE_CHECKING

from ..tools.misc import get_array_namespace
from .base import AdaptiveSolverBase

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..tools.typing import NumericArray, TField


class RungeKuttaSolver(AdaptiveSolverBase):

    name = "runge-kutta"

    def _make_single_step_fixed_dt(
        self, state: TField, dt: float
    ) -> Callable[[NumericArray, float], NumericArray]:
        pass

    def _make_single_step_error_estimate(
        self, state: TField
    ) -> Callable[[NumericArray, float, float], tuple[NumericArray, float]]:
        pass

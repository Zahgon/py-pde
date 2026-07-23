
from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Literal

import numpy as np

from ..tools.math import OnlineStatistics
from ..tools.misc import get_array_namespace
from .base import AdaptiveSolverBase, _make_dt_adjuster

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..backends.base import BackendBase
    from ..pdes.base import PDEBase
    from ..tools.typing import InnerStepperType, NumericArray, TField


def _DUMMY_FUNCTION():
    pass


def _DUMMY_FUNCTION_2ARGS(state_data, t):
    pass


class EulerSolver(AdaptiveSolverBase):

    name = "euler"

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

    def _make_single_step_fixed_dt_stochastic(
        self, state: TField, dt: float
    ) -> Callable[[NumericArray, float], NumericArray]:
        pass

    def _make_single_step_fixed_dt(
        self, state: TField, dt: float
    ) -> Callable[[NumericArray, float], NumericArray]:
        pass

    def _make_inner_stepper(self, state: TField) -> InnerStepperType:
        pass


class ExplicitSolver(AdaptiveSolverBase):

    name = "explicit"

    def __new__(
        cls,
        pde: PDEBase,
        scheme: Literal["euler", "runge-kutta", "rk", "rk45"] = "euler",
        **kwargs,
    ):
        """
        Args:
            pde (:class:`~pde.pdes.base.PDEBase`):
                The partial differential equation that should be solved
            scheme (str):
                Defines the explicit scheme to use. Supported values are 'euler' and
                'runge-kutta' (or 'rk' for short).
            **kwargs:
                Additional arguments such as `backend`, `adaptive`, and `tolerance` that
                are forwarded to the chosen solver class.
        """
        warnings.warn(
            "`ExplicitSolver` is deprecated. Use `EulerSolver` or `RungeKuttaSolver`.",
            stacklevel=2,
        )
        if scheme == "euler":
            return EulerSolver(pde=pde, **kwargs)
        if scheme in {"rk", "rk45", "runge-kutta"}:
            from .runge_kutta import RungeKuttaSolver

            return RungeKuttaSolver(pde=pde, **kwargs)
        msg = f"Scheme `{scheme}` is not supported"
        raise ValueError(msg)

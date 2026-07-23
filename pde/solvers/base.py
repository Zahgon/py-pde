
from __future__ import annotations

import logging
import warnings
from inspect import isabstract
from typing import TYPE_CHECKING, Any

import numpy as np

from ..tools.math import OnlineStatistics

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..backends.base import BackendBase
    from ..pdes.base import PDEBase
    from ..tools.typing import (
        InnerStepperType,
        NumericArray,
        StepperHook,
        StepperType,
        TField,
        TNativeArray,
    )


_base_logger = logging.getLogger(__name__.rsplit(".", 1)[0])
""":class:`logging.Logger`: Base logger for solvers."""


class ConvergenceError(RuntimeError):
    pass


class SolverBase:

    dt_default: float = 1e-3
    """float: default time step used when no initial value was specified"""

    mpi_run: bool = False
    """bool: Whether this solver runs using MPI"""

    _use_post_step_hook: bool = True
    """bool: flag choosing whether the post-step hook of the PDE is called"""

    _mpi_synchronization: bool = False
    """bool: Flag indicating whether MPI synchronization is required. This is never the
    case for serial solvers and even parallelized solvers might set this flag to False
    if no synchronization between nodes is required"""

    _subclasses: dict[str, type[SolverBase]] = {}
    """dict: dictionary of all inheriting classes"""

    _logger: logging.Logger
    _backend: str | BackendBase

    def __init__(
        self,
        pde: PDEBase,
        *,
        backend: BackendBase | str = "auto",
    ):
        """
        Args:
            pde (:class:`~pde.pdes.base.PDEBase`):
                The partial differential equation that should be solved
            backend (str or :class:`~pde.backends.base.BackendBase`):
                The backend used for numerical operations
        """
        self.pde = pde
        self.info: dict[str, Any] = {"class": self.__class__.__name__}
        if self.pde:
            self.info["pde_class"] = self.pde.__class__.__name__
        self._backend = backend

    def __init_subclass__(cls, **kwargs):
        """Initialize class-level attributes of subclasses."""
        super().__init_subclass__(**kwargs)

        cls._logger = _base_logger.getChild(cls.__qualname__)

        if not isabstract(cls):
            if cls.__name__ in cls._subclasses:
                warnings.warn(f"Redefining class {cls.__name__}", stacklevel=2)
            cls._subclasses[cls.__name__] = cls
        if hasattr(cls, "name") and cls.name:
            if cls.name in cls._subclasses:
                _base_logger.warning("Solver `%s` is already registered", cls.name)
            cls._subclasses[cls.name] = cls

    @classmethod
    def from_name(cls, name: str, pde: PDEBase, **kwargs) -> SolverBase:
        pass

    @property
    def backend_name(self) -> str:
        pass

    @property
    def backend(self) -> BackendBase:
        pass

    def _make_error_synchronizer(
        self, backend: str | BackendBase = "numpy", *, operator: int | str = "MAX"
    ) -> Callable[[float], float]:
        pass

    def _make_post_step_hook(self, state: TField) -> StepperHook:
        pass

    def _make_single_step_fixed_dt(
        self, state: TField, dt: float
    ) -> Callable[[NumericArray, float], NumericArray]:
        pass

    def _make_inner_stepper(self, state: TField) -> InnerStepperType:
        pass

    def _select_backend(self, state: TField, *, use_mpi: bool = False):
        pass

    def make_stepper(self, state: TField, dt: float | None = None) -> StepperType:
        pass


class AdaptiveSolverBase(SolverBase):

    dt_min: float = 1e-10
    """float: minimal time step that the adaptive solver will use"""
    dt_max: float = 1e10
    """float: maximal time step that the adaptive solver will use"""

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
        super().__init__(pde, backend=backend)
        self.adaptive = adaptive
        self.tolerance = tolerance

    def _make_single_step_variable_dt(
        self, state: TField
    ) -> Callable[[NumericArray, float, float], NumericArray]:
        pass

    def _make_single_step_error_estimate(
        self, state: TField
    ) -> Callable[[NumericArray, float, float], tuple[NumericArray, float]]:
        pass

    def _make_inner_stepper(
        self,
        state: TField,  # , *, adjust_dt: Callable[[float, float], float] | None = None
    ) -> InnerStepperType:
        pass

    def make_stepper(self, state: TField, dt: float | None = None) -> StepperType:
        pass


def _make_dt_adjuster(dt_min: float, dt_max: float) -> Callable[[float, float], float]:
    pass


def registered_solvers() -> dict[str, type[SolverBase]]:
    """Returns all solvers that are currently registered.

    Returns:
        dict: a dictionary with the names of the solvers and the associated class
    """
    return {
        name: cls
        for name, cls in SolverBase._subclasses.items()
        if not (name.endswith("Base"))
    }


__all__ = ["AdaptiveSolverBase", "ConvergenceError", "SolverBase", "registered_solvers"]

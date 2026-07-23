
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numba as nb
import numpy as np

from ...solvers import AdamsBashforthSolver, EulerSolver
from ...solvers.base import AdaptiveSolverBase, SolverBase, _make_dt_adjuster
from .overloads import OnlineStatistics, OnlineStatistics_np
from .utils import jit

if TYPE_CHECKING:
    from ...tools.typing import InnerStepperType, NumericArray, StepperHook, TField


def _make_post_step_hook(solver: SolverBase, state: TField) -> StepperHook:
    pass


def _make_fixed_stepper(solver: SolverBase, state: TField) -> InnerStepperType:
    pass


def _make_adams_bashforth_stepper(
    solver: AdamsBashforthSolver, state: TField
) -> InnerStepperType:
    pass


def _make_adaptive_stepper_general(
    solver: AdaptiveSolverBase, state: TField
) -> InnerStepperType:
    pass


def _make_adaptive_stepper_euler(
    solver: AdaptiveSolverBase, state: TField
) -> InnerStepperType:
    pass


def make_inner_stepper(solver: SolverBase, state: TField) -> InnerStepperType:
    pass

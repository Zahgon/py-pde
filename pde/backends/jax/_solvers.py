
from __future__ import annotations

from typing import TYPE_CHECKING

import jax.numpy as jnp

from ...solvers import AdamsBashforthSolver, EulerSolver, RungeKuttaSolver, ScipySolver
from ...solvers.base import AdaptiveSolverBase, SolverBase, _make_dt_adjuster
from ...tools.math import OnlineStatistics

if TYPE_CHECKING:
    from jax import Array

    from ...tools.typing import StepperHook, TField
    from .typing import JaxInnerStepperType


TESTED_SOLVERS = [
    EulerSolver,
    RungeKuttaSolver,
    AdamsBashforthSolver,
    ScipySolver,
]


def _make_post_step_hook(solver: SolverBase, state: TField) -> StepperHook:
    pass


def _make_fixed_stepper(solver: SolverBase, state: TField) -> JaxInnerStepperType:
    pass


def _make_adams_bashforth_stepper(
    solver: AdamsBashforthSolver, state: TField
) -> JaxInnerStepperType:
    pass


def _make_adaptive_stepper_general(
    solver: AdaptiveSolverBase, state: TField
) -> JaxInnerStepperType:
    pass


def _make_adaptive_stepper_euler(
    solver: AdaptiveSolverBase, state: TField
) -> JaxInnerStepperType:
    pass


def make_inner_stepper(solver: SolverBase, state: TField) -> JaxInnerStepperType:
    pass

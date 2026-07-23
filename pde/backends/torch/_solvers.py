
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from ...solvers import AdamsBashforthSolver, EulerSolver, MilsteinSolver
from ...solvers.base import AdaptiveSolverBase, SolverBase
from ...tools.math import OnlineStatistics
from .backend import TorchBackend
from .utils import TorchOperatorBase

if TYPE_CHECKING:
    from ...tools.typing import StepperHook, TField
    from .typing import TorchInnerStepperType, TorchRHSType


def _make_post_step_hook(
    solver: SolverBase, state: TField, backend: TorchBackend
) -> StepperHook | None:
    pass


class TorchStepper(TorchOperatorBase):

    def single_step(
        self, state_data: torch.Tensor, t: float, dt: float
    ) -> torch.Tensor:
        """Advance the state by one time step.

        Args:
            state_data (:class:`torch.Tensor`):
                The current state in native torch format.
            t (float):
                The current time.
            dt (float):
                The time-step size.

        Returns:
            :class:`torch.Tensor`:
                The updated state after one step.
        """
        raise NotImplementedError

    def single_step_error_estimate(
        self, state_data: torch.Tensor, t: float, dt: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pass


class EulerStepper(TorchStepper):
    def __init__(self, solver: EulerSolver, state: TField):
        """Initialize the explicit Euler single-step module.

        Args:
            solver (:class:`~pde.solvers.base.SolverBase`):
                The solver instance, which determines how the stepper is constructed
            state (:class:`~pde.fields.base.FieldBase`):
                Example field from which grid and other information is read
        """
        assert isinstance(solver.backend, TorchBackend)
        dtype = solver.backend.get_numpy_dtype(state.dtype)
        super().__init__(dtype=dtype)
        self.rhs = solver.backend.make_pde_rhs(solver.pde, state)

    def single_step(
        self, state_data: torch.Tensor, t: float, dt: float
    ) -> torch.Tensor:
        pass


class EulerMaruyamaStepper(EulerStepper):
    def __init__(self, solver: EulerSolver, state: TField):
        """Initialize the Euler-Maruyama single-step module."""
        super().__init__(solver, state)
        assert solver.pde.use_noise_variance
        self.noise_drift_factor = solver.pde._noise_drift_factor
        self.has_noise_drift_term = self.noise_drift_factor != 0
        self.noise_var = solver.pde.make_noise_variance(  # type: ignore
            state, backend=solver.backend, ret_diff=self.has_noise_drift_term
        )
        self.gaussian_noise = solver.backend.make_gaussian_noise(
            state, rng=solver.pde.rng
        )
        self.register_array("inv_cell", 1 / state.grid.cell_volumes)

    def single_step(
        self, state_data: torch.Tensor, t: float, dt: float
    ) -> torch.Tensor:
        pass


class EulerMilsteinStepper(EulerStepper):
    def __init__(self, solver: MilsteinSolver, state: TField):
        """Initialize the Euler-Milstein single-step module."""
        super().__init__(solver, state)
        assert solver.pde.use_noise_variance
        self.noise_drift_factor = solver.pde._noise_drift_factor
        self.noise_var = solver.pde.make_noise_variance(  # type: ignore
            state, backend=solver.backend, ret_diff=True
        )
        self.gaussian_noise = solver.backend.make_gaussian_noise(
            state, rng=solver.pde.rng
        )
        self.register_array("inv_cell", 1 / state.grid.cell_volumes)

    def single_step(
        self, state_data: torch.Tensor, t: float, dt: float
    ) -> torch.Tensor:
        pass


class FixedSolver(torch.nn.Module):
    def __init__(
        self,
        stepper: TorchStepper,
        dt: float,
        post_step_hook: StepperHook | None,
        post_step_data: Any,
    ):
        """Initialize a fixed-step time integrator.

        Args:
            stepper (:class:`TorchStepper`):
                Compiled single-step module performing individual updates.
            dt (float):
                Constant time-step size.
            post_step_hook (callable):
                Optional hook applied after each accepted step.
            post_step_data (Any):
                Mutable data passed to the post-step hook.
        """
        super().__init__()
        self.stepper = stepper
        self.dt = dt
        self.post_step_hook = post_step_hook
        if post_step_hook is not None:
            self.register_buffer("post_step_data", torch.tensor(post_step_data))

    def forward(
        self, state_data: torch.Tensor, t_start: float, steps: int
    ) -> torch.Tensor:
        pass


def _make_fixed_stepper(solver: SolverBase, state: TField) -> TorchInnerStepperType:
    pass


class TorchAdaptiveSolverBase(torch.nn.Module):

    atol = 1e-6

    def __init__(
        self,
        dt_init: float,
        post_step_hook: StepperHook | None,
        post_step_data: Any,
        *,
        tolerance: float,
        dt_min: float,
        dt_max: float,
    ):
        """Initialize an adaptive time integrator.

        Args:
            dt_init (float):
                Initial time-step size.
            post_step_hook (callable):
                Optional hook applied after each accepted step.
            post_step_data (Any):
                Mutable data passed to the post-step hook.
            tolerance (float):
                Target error tolerance for adaptive stepping.
            dt_min (float):
                Minimum allowed time-step size.
            dt_max (float):
                Maximum allowed time-step size.
        """
        super().__init__()
        self.dt = dt_init
        self.post_step_hook = post_step_hook
        if post_step_hook is not None:
            self.register_buffer("post_step_data", torch.tensor(post_step_data))

        self.dt_min = dt_min
        self.dt_max = dt_max
        self.tolerance = tolerance
        self.steps = 0
        self.dt_stats = OnlineStatistics()

        self._dt_min_nan_err = f"Encountered NaN even though dt < {dt_min}"
        self._dt_min_err = f"Time step below {dt_min}"

    def adjust_dt(self, dt: float, error_rel: torch.Tensor) -> float:
        pass

    def forward(
        self, state_data: torch.Tensor, t_start: float, t_end: float
    ) -> tuple[torch.Tensor, float]:
        """Advance the state from ``t_start`` to ``t_end`` adaptively.

        Args:
            state_data (:class:`torch.Tensor`):
                The initial state.
            t_start (float):
                The initial time.
            t_end (float):
                The final time.

        Returns:
            tuple:
                A tuple ``(state, t)`` containing the final state and the reached
                final time.
        """
        raise NotImplementedError


class TorchAdaptiveGeneralSolver(TorchAdaptiveSolverBase):

    def __init__(
        self,
        stepper: TorchStepper,
        dt_init: float,
        post_step_hook: StepperHook | None,
        post_step_data: Any,
        *,
        tolerance: float,
        dt_min: float,
        dt_max: float,
    ):
        """Initialize an adaptive time integrator.

        Args:
            stepper (:class:`TorchStepper`):
                Compiled single-step module performing individual updates.
            dt_init (float):
                Initial time-step size.
            post_step_hook (callable):
                Optional hook applied after each accepted step.
            post_step_data (Any):
                Mutable data passed to the post-step hook.
            tolerance (float):
                Target error tolerance for adaptive stepping.
            dt_min (float):
                Minimum allowed time-step size.
            dt_max (float):
                Maximum allowed time-step size.
        """
        super().__init__(
            dt_init,
            post_step_hook,
            post_step_data,
            tolerance=tolerance,
            dt_min=dt_min,
            dt_max=dt_max,
        )
        self.stepper = stepper

    def forward(
        self, state_data: torch.Tensor, t_start: float, t_end: float
    ) -> tuple[torch.Tensor, float]:
        pass


class TorchAdaptiveEulerSolver(TorchAdaptiveSolverBase):

    def __init__(
        self,
        rhs: TorchRHSType,
        dt_init: float,
        post_step_hook: StepperHook | None,
        post_step_data: Any,
        *,
        tolerance: float,
        dt_min: float,
        dt_max: float,
    ):
        """Initialize an adaptive Euler integrator.

        Args:
            rhs (callable):
                Function evaluating the deterministic time derivative.
            dt_init (float):
                Initial time-step size.
            post_step_hook (callable):
                Optional hook applied after each accepted step.
            post_step_data (Any):
                Mutable data passed to the post-step hook.
            tolerance (float):
                Target error tolerance for adaptive stepping.
            dt_min (float):
                Minimum allowed time-step size.
            dt_max (float):
                Maximum allowed time-step size.
        """
        super().__init__(
            dt_init,
            post_step_hook,
            post_step_data,
            tolerance=tolerance,
            dt_min=dt_min,
            dt_max=dt_max,
        )
        self.rhs = rhs

    def _eval_rhs(self, state_data: torch.Tensor, t: float) -> torch.Tensor:
        pass

    def forward(
        self, state_data: torch.Tensor, t_start: float, t_end: float
    ) -> tuple[torch.Tensor, float]:
        pass


def _make_adaptive_stepper_general(
    solver: AdaptiveSolverBase, state: TField
) -> TorchInnerStepperType:
    pass


def make_inner_stepper(solver: SolverBase, state: TField) -> TorchInnerStepperType:
    pass


from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .base import SolverBase

if TYPE_CHECKING:
    from ..tools.typing import InnerStepperType, NumericArray, TField


class AdamsBashforthSolver(SolverBase):

    name = "adams-bashforth"

    def _make_inner_stepper(self, state: TField) -> InnerStepperType:
        pass

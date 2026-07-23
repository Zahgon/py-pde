
from __future__ import annotations

import datetime
import logging
import math
import time
from typing import TYPE_CHECKING, Any

from .. import __version__
from ..trackers.base import (
    FinishedSimulation,
    TrackerCollection,
    TrackerCollectionDataType,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..tools.typing import TField
    from .base import SolverBase

_logger = logging.getLogger(__name__)
""":class:`logging.Logger`: Logger for controller."""

TRangeType = float | tuple[float, float]


class Controller:

    diagnostics: dict[str, Any]
    """dict: diagnostic information (available after simulation finished)"""

    _get_current_time: Callable = time.process_time
    """callable: function to determine the current time for profiling purposes. We
    generally use the more accurate :func:`time.process_time`, but better performance
    may be obtained by the faster :func:`time.time`. This will only affect simulations
    with many iterations."""

    def __init__(
        self,
        solver: SolverBase,
        t_range: TRangeType,
        tracker: TrackerCollectionDataType = "auto",
    ):
        """
        Args:
            solver (:class:`~pde.solvers.base.SolverBase`):
                Solver instance that is used to advance the simulation in time
            t_range (float or tuple):
                Sets the time range for which the simulation is run. If only a single
                value `t_end` is given, the time range is assumed to be `[0, t_end]`.
            tracker:
                Defines trackers that process the state of the simulation at specified
                times. A tracker is either an instance of
                :class:`~pde.trackers.base.TrackerBase` or a string identifying a
                tracker (possible identifiers can be obtained by calling
                :func:`~pde.trackers.registered_trackers`). Multiple trackers can be
                specified as a list. The default value `auto` checks the state for
                consistency (tracker 'consistency') and displays a progress bar (tracker
                'progress') when :mod:`tqdm` is installed. More general trackers are
                defined in :mod:`~pde.trackers`, where all options are explained in
                detail. In particular, the time points where the tracker analyzes data
                can be chosen when creating a tracker object explicitly.
        """
        self.solver = solver
        self.t_range = t_range
        self.trackers = TrackerCollection.from_data(tracker)

        self.info: dict[str, Any] = {}
        self.diagnostics = {
            "controller": self.info,
            "package_version": __version__,
        }

    @property
    def t_range(self) -> tuple[float, float]:
        pass

    @t_range.setter
    def t_range(self, value: TRangeType):
        pass

    def _get_stop_handler(self) -> Callable[[Exception, float], tuple[int, str]]:
        pass

    def _run_main_process(self, state: TField, dt: float | None = None) -> None:
        pass

    def _run_client_process(self, state: TField, dt: float | None = None) -> None:
        pass

    def _run_serial(self, state: TField, dt: float | None = None) -> TField | None:
        pass

    def _run_parallel(self, state: TField, dt: float | None = None) -> TField | None:
        pass

    def run(self, initial_state: TField, dt: float | None = None) -> TField | None:
        pass

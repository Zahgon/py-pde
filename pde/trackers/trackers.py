
from __future__ import annotations

import inspect
import math
import sys
import time
import warnings
from datetime import timedelta
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any

import numpy as np

from ..fields import FieldCollection
from ..tools.docstrings import fill_in_docstring
from ..tools.misc import module_available
from ..tools.output import get_progress_bar_class
from ..tools.parse_duration import parse_duration
from .base import (
    FinishedSimulation,
    InfoDict,
    TrackerBase,
    TransformationType,
    TransformedTrackerBase,
)
from .interrupts import InterruptData, RealtimeInterrupts

if TYPE_CHECKING:
    from collections.abc import Callable

    import pandas  # noqa: ICN001

    from ..fields.base import FieldBase
    from ..tools.typing import NumericArray, Real
    from ..visualization.movies import Movie


class CallbackTracker(TrackerBase):

    @fill_in_docstring
    def __init__(self, func: Callable, interrupts: InterruptData = 1):
        """
        Args:
            func:
                The function to call periodically. The function signature should be
                `(state)` or `(state, time)`, where `state` contains the current state
                as an instance of :class:`~pde.fields.base.FieldBase` and `time` is a
                float value indicating the current time. Note that only a view of the
                state is supplied, implying that a copy needs to be made if the data
                should be stored. The function can thus adjust the state by modifying it
                in-place and it can even interrupt the simulation by raising the special
                exception :class:`StopIteration`.
            interrupts:
                {ARG_TRACKER_INTERRUPT}
        """
        super().__init__(interrupts=interrupts)
        self._callback = func
        self._num_args = len(inspect.signature(func).parameters)
        if not 0 < self._num_args < 3:
            msg = (
                "`func` must be a function accepting one or two arguments, not "
                f"{self._num_args}"
            )
            raise ValueError(msg)

    def handle(self, field: FieldBase, t: float) -> None:
        pass


class ProgressTracker(TrackerBase):

    name = "progress"
    atol: float = 1e-6  # tolerance for determining whether we reached the final time

    @fill_in_docstring
    def __init__(
        self,
        interrupts: InterruptData | None = None,
        *,
        fancy: bool = True,
        ndigits: int = 5,
        leave: bool = True,
    ):
        """
        Args:
            interrupts:
                {ARG_TRACKER_INTERRUPT}
                The default value `None` updates the progress bar approximately every
                (real) second.
            fancy (bool):
                Flag determining whether a fancy progress bar should be used in jupyter
                notebooks (if :mod:`ipywidgets` is installed)
            ndigits (int):
                The number of digits after the decimal point that are shown maximally.
            leave (bool):
                Whether to leave the progress bar after the simulation has finished
                (default: True)
        """
        if interrupts is None:
            interrupts = RealtimeInterrupts(duration=1)  # print every second by default

        super().__init__(interrupts=interrupts)
        self.fancy = fancy
        self.ndigits = ndigits
        self.leave = leave

    def initialize(self, field: FieldBase, info: InfoDict | None = None) -> float:
        pass

    def handle(self, field: FieldBase, t: float) -> None:
        pass

    def finalize(self, info: InfoDict | None = None) -> None:
        pass

    def __del__(self):
        if hasattr(self, "progress_bar") and not self.progress_bar.disable:
            self.progress_bar.close()


class PrintTracker(TrackerBase):

    name = "print"

    @fill_in_docstring
    def __init__(self, interrupts: InterruptData = 1, stream: IO[str] = sys.stdout):
        """

        Args:
            interrupts:
                {ARG_TRACKER_INTERRUPT}
            stream:
                The stream used for printing
        """
        super().__init__(interrupts=interrupts)
        self.stream = stream

    def handle(self, field: FieldBase, t: float) -> None:
        pass


class PlotTracker(TransformedTrackerBase):

    @fill_in_docstring
    def __init__(
        self,
        interrupts: InterruptData = 1,
        *,
        title: str | Callable = "Time: {time:g}",
        output_file: str | None = None,
        movie: str | Path | Movie | None = None,
        show: bool | None = None,
        tight_layout: bool = False,
        max_fps: float = math.inf,
        plot_args: dict[str, Any] | None = None,
        transformation: TransformationType = None,
    ):
        """
        Args:
            interrupts:
                {ARG_TRACKER_INTERRUPT}
            title (str or callable):
                Title text of the figure. If this is a string, it is shown with a
                potential placeholder named `time` being replaced by the current
                simulation time. Conversely, if `title` is a function, it is called with
                the current (potentially transformed) state and the time as arguments.
                This function is expected to return a string.
            output_file (str, optional):
                Specifies a single image file, which is updated periodically, so that
                the progress can be monitored (e.g. on a compute cluster)
            movie (str or :class:`~pde.visualization.movies.Movie`):
                Create a movie. If a filename is given, all frames are written to this
                file in the format deduced from the extension after the simulation ran.
                If a :class:`~pde.visualization.movies.Movie` is supplied, frames are
                appended to the instance.
            show (bool, optional):
                Determines whether the plot is shown while the simulation is running. If
                set to `None`, the images are only shown if neither `output_file` nor
                `movie` is set, otherwise they are kept hidden. Note that showing the
                plot can slow down a simulation severely.
            tight_layout (bool):
                Determines whether :func:`~matplotlib.pyplot.tight_layout` is used.
            max_fps (float):
                Determines the maximal rate (frames per second) at which the plots are
                updated in real time during the simulation. Some plots are skipped if
                the tracker receives data at a higher rate. A larger value (e.g.,
                `math.inf`) can be used to ensure every frame is drawn, which might
                penalizes the overall performance.
            plot_args (dict):
                Extra arguments supplied to the plot call. For example, this can be used
                to specify axes ranges when a single panel is shown. For instance, the
                value :code:`{'ax_style': {'ylim': (0, 1)}}` enforces the y-axis to lie
                between 0 and 1.
            transformation (callable, optional):
                A function that transforms the current state into a new field or field
                collection, which is then plotted. This allows to show derived
                quantities of the field during calculations. The argument needs
                to be a callable function taking 1 or 2 arguments. The first argument
                always is the current field, while the optional second argument is the
                associated time.

        Note:
            If an instance of :class:`~pde.visualization.movies.Movie` is given as the
            `movie` argument, it can happen that the movie is not written to the file
            when the simulation ends. This is because, the movie could still be extended
            by appending frames. To write the movie to a file call its
            :meth:`~pde.visualization.movies.Movie.save` method. Beside adding frames
            before and after the simulation, an explicit movie object can also be used
            to adjust the output. For instance, the following example code creates a
            movie with a framerate of 15, a resolution of 200 dpi, and a bitrate of 6000
            kilobits per second:

            .. code-block:: python

                movie = Movie("movie.mp4", framerate=15, dpi=200, bitrate=6000)
                eq.solve(..., tracker=PlotTracker(1, movie=movie))
                movie.save()
        """
        from ..visualization.movies import Movie

        super().__init__(interrupts=interrupts, transformation=transformation)
        self.title = title
        self.output_file = output_file
        self.tight_layout = tight_layout
        self.max_fps = max_fps

        self.plot_args = {} if plot_args is None else plot_args.copy()
        self.plot_args["action"] = "none"

        if movie is None:
            self.movie: Movie | None = None
            self._save_movie = False

        elif isinstance(movie, Movie):
            self.movie = movie
            self._save_movie = False

        elif isinstance(movie, (str, Path)):
            self.movie = Movie(filename=str(movie))
            self._save_movie = True

        else:
            msg = f"Unknown type of `movie`: {movie.__class__.__name__}"
            raise TypeError(msg)

        self._write_images = self._save_movie or self.output_file
        if show is None:
            self.show = not self._write_images
        else:
            self.show = show

    def initialize(self, state: FieldBase, info: InfoDict | None = None) -> float:
        pass

    def handle(self, state: FieldBase, t: float) -> None:
        pass

    def finalize(self, info: InfoDict | None = None) -> None:
        pass


class LivePlotTracker(PlotTracker):

    name = "plot"

    @fill_in_docstring
    def __init__(
        self,
        interrupts: InterruptData = "0:03",
        *,
        show: bool = True,
        max_fps: float = 2,
        **kwargs,
    ):
        """
        Args:
            interrupts:
                {ARG_TRACKER_INTERRUPT}
            title (str or callable):
                Title text of the figure. If this is a string, it is shown with a
                potential placeholder named `time` being replaced by the current
                simulation time. Conversely, if `title` is a function, it is called with
                the current (potentially transformed) state and the time as arguments.
                This function is expected to return a string.
            output_file (str, optional):
                Specifies a single image file, which is updated periodically, so
                that the progress can be monitored (e.g. on a compute cluster)
            output_folder (str, optional):
                Specifies a folder to which all images are written. The files
                will have names with increasing numbers.
            movie_file (str, optional):
                Specifies a filename to which a movie of all the frames is
                written after the simulation.
            show (bool, optional):
                Determines whether the plot is shown while the simulation is
                running. If `False`, the files are created in the background.
                This option can slow down a simulation severely.
            max_fps (float):
                Determines the maximal rate (frames per second) at which the plots are
                updated. Some plots are skipped if the tracker receives data at a higher
                rate. A larger value (e.g., `math.inf`) can be used to ensure every
                frame is drawn, which might penalizes the overall performance.
            plot_args (dict):
                Extra arguments supplied to the plot call. For example, this can
                be used to specify axes ranges when a single panel is shown. For
                instance, the value `{'ax_style': {'ylim': (0, 1)}}` enforces
                the y-axis to lie between 0 and 1.
            transformation (callable, optional):
                A function that transforms the current state into a new field or field
                collection, which is then plotted. This allows to show derived
                quantities of the field during calculations. The argument needs
                to be a callable function taking 1 or 2 arguments. The first argument
                always is the current field, while the optional second argument is the
                associated time.
        """
        super().__init__(interrupts=interrupts, show=show, max_fps=max_fps, **kwargs)


class DataTracker(CallbackTracker):

    @fill_in_docstring
    def __init__(
        self,
        func: Callable,
        interrupts: InterruptData = 1,
        *,
        filename: str | None = None,
    ):
        """
        Args:
            func:
                The function to call periodically. The function signature
                should be `(state)` or `(state, time)`, where `state` contains
                the current state as an instance of
                :class:`~pde.fields.FieldBase` and `time` is a
                float value indicating the current time. Note that only a view
                of the state is supplied, implying that a copy needs to be made
                if the data should be stored.
                Typical return values of the function are either a single
                number, a numpy array, a list of number, or a dictionary to
                return multiple numbers with assigned labels.
            interrupts:
                {ARG_TRACKER_INTERRUPT}
            filename (str):
                A path to a file to which the data is written at the end of the
                tracking. The data format will be determined by the extension
                of the filename. '.pickle' indicates a python pickle file
                storing a tuple `(self.times, self.data)`, whereas any other
                data format requires :mod:`pandas`.
        """
        super().__init__(func=func, interrupts=interrupts)
        self.filename = filename
        self.times: list[float] = []
        self.data: list[Any] = []

    def handle(self, field: FieldBase, t: float) -> None:
        pass

    def finalize(self, info: InfoDict | None = None) -> None:
        pass

    @property
    def dataframe(self) -> pandas.DataFrame:
        pass

    def to_file(self, filename: str, **kwargs):
        pass


class SteadyStateTracker(TrackerBase):

    name = "steady_state"

    progress_bar_format = (
        "Convergence: {percentage:3.0f}%|{bar}| [{elapsed}<{remaining}]"
    )
    """Determines the format of the progress bar shown when `progress = True`"""

    @fill_in_docstring
    def __init__(
        self,
        interrupts: InterruptData | None = None,
        atol: float = 1e-8,
        rtol: float = 1e-5,
        *,
        progress: bool = False,
        evolution_rate: Callable[[NumericArray, float], NumericArray] | None = None,
    ):
        """
        Args:
            interrupts:
                {ARG_TRACKER_INTERRUPT}
                The default value `None` checks for the steady state approximately every
                (real) second.
            atol (float):
                Absolute tolerance that must be reached to abort the simulation
            rtol (float):
                Relative tolerance that must be reached to abort the simulation
            progress (bool):
                Flag indicating whether the progress towards convergence is shown
                graphically during the simulation
            evolution_rate (callable):
                Function to evaluate the current evolution rate. If omitted, the
                evolution rate is estimate from the change in the state variable, which
                can be less accurate. A suitable form of the function is returned by
                `eq.make_pde_rhs(state, backend="numpy")` when `eq` is the PDE class.
        """
        if interrupts is None:
            interrupts = RealtimeInterrupts(duration=1)
        super().__init__(interrupts=interrupts)
        self.atol = atol
        self.rtol = rtol
        self.evolution_rate = evolution_rate
        self.progress = progress and module_available("tqdm")

        self._progress_bar: Any = None
        self._pbar_offset: float = 0  # required for calculating progress
        self._last_data: NumericArray | None = None
        self._last_time: float | None = None
        self._best_rate_max: float | None = None

    def handle(self, field: FieldBase, t: float) -> None:
        pass


class WalltimeTracker(TrackerBase):

    @fill_in_docstring
    def __init__(self, interrupts: InterruptData = 1):
        """
        Args:
            interrupts:
                {ARG_TRACKER_INTERRUPT}
        """
        super().__init__(interrupts=interrupts)
        self.start_time = time.monotonic()
        self.data: list[tuple[float, float]] = []

    def initialize(self, field, info):
        pass

    def handle(self, field, t) -> None:
        pass


class MaxRuntimeTracker(TrackerBase):

    @fill_in_docstring
    def __init__(self, max_runtime: Real | str, interrupts: InterruptData = 1):
        """
        Args:
            max_runtime (float or str):
                The maximal runtime of the simulation. If the runtime is exceeded, the
                simulation is interrupted. Values can be either given as a number
                (interpreted as seconds) or as a string, which is then parsed using the
                function :func:`~pde.tools.parse_duration.parse_duration`.
            interrupts:
                {ARG_TRACKER_INTERRUPT}
        """
        super().__init__(interrupts=interrupts)

        try:
            self.max_runtime = float(max_runtime)
        except ValueError:
            td = parse_duration(str(max_runtime))
            self.max_runtime = td.total_seconds()

    def initialize(self, field: FieldBase, info: InfoDict | None = None) -> float:
        pass

    def handle(self, field: FieldBase, t: float) -> None:
        pass


class RuntimeTracker(MaxRuntimeTracker):
    def __init__(self, *args, **kwargs):
        warnings.warn(
            "'RuntimeTracker' class was renamed to MaxRuntimeTracker",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(*args, **kwargs)


class ConsistencyTracker(TrackerBase):

    name = "consistency"

    @fill_in_docstring
    def __init__(self, interrupts: InterruptData | None = None):
        """
        Args:
            interrupts:
                {ARG_TRACKER_INTERRUPT}
                The default value `None` checks for consistency approximately every
                (real) second.
        """
        if interrupts is None:
            interrupts = RealtimeInterrupts(duration=1)
        super().__init__(interrupts=interrupts)

    def handle(self, field: FieldBase, t: float) -> None:
        pass


class MaterialConservationTracker(TrackerBase):

    name = "material_conservation"

    @fill_in_docstring
    def __init__(
        self, interrupts: InterruptData = 1, atol: float = 1e-4, rtol: float = 1e-4
    ):
        """
        Args:
            interrupts:
                {ARG_TRACKER_INTERRUPT}
            atol (float):
                Absolute tolerance for amount deviations
            rtol (float):
                Relative tolerance for amount deviations
        """
        super().__init__(interrupts=interrupts)
        self.atol = atol
        self.rtol = rtol

    def initialize(self, field: FieldBase, info: InfoDict | None = None) -> float:
        pass

    def handle(self, field: FieldBase, t: float) -> None:
        pass


__all__ = [
    "CallbackTracker",
    "ConsistencyTracker",
    "DataTracker",
    "LivePlotTracker",
    "MaterialConservationTracker",
    "MaxRuntimeTracker",
    "PlotTracker",
    "PrintTracker",
    "ProgressTracker",
    "SteadyStateTracker",
    "WalltimeTracker",
]

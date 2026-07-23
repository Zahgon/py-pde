
from __future__ import annotations

import contextlib
import logging
import multiprocessing as mp
import platform
import queue
import signal
import time
from typing import TYPE_CHECKING, Any

from ..tools.docstrings import fill_in_docstring
from ..tools.plotting import napari_add_layers
from .base import InfoDict, TrackerBase

if TYPE_CHECKING:
    from ..fields.base import FieldBase
    from .interrupts import InterruptData


def napari_process(
    data_channel: mp.Queue,
    initial_data: dict[str, dict[str, Any]],
    t_initial: float | None = None,
    viewer_args: dict[str, Any] | None = None,
):
    pass


class NapariViewer:

    def __init__(self, state: FieldBase, t_initial: float | None = None):
        """
        Args:
            state (:class:`pde.fields.base.FieldBase`): The initial state to be shown
            t_initial (float): The initial time. If `None`, no time will be shown.
        """
        self._logger = logging.getLogger(__name__)

        if platform.system() == "Darwin":
            context: mp.context.BaseContext = mp.get_context("spawn")
        else:
            context = mp.get_context()

        self.data_channel = context.Queue()
        initial_data = state._get_napari_data()
        viewer_args = {
            "axis_labels": state.grid.axes,
            "ndisplay": 3 if state.grid.dim >= 3 else 2,
        }
        args = (self.data_channel, initial_data, t_initial, viewer_args)

        self.proc = context.Process(target=napari_process, args=args)  # type: ignore

        try:
            self.proc.start()
        except RuntimeError:
            print()
            print("=" * 80)
            print(
                "It looks as if the main program did not use the multiprocessing "
                "safe-guard, which is necessary on some platforms. Please protect the "
                "main code of your program in the following way:"
            )
            print()
            print("    if __name__ == '__main__':")
            print("        code ...")
            print()
            print("The interactive Napari viewer could not be launched.")
            print("=" * 80)
            print()
            self._logger.exception("Could not launch napari process")

    def update(self, state: FieldBase, t: float):
        """Update the state in the napari viewer.

        Args:
            state (:class:`pde.fields.base.FieldBase`): The new state
            t (float): Current time
        """
        if self.proc.is_alive():
            try:
                data = (state._get_napari_data(), t)
                self.data_channel.put(("update", data), block=False)
            except queue.Full:
                pass  # could not write data
        else:
            with contextlib.suppress(queue.Empty):
                self.data_channel.get(block=False)

    def close(self, force: bool = True):
        """Closes the napari process.

        Args:
            force (bool):
                Whether to force closing of the napari program. If this is `False`, this
                method blocks until the user closes napari manually.
        """
        if self.proc.is_alive() and force:
            with contextlib.suppress(RuntimeError):
                self.data_channel.put(("close", None))

        self.data_channel.close()
        self.data_channel.join_thread()

        if self.proc.is_alive():
            self.proc.join()


class InteractivePlotTracker(TrackerBase):

    name = "interactive"

    @fill_in_docstring
    def __init__(
        self,
        interrupts: InterruptData = "0:01",
        *,
        close: bool = True,
        show_time: bool = False,
    ):
        """
        Args:
            interrupts:
                {ARG_TRACKER_INTERRUPT}
            close (bool):
                Flag indicating whether the napari window is closed automatically at the
                end of the simulation. If `False`, the tracker blocks when `finalize` is
                called until the user closes napari manually.
            show_time (bool):
                Whether to indicate the time
        """
        super().__init__(interrupts=interrupts)
        self.close = close
        self.show_time = show_time

    def initialize(self, state: FieldBase, info: InfoDict | None = None) -> float:
        pass

    def handle(self, state: FieldBase, t: float) -> None:
        pass

    def finalize(self, info: InfoDict | None = None) -> None:
        pass

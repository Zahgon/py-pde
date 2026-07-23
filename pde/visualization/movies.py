
from __future__ import annotations

import pathlib
import warnings
from typing import TYPE_CHECKING, Any

from typing_extensions import Self

from ..tools.docstrings import fill_in_docstring
from ..tools.output import display_progress
from .plotting import ScalarFieldPlot, ScaleData

if TYPE_CHECKING:
    from ..storage.base import StorageBase


class Movie:

    def __init__(
        self,
        filename: str,
        framerate: float = 30,
        dpi: float | None = None,
        **kwargs,
    ):
        r"""
        Args:
            filename (str):
                The filename where the movie is stored. The suffix of this path
                also determines the default movie codec.
            framerate (float):
                The number of frames per second, which determines how fast the
                movie will appear to run.
            dpi (float):
                The resolution of the resulting movie. The default value is controlled
                by :mod:`matplotlib` and is usually set to 100.
            **kwargs:
                Additional parameters are used to initialize
                :class:`matplotlib.animation.FFMpegWriter`. Here, we can for instance
                set the bit rate of the resulting video using the `bitrate` parameter.
        """
        self.filename = str(filename)
        self.framerate = framerate
        self.dpi = dpi
        self.kwargs = kwargs

        if not self.is_available():
            msg = (
                "FFMpegWriter is not available. This is most likely because a suitable "
                "installation of FFMpeg was not found. See ffmpeg.org for how to "
                "install it properly on your system."
            )
            raise RuntimeError(msg)

        folder = pathlib.Path(self.filename).parent
        if not folder.exists() or not folder.is_dir():
            msg = f"Folder `{folder}` does not exist"
            raise OSError(msg)

        self._writer = None

    @classmethod
    def is_available(cls) -> bool:
        """Check whether the movie infrastructure is available.

        Returns:
            bool: True if movies can be created
        """
        from matplotlib.animation import FFMpegWriter

        return FFMpegWriter.isAvailable()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc_value, exc_tb):
        self._end()
        return False

    def _end(self):
        pass

    def add_figure(self, fig=None):
        pass

    def save(self):
        pass


@fill_in_docstring
def movie_scalar(
    storage: StorageBase,
    filename: str,
    scale: ScaleData = "automatic",
    extras: dict[str, Any] | None = None,
    progress: bool = True,
    tight: bool = False,
    show: bool = True,
) -> None:
    pass


@fill_in_docstring
def movie_multiple(
    storage: StorageBase,
    filename: str,
    quantities=None,
    scale: ScaleData = "automatic",
    progress: bool = True,
) -> None:
    pass


def movie(
    storage: StorageBase,
    filename: str,
    *,
    progress: bool = True,
    show_time: bool = True,
    plot_args: dict[str, Any] | None = None,
    movie_args: dict[str, Any] | None = None,
) -> None:
    pass

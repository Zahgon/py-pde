
from __future__ import annotations

import logging
import math
import time
import warnings
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from ..fields import FieldCollection
from ..fields.base import FieldBase
from ..tools.docstrings import fill_in_docstring
from ..tools.misc import module_available
from ..tools.output import display_progress
from ..tools.plotting import (
    PlotReference,
    napari_add_layers,
    napari_viewer,
    plot_on_axes,
    plot_on_figure,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..fields.datafield_base import DataFieldBase
    from ..storage.base import StorageBase
    from ..tools.typing import NumericArray

_logger = logging.getLogger(__name__)
ScaleData = str | float | tuple[float, float]


def _add_horizontal_colorbar(im, ax, num_loc: int = 5) -> None:
    pass


def extract_field(
    fields: FieldBase,
    source: None | int | Callable = None,
    check_rank: int | None = None,
) -> DataFieldBase:
    """Extracts a single field from a possible collection.

    Args:
        fields (:class:`~pde.fields.FieldBase`):
            The field from which data is extracted
        source (int, callable, or None, optional):
            Determines how a field is extracted from `fields`. If `None`,
            `fields` is passed as is, assuming it is already a scalar field.
            This works for the simple, standard case where only a single
            :class:`~pde.fields.scalar.ScalarField` is treated. Alternatively,
            `source` can be an integer, indicating which field is extracted from
            an instance of :class:`~pde.fields.FieldCollection`.
            Lastly, `source` can be a function that takes `fields` as an
            argument and returns the desired field.
        check_rank (int, optional):
            Can be given to check whether the extracted field has the correct
            rank (0 = ScalarField, 1 = VectorField, ...).

    Returns:
        :class:`~pde.fields.DataFieldBase`: The extracted field
    """
    if source is None:
        field = fields
    elif callable(source):
        field = source(fields)
    else:
        if isinstance(fields, FieldCollection):
            field = fields[source]
        else:
            msg = (
                f"Cannot extract component {source} from instance of "
                f"{fields.__class__.__name__}"
            )
            raise TypeError(msg)

    if isinstance(field, FieldCollection):
        msg = "Extract field is a collection"
        raise TypeError(msg)

    if check_rank is not None and field.rank != check_rank:  # type: ignore
        msg = f"Rank of extracted field is not {check_rank}"
        raise RuntimeError(msg)

    return field  # type: ignore


class ScalarFieldPlot:

    @fill_in_docstring
    def __init__(
        self,
        fields: FieldBase,
        quantities=None,
        scale: ScaleData = "automatic",
        fig=None,
        title: str | None = None,
        tight: bool = False,
        show: bool = True,
    ):
        """
        Args:
            fields (:class:`~pde.fields.base.FieldBase`):
                Collection of fields
            quantities:
                {ARG_PLOT_QUANTITIES}
            scale (str, float, tuple of float):
                {ARG_PLOT_SCALE}
            fig (:class:`matplotlib.figure.Figure):
                Figure to be used for plotting. If `None`, a new figure is
                created.
            title (str, optional):
                Title of the plot.
            tight (bool):
                Whether to call :func:`matplotlib.pyplot.tight_layout`. This
                affects the layout of all plot elements.
            show (bool):
                Flag determining whether to show a plot. If `False`, the plot is
                kept in the background, which can be useful if it only needs to
                be written to a file.
        """
        self.grid = fields.grid
        self.quantities = self._prepare_quantities(fields, quantities, scale=scale)
        self.show = show

        try:
            from ipywidgets import Output
        except ImportError:
            ipython_plot = False
        else:
            ipython_plot = self.show

        if ipython_plot:
            from IPython.display import display

            self._ipython_out = Output()
            with self._ipython_out:
                self._initialize(fields, scale, fig, title, tight)
            display(self._ipython_out)

        else:
            self._ipython_out = None
            self._initialize(fields, scale, fig, title, tight)

        if self.show:
            self._show()

    @classmethod
    @fill_in_docstring
    def from_storage(
        cls,
        storage: StorageBase,
        quantities=None,
        scale: ScaleData = "automatic",
        tight: bool = False,
        show: bool = True,
    ) -> ScalarFieldPlot:
        pass

    @staticmethod
    @fill_in_docstring
    def _prepare_quantities(
        fields: FieldBase, quantities, scale: ScaleData = "automatic"
    ) -> list[list[dict[str, Any]]]:
        pass

    def __del__(self):
        try:
            if hasattr(self, "fig") and self.fig:
                import matplotlib.pyplot as plt

                plt.close(self.fig)
        except Exception:
            pass  # can occur when shutting down python interpreter

    @fill_in_docstring
    def _initialize(
        self,
        fields: FieldBase,
        scale: ScaleData = "automatic",
        fig=None,
        title: str | None = None,
        tight: bool = False,
    ):
        pass

    def _update_data(self, fields: FieldBase, title: str | None = None) -> None:
        """Update the fields in the current plot.

        Args:
            fields (:class:`~pde.fields.base.FieldBase`):
                The field or field collection of which the defined quantities
                are shown.
            title (str, optional):
                The title of this view. If `None`, the current title is not
                changed.
        """
        if not isinstance(fields, FieldBase):
            msg = "`fields` must be of type FieldBase"
            raise TypeError(msg)

        if title:
            self.sup_title.set_text(title)

        for i, panel_row in enumerate(self.quantities):
            for j, panel in enumerate(panel_row):
                field = extract_field(fields, panel.get("source"))
                img_data = field.get_image_data()

                img = self.images[i][j]
                img.set_data(img_data["data"])
                vmin, vmax = img._default_vmin_vmax
                if vmin is None:
                    vmin = img_data["data"].min()
                if vmax is None:
                    vmax = img_data["data"].max()
                img.set_clim(vmin, vmax)

    def _show(self):
        """Show the updated plot."""
        if self._ipython_out:
            from IPython.display import clear_output, display

            with self._ipython_out:
                clear_output(wait=True)
                display(self.fig)

            time.sleep(0.01)

        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                import matplotlib.pyplot as plt

                plt.pause(0.01)

    def update(self, fields: FieldBase, title: str | None = None) -> None:
        """Update the plot with the given fields.

        Args:
            fields:
                The field or field collection of which the defined quantities
                are shown.
            title (str, optional):
                The title of this view. If `None`, the current title is not
                changed.
        """
        self._update_data(fields, title)
        if self.show:
            self._show()

    def savefig(self, path: str, **kwargs):
        """Save plot to file.

        Args:
            path (str):
                The path to the file where the image is written. The file
                extension determines the image format
            **kwargs:
                Additional arguments are forwarded to
                :meth:`matplotlib.figure.Figure.savefig`.
        """
        self.fig.savefig(path, **kwargs)

    def make_movie(
        self, storage: StorageBase, filename: str, progress: bool = True
    ) -> None:
        pass


@plot_on_axes()
@fill_in_docstring
def plot_magnitudes(
    storage: StorageBase, quantities=None, ax=None, **kwargs
) -> PlotReference:
    pass


def _plot_kymograph(
    img_data: dict[str, Any],
    ax,
    colorbar: bool = True,
    transpose: bool = False,
    **kwargs,
) -> PlotReference:
    pass


@plot_on_axes()
def plot_kymograph(
    storage: StorageBase,
    field_index: int | None = None,
    scalar: str = "auto",
    extract: str = "auto",
    colorbar: bool = True,
    transpose: bool = False,
    ax=None,
    **kwargs,
) -> PlotReference:
    pass


@plot_on_figure()
def plot_kymographs(
    storage: StorageBase,
    scalar: str = "auto",
    extract: str = "auto",
    colorbar: bool = True,
    transpose: bool = False,
    resize_fig: bool = True,
    fig=None,
    **kwargs,
) -> list[PlotReference]:
    pass


def plot_interactive(
    storage: StorageBase,
    time_scaling: Literal["exact", "scaled"] = "exact",
    viewer_args: dict[str, Any] | None = None,
    **kwargs,
):
    pass

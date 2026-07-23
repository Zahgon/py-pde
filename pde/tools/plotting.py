
from __future__ import annotations

import contextlib
import functools
import logging
import sys
import warnings
from typing import TYPE_CHECKING, Any, Literal

from ..tools.docstrings import replace_in_docstring

if TYPE_CHECKING:
    from collections.abc import Generator

    import matplotlib.cm
    import matplotlib.figure as mpl_figure
    import napari

    from ..grids.base import GridBase


_logger = logging.getLogger(__name__)
""":class:`logging.Logger`: Logger for plotting module."""


def add_scaled_colorbar(
    axes_image: matplotlib.cm.ScalarMappable,
    ax=None,
    aspect: float = 20,
    pad_fraction: float = 0.5,
    label: str = "",
    **kwargs,
):
    """Add a vertical color bar to an image plot.

    The height of the colorbar is now adjusted to the plot, so that the width
    determined by `aspect` is now given relative to the height. Moreover, the
    gap between the colorbar and the plot is now given in units of the fraction
    of the width by `pad_fraction`.

    Inspired by https://stackoverflow.com/a/33505522/932593

    Args:
        axes_image (:class:`matplotlib.cm.ScalarMappable`):
            Mappable object, e.g., returned from :meth:`matplotlib.pyplot.imshow`
        ax (:class:`matplotlib.axes.Axes`):
            The current figure axes from which space is taken for the colorbar. If
            omitted, the axes in which the `axes_image` is shown is taken.
        aspect (float):
            The target aspect ratio of the colorbar
        pad_fraction (float):
            Width of the gap between colorbar and image
        label (str):
            Set a label for the colorbar
        **kwargs:
            Additional parameters are passed to colorbar call

    Returns:
        :class:`~matplotlib.colorbar.Colorbar`: The resulting Colorbar object
    """
    import matplotlib.pyplot as plt
    from mpl_toolkits import axes_grid1

    class _AxesXY(axes_grid1.axes_size._Base):

        def __init__(self, axes, aspect=1.0):
            self._axes = axes
            self._aspect = aspect

        def get_size(self, renderer):
            pass

    if ax is None:
        ax = axes_image.axes  # type: ignore

    divider = axes_grid1.make_axes_locatable(ax)
    width = _AxesXY(ax, aspect=1.0 / aspect)
    pad = axes_grid1.axes_size.Fraction(pad_fraction, width)
    cax = divider.append_axes("right", size=width, pad=pad)

    cbar = ax.figure.colorbar(axes_image, cax=cax, **kwargs)

    with contextlib.suppress(AttributeError):
        cax.get_xaxis().get_major_formatter().set_useOffset(False)
    with contextlib.suppress(AttributeError):
        cax.get_yaxis().get_major_formatter().set_useOffset(False)

    if label:
        cbar.set_label(label)

    plt.sca(ax)  # ensure that the colorbar is not set as the current axes

    return cbar


class nested_plotting_check:

    _is_plotting = False  # class variable keeping track of nesting

    def __init__(self) -> None:
        self.is_nested = None  # determines whether the this context is nested

    def __enter__(self):
        self.is_nested = self.__class__._is_plotting
        self.__class__._is_plotting = True
        return not self.is_nested

    def __exit__(self, *exc):
        if not self.is_nested:
            self.__class__._is_plotting = False


@contextlib.contextmanager
def disable_interactive():
    pass


class PlotReference:

    __slots__ = ["ax", "element", "parameters"]

    def __init__(self, ax, element: Any, parameters: dict[str, Any] | None = None):
        """
        Args:
            ax (:class:`matplotlib.axes.Axes`): The axes of the element
            element (:class:`matplotlib.artist.Artist`): The actual element
            parameters (dict): Parameters to recreate the plot element
        """
        self.ax = ax
        self.element = element
        self.parameters = {} if parameters is None else parameters


PlotActionType = Literal["auto", "close", "none", "sca", "show"]


def plot_on_axes(wrapped=None, update_method=None):
    """Decorator for a plot method or function that uses a single axes.

    This decorator adds typical options for creating plots that fill a single axes.
    These options are available via keyword arguments. To avoid redundancy in describing
    these options in the docstring, the placeholder `{PLOT_ARGS}` can be added to the
    docstring of the wrapped function or method and will be replaced by the appropriate
    text. Note that the decorator can be used on both functions and methods.

    Example:
        The following example illustrates how this decorator can be used to implement
        plotting for a given class. In particular, supplying the `update_method` will
        allow efficient dynamical plotting::

            class State:
                def __init__(self) -> None:
                    self.data = np.arange(8)

                def _update_plot(self, reference):
                    reference.element.set_ydata(self.data)

                @plot_on_axes(update_method="_update_plot")
                def plot(self, ax):
                    (line,) = ax.plot(np.arange(8), self.data)
                    return PlotReference(ax, line)


            @plot_on_axes
            def make_plot(ax):
                ax.plot(...)

        When `update_method` is absent, the method can still be used for plotting, but
        dynamic updating, e.g., by :class:`pde.trackers.PlotTracker`, is not possible.

    Args:
        wrapped (callable):
            Function to be wrapped
        update_method (callable or str):
            Method to call to update the plot. The argument of the new
            method will be the result of the initial call of the wrapped
            method.
    """
    if wrapped is None:
        return functools.partial(plot_on_axes, update_method=update_method)

    def wrapper(
        *args,
        title: str | None = None,
        filename: str | None = None,
        action: PlotActionType = "auto",
        ax_style: dict[str, Any] | None = None,
        fig_style: dict[str, Any] | None = None,
        ax=None,
        **kwargs,
    ):
        pass

    import inspect

    sig_wrapped = inspect.signature(wrapped)
    parameters = tuple(
        arg
        for name, arg in sig_wrapped.parameters.items()
        if name != "kwargs" and name != "ax"
    )

    sig_wrapper = inspect.signature(wrapper)
    parameters += tuple(sig_wrapper.parameters.values())
    wrapper.__signature__ = sig_wrapped.replace(parameters=parameters)

    wrapper.__name__ = wrapped.__name__
    wrapper.__module__ = wrapped.__module__
    wrapper.__dict__.update(wrapped.__dict__)

    if wrapped.__doc__:
        plot_args_text = wrapper.__doc__.split("\n")
        plot_args_text = "\n".join(plot_args_text[2:])
        replace_in_docstring(
            wrapper, "{PLOT_ARGS}", plot_args_text, docstring=wrapped.__doc__
        )

    wrapper.mpl_class = "axes"
    wrapper.update_method = update_method

    return wrapper


def plot_on_figure(wrapped=None, update_method=None):
    """Decorator for a plot method or function that fills an entire figure.

    This decorator adds typical options for creating plots that fill an entire figure.
    This decorator adds typical options for creating plots that fill a single axes.
    These options are available via keyword arguments. To avoid redundancy in describing
    these options in the docstring, the placeholder `{PLOT_ARGS}` can be added to the
    docstring of the wrapped function or method and will be replaced by the appropriate
    text. Note that the decorator can be used on both functions and methods.

    Example:
        The following example illustrates how this decorator can be used to
        implement plotting for a given class. In particular, supplying the
        `update_method` will allow efficient dynamical plotting::

            class State:
                def __init__(self) -> None:
                    self.data = np.random.random((2, 8))

                def _update_plot(self, reference):
                    ref1, ref2 = reference
                    ref1.element.set_ydata(self.data[0])
                    ref2.element.set_ydata(self.data[1])

                @plot_on_figure(update_method="_update_plot")
                def plot(self, fig):
                    ax1, ax2 = fig.subplots(1, 2)
                    (l1,) = ax1.plot(np.arange(8), self.data[0])
                    (l2,) = ax2.plot(np.arange(8), self.data[1])
                    return [PlotReference(ax1, l1), PlotReference(ax2, l2)]


            @plot_on_figure
            def make_plot(fig): ...


        When `update_method` is not supplied, the method can still be used for
        plotting, but dynamic updating, e.g., by
        :class:`pde.trackers.PlotTracker`, is not possible.


    Args:
        wrapped (callable):
            Function to be wrapped
        update_method (callable or str):
            Method to call to update the plot. The argument of the new
            method will be the result of the initial call of the wrapped
            method.
    """
    if wrapped is None:
        return functools.partial(plot_on_figure, update_method=update_method)

    def wrapper(
        *args,
        title: str | None = None,
        constrained_layout: bool = True,
        filename: str | None = None,
        action: PlotActionType = "auto",
        fig_style: dict[str, Any] | None = None,
        fig=None,
        **kwargs,
    ):
        pass

    import inspect

    sig_wrapped = inspect.signature(wrapped)
    parameters = tuple(
        arg
        for name, arg in sig_wrapped.parameters.items()
        if name != "kwargs" and name != "fig"
    )

    sig_wrapper = inspect.signature(wrapper)
    parameters += tuple(sig_wrapper.parameters.values())
    wrapper.__signature__ = sig_wrapped.replace(parameters=parameters)

    wrapper.__name__ = wrapped.__name__
    wrapper.__module__ = wrapped.__module__
    wrapper.__dict__.update(wrapped.__dict__)

    if wrapped.__doc__:
        plot_args_text = wrapper.__doc__.split("\n")
        plot_args_text = "\n".join(plot_args_text[2:])
        replace_in_docstring(
            wrapper, "{PLOT_ARGS}", plot_args_text, docstring=wrapped.__doc__
        )

    wrapper.mpl_class = "figure"
    wrapper.update_method = update_method

    return wrapper


class PlottingContextBase:

    supports_update: bool = True
    """Flag indicating whether the context supports that plots can be updated with out
    redrawing the entire plot."""

    _logger = _logger

    fig: mpl_figure.Figure | None

    def __init__(self, title: str | None = None, show: bool = True):
        """
        Args:
            title (str): The shown in the plot
            show (bool): Flag determining whether plots are actually shown
        """
        self.title = title
        self.show = show

        self.initial_plot = True
        self.fig = None
        self._logger.info("Initialize %s", self.__class__.__name__)

    def __enter__(self):
        if self.fig is not None:
            import matplotlib.pyplot as plt

            self.fig = plt.figure(self.fig.number)

    def __exit__(self, *exc):
        if self.initial_plot or not self.supports_update:
            import matplotlib.pyplot as plt

            self.fig = plt.gcf()
            if len(self.fig.axes) == 0:
                msg = "Plot figure does not contain axes"
                raise RuntimeError(msg)

            if len(self.fig.axes) == 1:
                self._title = plt.title(self.title)

            else:
                self._title = plt.suptitle(self.title)

            self.initial_plot = False

        else:
            self._title.set_text(self.title)

    def close(self):
        """Close the plot."""
        if self.fig is not None:
            import matplotlib.pyplot as plt

            plt.close(self.fig)


class BasicPlottingContext(PlottingContextBase):

    def __init__(self, fig_or_ax=None, title: str | None = None, show: bool = True):
        """
        Args:
            fig_or_ax:
                If axes are given, they are used. If a figure is given, it is
                set as active.
            title (str):
                The title shown in the plot
            show (bool):
                Flag determining whether plots are actually shown
        """
        import matplotlib.axes as mpl_axes
        import matplotlib.figure as mpl_figure

        super().__init__(title=title, show=show)

        if isinstance(fig_or_ax, mpl_axes.Axes):
            self.fig = fig_or_ax.get_figure(root=True)
        elif isinstance(fig_or_ax, mpl_figure.Figure):
            self.fig = fig_or_ax

    def __exit__(self, *exc):
        super().__exit__(*exc)
        if self.show:
            self.fig.canvas.draw()  # required for display in nbagg backend
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                import matplotlib.pyplot as plt

                plt.pause(1e-3)


class JupyterPlottingContext(PlottingContextBase):

    supports_update = False
    """Flag indicating whether the context supports that plots can be updated with out
    redrawing the entire plot.

    The jupyter backend (`inline`) requires
    replotting of the entire figure, so an update is not supported.
    """

    def __enter__(self):
        from IPython.display import display
        from ipywidgets import Output

        if self.initial_plot:
            import matplotlib.pyplot as plt

            plt.close("all")

            self._ipython_out = Output()

            if self.show:
                display(self._ipython_out)

        self._ipython_out.__enter__()

    def __exit__(self, *exc):
        import matplotlib.pyplot as plt

        super().__exit__(*exc)

        if self.show:
            plt.show()  # show the figure to make sure it can be captured
        self._ipython_out.clear_output(wait=True)

        self._ipython_out.__exit__(*exc)

        plt.close(self.fig)

    def close(self):
        """Close the plot."""
        super().close()
        with contextlib.suppress(Exception):
            self._ipython_out.close()


def get_plotting_context(
    context=None, title: str | None = None, show: bool = True
) -> PlottingContextBase:
    """Returns a suitable plotting context.

    Args:
        context:
            An instance of :class:`PlottingContextBase` or an instance of
            :class:`matplotlib.axes.Axes` or :class:`matplotlib.figure.Figure` to
            determine where the plotting will happen. If omitted, the context is
            determined automatically.
        title (str):
            The title shown in the plot
        show (bool):
            Determines whether the plot is shown while the simulation is running. If
            `False`, the files are created in the background.

    Returns:
        :class:`PlottingContextBase`: The plotting context
    """
    import matplotlib as mpl
    import matplotlib.axes as mpl_axes
    import matplotlib.figure as mpl_figure

    if context is None:

        if "backend_inline" in mpl.get_backend():
            try:
                from IPython.display import display  # noqa: F401
                from ipywidgets import Output  # noqa: F401
            except ImportError:
                context_class: type[PlottingContextBase] = BasicPlottingContext
            else:
                context_class = JupyterPlottingContext

        else:
            context_class = BasicPlottingContext

        return context_class(title=title, show=show)

    if isinstance(context, PlottingContextBase):
        context.title = title
        context.show = show
        return context

    if isinstance(context, (mpl_axes.Axes, mpl_figure.Figure)):
        return BasicPlottingContext(fig_or_ax=context, title=title, show=show)

    msg = f"Unknown plotting context `{context}`"
    raise RuntimeError(msg)


def in_ipython() -> bool:
    pass


@contextlib.contextmanager
def napari_viewer(
    grid: GridBase, run: bool | None = None, close: bool = False, **kwargs
) -> Generator[napari.viewer.Viewer]:
    pass


def napari_add_layers(
    viewer: napari.viewer.Viewer, layers_data: dict[str, dict[str, Any]]
):
    pass

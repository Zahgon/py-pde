
from __future__ import annotations

import sys
from abc import ABCMeta, abstractmethod

import tqdm


def get_progress_bar_class(fancy: bool = True):
    """Returns a class that behaves as progress bar.

    This either uses classes from the optional `tqdm` package or a simple version that
    writes dots to stderr, if the class it not available.

    Args:
        fancy (bool):
            Flag determining whether a fancy progress bar should be used in jupyter
            notebooks (if :mod:`ipywidgets` is installed)
    """
    if fancy:
        try:
            import ipywidgets  # noqa: F401
        except ImportError:
            progress_bar_class = tqdm.tqdm
        else:
            from tqdm.auto import tqdm as progress_bar_class  # type: ignore
    else:
        progress_bar_class = tqdm.tqdm

    return progress_bar_class


def display_progress(iterator, total=None, enabled=True, **kwargs):
    r"""Displays a progress bar when iterating.

    Args:
        iterator (iter): The iterator
        total (int): Total number of steps
        enabled (bool): Flag determining whether the progress is display
        **kwargs: All extra arguments are forwarded to the progress bar class

    Returns:
        A class that behaves as the original iterator, but shows the progress
        alongside iteration.
    """
    if not enabled:
        return iterator

    return get_progress_bar_class()(iterator, total=total, **kwargs)


class OutputBase(metaclass=ABCMeta):

    @abstractmethod
    def __call__(self, line: str):
        """Add a line of text.

        Args:
            line (str): The text line
        """

    @abstractmethod
    def show(self):
        """Shows the actual text."""


class BasicOutput(OutputBase):

    def __init__(self, stream=sys.stdout):
        """
        Args:
            stream: The stream where the lines are written
        """
        self.stream = stream

    def __call__(self, line: str):
        self.stream.write(line + "\n")

    def show(self):
        self.stream.flush()


class JupyterOutput(OutputBase):

    def __init__(self, header: str = "", footer: str = ""):
        """
        Args:
            header (str): The html code written before all lines
            footer (str): The html code written after all lines
        """
        self.header = header
        self.footer = footer
        self.lines: list[str] = []

    def __call__(self, line: str):
        self.lines.append(line)

    def show(self):
        try:
            from IPython.display import HTML, display
        except ImportError:
            print("\n".join(self.lines), file=sys.stderr)
        else:
            html = self.header + "".join(self.lines) + self.footer
            display(HTML(html))


def in_jupyter_notebook() -> bool:
    pass

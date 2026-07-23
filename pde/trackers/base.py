
from __future__ import annotations

import logging
import math
import warnings
from abc import ABCMeta, abstractmethod
from collections.abc import Callable, Sequence
from typing import Any, Union

from ..fields.base import FieldBase
from ..tools.docstrings import fill_in_docstring
from ..tools.misc import module_available
from .interrupts import InterruptData, parse_interrupt

_base_logger = logging.getLogger(__name__.rsplit(".", 1)[0])
""":class:`logging.Logger`: Base logger for trackers."""

InfoDict = dict[str, Any] | None
TrackerDataType = Union["TrackerBase", str]


class FinishedSimulation(StopIteration):
    pass


class TrackerBase(metaclass=ABCMeta):

    _logger: logging.Logger
    _subclasses: dict[str, type[TrackerBase]] = {}  # all inheriting classes

    @fill_in_docstring
    def __init__(self, interrupts: InterruptData = 1):
        """
        Args:
            interrupts:
                {ARG_TRACKER_INTERRUPT}
        """
        self.interrupt = parse_interrupt(interrupts)

    def __init_subclass__(cls, **kwargs):
        """Initialize class-level attributes of subclasses."""
        super().__init_subclass__(**kwargs)

        cls._logger = _base_logger.getChild(cls.__qualname__)

        if hasattr(cls, "name"):
            assert cls.name != "auto"
            cls._subclasses[cls.name] = cls

    @classmethod
    def from_data(cls, data: TrackerDataType, **kwargs) -> TrackerBase:
        """Create tracker class from given data.

        Args:
            data (str or TrackerBase): Data describing the tracker
            **kwargs: Additional keyword arguments passed to the tracker constructor

        Returns:
            :class:`TrackerBase`: An instance representing the tracker
        """
        if isinstance(data, TrackerBase):
            return data
        if isinstance(data, str):
            try:
                tracker_cls = cls._subclasses[data]
            except KeyError as err:
                trackers = sorted(cls._subclasses)
                msg = f"Tracker `{data}` is not in {trackers}"
                raise ValueError(msg) from err
            return tracker_cls(**kwargs)
        msg = f"Unsupported tracker format: `{data}`."
        raise ValueError(msg)

    def initialize(self, field: FieldBase, info: InfoDict | None = None) -> float:
        pass

    @abstractmethod
    def handle(self, field: FieldBase, t: float) -> None:
        """Handle data supplied to this tracker.

        Args:
            field (:class:`~pde.fields.FieldBase`):
                The current state of the simulation
            t (float):
                The associated time
        """

    def finalize(self, info: InfoDict | None = None) -> None:
        """Finalize the tracker, supplying additional information.

        Args:
            info (dict):
                Extra information from the simulation
        """


TransformationType = Callable[[FieldBase, float], FieldBase] | None


class TransformedTrackerBase(TrackerBase):

    @fill_in_docstring
    def __init__(
        self,
        interrupts: InterruptData = 1,
        *,
        transformation: TransformationType = None,
    ):
        """
        Args:
            interrupts:
                {ARG_TRACKER_INTERRUPT}
            transformation (callable, optional):
                A function that transforms the current state into a new field or field
                collection, which is then used in the tracker. This allows to process
                derived quantities of the field during calculations. The argument needs
                to be a callable function taking 1 or 2 arguments. The first argument
                always is the current field, while the optional second argument is the
                associated time.
        """
        super().__init__(interrupts=interrupts)
        if transformation is not None and not callable(transformation):
            msg = "`transformation` must be callable"
            raise TypeError(msg)
        self.transformation = transformation
        self._emitted_type_warning = False

    def _transform(self, field: FieldBase, t: float) -> FieldBase:
        pass


TrackerCollectionDataType = Sequence[TrackerDataType] | TrackerDataType | None


class TrackerCollection:

    tracker_action_times: list[float]
    """list: Times at which the trackers need to be handled next """
    time_next_action: float
    """float: The time of the next interrupt of the simulation """

    def __init__(self, trackers: list[TrackerBase] | None = None):
        """
        Args:
            trackers: List of trackers that are to be handled.
        """
        if trackers is None:
            self.trackers: list[TrackerBase] = []
        elif not hasattr(trackers, "__iter__"):
            msg = f"`trackers` must be a list of trackers, not {trackers}"
            raise ValueError(msg)
        else:
            self.trackers = trackers

        self.tracker_action_times = []
        self.time_next_action = math.inf

    def __len__(self) -> int:
        """Returns the number of trackers in the collection."""
        return len(self.trackers)

    @classmethod
    def from_data(cls, data: TrackerCollectionDataType, **kwargs) -> TrackerCollection:
        """Create tracker collection from given data.

        Args:
            data: Data describing the tracker collection
            **kwargs: Additional keyword arguments passed to tracker constructors

        Returns:
            :class:`TrackerCollection`:
            An instance representing the tracker collection
        """
        if data == "auto":
            if module_available("tqdm"):
                data = ("progress", "consistency")
            else:
                data = "consistency"

        if data is None:
            trackers: list[TrackerBase] = []
        elif isinstance(data, TrackerCollection):
            trackers = data.trackers
        elif isinstance(data, TrackerBase):
            trackers = [data]
        elif isinstance(data, str):
            trackers = [TrackerBase.from_data(data, **kwargs)]
        elif isinstance(data, (list, tuple)):
            trackers, interrupt_ids = [], set()
            for tracker in data:
                if tracker is not None:
                    tracker_obj = TrackerBase.from_data(tracker)
                    if id(tracker_obj.interrupt) in interrupt_ids:
                        tracker_obj.interrupt = tracker_obj.interrupt.copy()
                    interrupt_ids.add(id(tracker_obj.interrupt))
                    trackers.append(tracker_obj)
        else:
            msg = f"Cannot initialize trackers from class `{data.__class__}`"
            raise TypeError(msg)

        return cls(trackers)

    def initialize(self, field: FieldBase, info: InfoDict | None = None) -> float:
        pass

    def handle(self, state: FieldBase, t: float, atol: float = 1.0e-8) -> float:
        pass

    def finalize(self, info: InfoDict | None = None) -> None:
        pass


def get_named_trackers() -> dict[str, type[TrackerBase]]:
    pass


def registered_trackers() -> dict[str, type[TrackerBase]]:
    """Returns all trackers that are currently registered.

    Returns:
        dict: a dictionary with the names of the trackers and the associated class
    """
    return {
        name: cls
        for name, cls in TrackerBase._subclasses.items()
        if not (name.endswith("Base"))
    }


__all__ = [
    "FinishedSimulation",
    "TrackerBase",
    "TrackerCollection",
    "TransformedTrackerBase",
    "registered_trackers",
]

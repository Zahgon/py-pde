
from __future__ import annotations

import itertools
import logging
import warnings
from collections.abc import Callable, Iterator, Sequence
from typing import TYPE_CHECKING, Any, Union

from ... import config
from ..base import GridBase, PeriodicityError
from .axis import BoundaryAxisBase, BoundaryPairData, get_boundary_axis
from .local import BCBase, BCDataError, BoundaryData

if TYPE_CHECKING:
    from ...tools.typing import GhostCellSetter, NumericArray

_logger = logging.getLogger(__name__)
""":class:`logging.Logger`: Logger instance."""

BoundariesData = Union[
    BoundaryPairData, Sequence[BoundaryPairData], Callable, "BoundariesBase"
]

BC_LOCAL_KEYS = ["type", "value", *list(BCBase._conditions)]


def _is_local_bc_data(data: dict[str, Any]) -> bool:
    """Tries to identify whether data specifies a local boundary condition.

    Args:
        data (dict): The data to check
    """
    return any(key in data for key in BC_LOCAL_KEYS)


class BoundariesBase:

    grid: GridBase
    """:class:`~pde.grids.base.GridBase`: Grid on which boundaries are defined."""
    rank: int
    """int: The tensorial rank of the field for this boundary condition."""

    def set_ghost_cells(self, data_full: NumericArray, *, args=None) -> None:
        """Set the ghost cells for all boundaries.

        Args:
            data_full (:class:`~numpy.ndarray`):
                The full field data including ghost points
            args:
                Additional arguments that might be supported by special boundary
                conditions.
        """
        raise NotImplementedError

    @classmethod
    def from_data(cls, data, grid: GridBase, rank: int = 0, **kwargs) -> BoundariesBase:
        r"""Creates all boundaries from given data.

        Args:
            data (str or dict or callable):
                Data that describes the boundaries. If this is a callable, we create
                :class:`~pde.grids.boundaries.axes.BoundariesSetter`. In all other
                cases :class:`~pde.grids.boundaries.axes.BoundariesList` is created and
                `data` can either be string denoting a specific boundary condition
                applied to all sides or a dictionary with detailed information.
            grid (:class:`~pde.grids.base.GridBase`):
                The grid with which the boundary condition is associated
            rank (int):
                The tensorial rank of the field for this boundary condition
            **kwargs:
                In some cases additional data can be specified or is even required.
        """
        if isinstance(data, BoundariesBase):
            return data.__class__.from_data(data, grid=grid, rank=rank, **kwargs)

        if callable(data):
            return BoundariesSetter.from_data(data, grid=grid, rank=rank)
        return BoundariesList.from_data(data, grid=grid, rank=rank, **kwargs)

    @classmethod
    def get_help(cls) -> str:
        """Return information on how boundary conditions can be set."""
        return (
            'Boundary conditions for each axis are set using a dictionary: {"x": bc_x, '
            '"y-": bc_y_lower, "y+": bc_y_upper}. If the associated axis is periodic, '
            'the boundary condition needs to be set to "periodic". Otherwise, '
            + BCBase.get_help()
        )


class BoundariesList(BoundariesBase):

    def __init__(self, boundaries: list[BoundaryAxisBase]):
        """Initialize with a list of boundaries.

        Args:
            boundaries (list): List of boundary axis conditions
        """
        if len(boundaries) == 0:
            msg = "List of boundaries must not be empty"
            raise BCDataError(msg)

        self.grid = boundaries[0].grid
        self.rank = boundaries[0].rank

        if len(boundaries) != self.grid.num_axes:
            msg = f"Need boundary conditions for {self.grid.num_axes} axes"
            raise BCDataError(msg)

        for axis, boundary in enumerate(boundaries):
            if boundary.grid != self.grid:
                grids = ", ".join(str(b.grid) for b in boundaries)
                msg = f"BoundariesList are not defined on the same grid: [{grids}]"
                raise BCDataError(msg)
            if boundary.rank != self.rank:
                ranks = ", ".join(str(b.rank) for b in boundaries)
                msg = f"BoundariesList are not defined with the same rank: [{ranks}]"
                raise BCDataError(msg)
            if boundary.axis != axis:
                msg = "BoundariesList need to be ordered like the respective axes"
                raise BCDataError(msg)
            if boundary.periodic != self.grid.periodic[axis]:
                msg = (
                    "Periodicity specified in the boundaries conditions is not "
                    f"compatible with the grid ({boundary.periodic} != "
                    f"{self.grid.periodic[axis]} for axis {axis})"
                )
                raise PeriodicityError(msg)

        self._axes: list[BoundaryAxisBase] = boundaries

    @classmethod
    def _parse_from_dict(
        cls, data: dict[str, Any], *, grid: GridBase, rank: int = 0, **kwargs
    ) -> list[BoundaryAxisBase]:
        """Creates all boundaries from given data in dictionary format.

        Args:
            data (dict):
                Data that describes the boundaries using a dictionary.
            grid (:class:`~pde.grids.base.GridBase`):
                The grid with which the boundary condition is associated
            rank (int):
                The tensorial rank of the field for this boundary condition
            **kwargs:
                Additional keyword arguments (unused)
        """
        if config["boundaries.accept_lists"] and ("low" in data or "high" in data):
            warnings.warn(
                "Deprecated format for boundary conditions. " + cls.get_help(),
                DeprecationWarning,
                stacklevel=2,
            )
            return [
                get_boundary_axis(grid, i, data, rank=rank)
                for i in range(grid.num_axes)
            ]

        if _is_local_bc_data(data):
            return [
                get_boundary_axis(grid, i, data, rank=rank)
                for i in range(grid.num_axes)
            ]

        data = data.copy()  #  we want to modify this dictionary
        bc_all = data.pop("*", None)
        bc_data = [[bc_all, bc_all] for _ in range(grid.num_axes)]
        bc_seen = [[False, False] for _ in range(grid.num_axes)]

        for pattern, repl in grid.c._axes_alt_repl.items():  # iterate replacements
            for ext in ["", "-", "+"]:  # iterate all variants
                if pattern + ext in data:
                    if repl + ext in data:
                        msg = f"Key `{repl + ext}` is specified twice"
                        raise KeyError(msg)
                    data[repl + ext] = data.pop(pattern + ext)

        for ax, ax_name in enumerate(grid.axes):
            if bc_axes := data.pop(ax_name, None):
                bc_data[ax] = [bc_axes, bc_axes]

            if bc_lower := data.pop(ax_name + "-", None):
                bc_data[ax][0] = bc_lower
                bc_seen[ax][0] = True
            if bc_upper := data.pop(ax_name + "+", None):
                bc_data[ax][1] = bc_upper
                bc_seen[ax][1] = True

        for name, (ax, upper) in grid.boundary_names.items():
            if bc := data.pop(name, None):
                if bc_seen[ax][upper]:
                    _logger.warning("Duplicate BC data for axis %s%s", ax, "-+"[upper])
                bc_data[ax][upper] = bc
                bc_seen[ax][upper] = True

        if data:
            _logger.warning("Didn't use BC data from %s", list(data))
        bcs_unspecified = []
        for ax, bc_ax in enumerate(bc_data):
            for i, bc_side in enumerate(bc_ax):
                if bc_side is None:
                    bcs_unspecified.append(grid.axes[ax] + "-+"[i])
        if bcs_unspecified:
            _logger.warning("Didn't specified BCs for %s", bcs_unspecified)

        _logger.debug("Parsed BCs as %s", bc_data)
        bcs = [
            get_boundary_axis(grid, i, tuple(boundary), rank=rank)
            for i, boundary in enumerate(bc_data)
        ]
        return bcs

    @classmethod
    def from_data(  # type: ignore
        cls, data, *, grid: GridBase, rank: int = 0, **kwargs
    ) -> BoundariesList:
        """Creates all boundaries from given data.

        Args:
            data (str or dict):
                Data that describes the boundaries. This should either be a string
                naming a boundary condition or a dictionary with detailed information.
            grid (:class:`~pde.grids.base.GridBase`):
                The grid with which the boundary condition is associated
            rank (int):
                The tensorial rank of the field for this boundary condition
            **kwargs:
                Additional keyword arguments (unused)
        """
        if isinstance(data, BoundariesList):
            if data.grid._mesh is not None:
                msg = "Cannot create MPI subgrid BC from data"
                raise ValueError(msg)

            if data.grid != grid:
                msg = (
                    "The grid of the supplied boundary condition is incompatible with "
                    f"the current grid ({data.grid!r} != {grid!r})"
                )
                raise ValueError(msg)
            data.check_value_rank(rank)
            return data

        if isinstance(data, BoundariesBase):
            msg = (
                "Can only use type `BoundariesList`. Use `BoundariesBase.from_data` "
                "for more general data."
            )
            raise TypeError(msg)

        if isinstance(data, str):

            if data.startswith("auto_periodic_"):
                bc = data[len("auto_periodic_") :]
                bcs = [
                    get_boundary_axis(grid, i, "periodic" if per else bc, rank=rank)
                    for i, per in enumerate(grid.periodic)
                ]

            else:
                bcs = [
                    get_boundary_axis(grid, i, data, rank=rank)
                    for i in range(grid.num_axes)
                ]

        elif isinstance(data, dict):

            bcs = cls._parse_from_dict(data, grid=grid, rank=rank)

        elif config["boundaries.accept_lists"] and hasattr(data, "__len__"):
            warnings.warn(
                "Deprecated format for boundary conditions. " + cls.get_help(),
                DeprecationWarning,
                stacklevel=2,
            )
            if len(data) == grid.num_axes:
                bcs = [
                    get_boundary_axis(grid, i, boundary, rank=rank)
                    for i, boundary in enumerate(data)
                ]
            elif grid.num_axes == 1 and len(data) == 2:
                bcs = [get_boundary_axis(grid, 0, data, rank=rank)]
            else:
                raise BCDataError(
                    f"Got {len(data)} boundary conditions, but grid has "
                    f"{grid.num_axes} axes. " + cls.get_help()
                )

        else:
            raise BCDataError(
                f"Unsupported boundary format: `{data}`. " + cls.get_help()
            )

        return BoundariesList(bcs)

    def __str__(self):
        items = ", ".join(str(item) for item in self)
        return f"[{items}]"

    def __len__(self):
        return len(self._axes)

    def __iter__(self) -> Iterator[BoundaryAxisBase]:
        yield from self._axes

    def __eq__(self, other):
        if not isinstance(other, BoundariesList):
            return NotImplemented
        return self.grid == other.grid and self._axes == other._axes

    def __ne__(self, other):
        if not isinstance(other, BoundariesList):
            return NotImplemented
        return self.grid != other.grid or self._axes != other._axes

    @property
    def boundaries(self) -> Iterator[BCBase]:
        """Iterator over all non-periodic boundaries."""
        for boundary_axis in self._axes:  # iterate all axes
            if not boundary_axis.periodic:  # skip periodic axes
                yield from boundary_axis

    def check_value_rank(self, rank: int) -> None:
        """Check whether the values at the boundaries have the correct rank.

        Args:
            rank (int):
                The tensorial rank of the field for this boundary condition

        Throws:
            RuntimeError: if any value does not have rank `rank`
        """
        for b in self._axes:
            b.check_value_rank(rank)

    def copy(self) -> BoundariesList:
        """Create a copy of the current boundaries."""
        return self.__class__([bc.copy() for bc in self._axes])

    @property
    def periodic(self) -> list[bool]:
        pass

    def __getitem__(self, index):
        """Extract specific boundary conditions.

        Args:
            index (int or str):
                Index can either be a number or an axes name, indicating the axes of
                which conditions are returned. Alternatively, `index` can be a named
                boundary whose conditions will then be returned
        """
        if isinstance(index, str):
            if index in self.grid.axes:
                return self._axes[self.grid.axes.index(index)]
            axis, upper = self.grid._get_boundary_index(index)
            return self._axes[axis][upper]

        return self._axes[index]

    def __setitem__(self, index, data) -> None:
        """Set specific boundary conditions.

        Args:
            index (int or str):
                Index can either be a number or an axes name, indicating the axes of
                which conditions are returned. Alternatively, `index` can be a named
                boundary whose conditions will then be returned
            data:
                Data describing the boundary conditions for this axis or side
        """
        if isinstance(index, str):
            if index in self.grid.axes:
                axis = self.grid.axes.index(index)
                self._axes[axis] = get_boundary_axis(
                    grid=self.grid, axis=axis, data=data, rank=self[axis].rank
                )
            else:
                axis, upper = self.grid._get_boundary_index(index)
                self._axes[axis][upper] = data

        else:
            self._axes[index] = data

    def get_mathematical_representation(self, field_name: str = "C") -> str:
        pass

    def set_ghost_cells(
        self, data_full: NumericArray, *, set_corners: bool = False, args=None
    ) -> None:
        """Set the ghost cells for all boundaries.

        Args:
            data_full (:class:`~numpy.ndarray`):
                The full field data including ghost points
            set_corners (bool):
                Determines whether the corner cells are set using interpolation
            args:
                Additional arguments that might be supported by special boundary
                conditions.
        """
        for b in self:
            b.set_ghost_cells(data_full, args=args)

        if set_corners and self.grid.num_axes >= 2:
            d = data_full  # abbreviation
            nxt = [1, -2]  # maps 0 to 1 and -1 to -2 to obtain neighboring cells
            if self.grid.num_axes == 2:
                for i, j in itertools.product([0, -1], [0, -1]):
                    d[..., i, j] = (d[..., nxt[i], j] + d[..., i, nxt[j]]) / 2

            elif self.grid.num_axes == 3:
                for i, j in itertools.product([0, -1], [0, -1]):
                    d[..., :, i, j] = (+d[..., :, nxt[i], j] + d[..., :, i, nxt[j]]) / 2
                    d[..., i, :, j] = (+d[..., nxt[i], :, j] + d[..., i, :, nxt[j]]) / 2
                    d[..., i, j, :] = (+d[..., nxt[i], j, :] + d[..., i, nxt[j], :]) / 2
                for i, j, k in itertools.product(*[[0, -1]] * 3):
                    d[..., i, j, k] = (
                        d[..., nxt[i], j, k]
                        + d[..., i, nxt[j], k]
                        + d[..., i, j, nxt[k]]
                    ) / 3

            elif self.grid.num_axes > 3:
                msg = (
                    f"Can't interpolate corners for grid with {self.grid.num_axes} axes"
                )
                raise NotImplementedError(msg)


class BoundariesSetter(BoundariesBase):

    def __init__(self, setter: GhostCellSetter, grid: GridBase, rank: int = 0):
        self._setter = setter
        self.grid = grid
        self.rank = rank

    @classmethod
    def from_data(
        cls, data, grid: GridBase, rank: int = 0, **kwargs
    ) -> BoundariesSetter:
        """Creates all boundaries from given data.

        Args:
            data (callable):
                Function that sets the ghost cell
            grid (:class:`~pde.grids.base.GridBase`):
                The grid with which the boundary condition is associated
            rank (int):
                The tensorial rank of the field for this boundary condition
            **kwargs:
                Additional keyword arguments (unused)
        """
        if isinstance(data, BoundariesSetter):
            return data

        if isinstance(data, BoundariesBase):
            msg = (
                "Can only use type `BoundariesSetter`. Use `BoundariesBase.from_data` "
                "for more general data."
            )
            raise TypeError(msg)

        return BoundariesSetter(data, grid, rank=rank)

    def set_ghost_cells(self, data_full: NumericArray, *, args=None) -> None:
        """Set the ghost cells for all boundaries.

        Args:
            data_full (:class:`~numpy.ndarray`):
                The full field data including ghost points
            args:
                Additional arguments that might be supported by special boundary
                conditions.
        """
        self._setter(data_full, args=args)


def set_default_bc(
    bc_data: BoundariesData | None, default: BoundaryData
) -> BoundariesData:
    pass

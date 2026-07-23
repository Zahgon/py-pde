
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numba.extending import register_jitable

from ... import BackendBase, get_backend
from ...grids import DomainError, GridBase

if TYPE_CHECKING:
    from collections.abc import Callable

    from ...tools.typing import (
        CellVolume,
        FloatingArray,
        Number,
        NumberOrArray,
        NumericArray,
    )
    from .backend import NumbaBackend


def get_grid_numba_type(grid: GridBase, rank: int = 0) -> str:
    """Return numba type corresponding to a particular grid.

    Args:
        grid (GridBase):
            The grid for which we determine the type
        rank (int):
            The rank of the data stored in the grid

    Returns:
        _type_: _description_
    """
    dim = grid.num_axes + rank
    return "f8[" + ", ".join([":"] * dim) + "]"


def make_cell_volume_getter(
    grid: GridBase, *, flat_index: bool = False, backend: NumbaBackend | None = None
) -> CellVolume:
    pass


def make_interpolation_axis_data(
    grid: GridBase,
    axis: int,
    *,
    with_ghost_cells: bool = False,
    cell_coords: bool = False,
) -> Callable[[float], tuple[int, int, float, float]]:
    pass


def make_single_interpolator(
    grid: GridBase,
    *,
    fill: Number | None = None,
    with_ghost_cells: bool = False,
    cell_coords: bool = False,
    backend: NumbaBackend | None = None,
) -> Callable[[NumericArray, FloatingArray], NumericArray]:
    pass

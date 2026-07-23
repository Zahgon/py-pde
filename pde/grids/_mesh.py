
from __future__ import annotations

import math
from enum import IntEnum
from typing import TYPE_CHECKING, Any, Literal, TypeVar

import numpy as np

from ..fields import FieldCollection
from ..fields.base import FieldBase
from ..fields.datafield_base import DataFieldBase
from ..tools.cache import cached_method
from ..tools.plotting import plot_on_axes
from .boundaries.axes import BoundariesBase, BoundariesList
from .boundaries.axis import BoundaryAxisBase, BoundaryPair
from .boundaries.local import _MPIBC

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..tools.typing import NumericArray
    from .base import GridBase


class MPIFlags(IntEnum):

    field_split = 1  # split full field onto nodes
    field_combine = 2  # combine full field from subfields on nodes
    _boundary_lower = 8  # exchange with lower boundary of node with lower id
    _boundary_upper = 9  # exchange with upper boundary of node with lower id

    @classmethod
    def boundary_lower(cls, my_id: int, other_id: int) -> int:
        pass

    @classmethod
    def boundary_upper(cls, my_id: int, other_id: int) -> int:
        pass


def _get_optimal_decomposition(shape: Sequence[int], mpi_size: int) -> list[int]:
    """Determine optimal decomposition of a grid into several chunks.

    Args:
        shape (list of int):
            Size of each axis of the grid
        mpi_size (int):
            Number of nodes for decomposition

    Results:
        list of int: The number of decompositions of each axis
    """
    shape_arr = np.asarray(shape)
    decomposition = [-1] * len(shape)
    order = np.argsort(shape_arr)
    size_left = mpi_size  # size of axes that have been determined
    for dim_count, dim in enumerate(order):
        shape_left = shape_arr[order[dim_count:]]
        size_undetermined = np.prod(shape_left)
        node_size_estimate = size_undetermined // size_left
        node_axis_len_est = node_size_estimate ** (1 / len(shape_left))
        node_axis_len = max(1, int(np.floor(node_axis_len_est)))
        decomp_axis_est = shape[dim] // node_axis_len
        decomposition[dim] = np.clip(decomp_axis_est, 1, size_left)
        size_left //= decomposition[dim]
    assert np.prod(np.asarray(decomposition)) <= mpi_size
    return decomposition


def _subdivide(num: int, chunks: int) -> NumericArray:
    pass


def _subdivide_along_axis(grid: GridBase, axis: int, chunks: int) -> list[GridBase]:
    pass


TField = TypeVar("TField", bound=FieldBase)
TData = TypeVar("TData")


class GridMesh:

    def __init__(self, basegrid: GridBase, subgrids: Sequence):
        """
        Args:
            basegrid (:class:`~pde.grids.base.GridBase`):
                The grid of the entire domain
            subgrids (nested lists of :class:`~pde.grids.base.GridBase`):
                The nested grids representing the subdivision
        """
        if basegrid._mesh is not None:
            msg = "Cannot subdivide a subgrid further"
            raise ValueError(msg)
        self.basegrid = basegrid
        self.subgrids = np.asarray(subgrids)
        for subgrid in self.subgrids.flat:
            subgrid._mesh = self

        assert basegrid.num_axes == self.subgrids.ndim

    @classmethod
    def from_grid(
        cls, grid: GridBase, decomposition: Literal["auto"] | int | list[int] = "auto"
    ) -> GridMesh:
        pass

    @property
    def num_axes(self) -> int:
        pass

    @property
    def shape(self) -> tuple[int, ...]:
        pass

    def __len__(self) -> int:
        """Total number of subgrids."""
        return self.subgrids.size

    @property
    def current_node(self) -> int:
        pass

    def __getitem__(self, node_id: int | None) -> GridBase:
        """Extract one subgrid from the mesh.

        Args:
            node_id (int):
                Index identifying the subgrid

        Returns:
            :class:`~pde.grids.base.GridBase`: The sub grid of the given cell
        """
        if node_id is None:
            node_id = self.current_node
        return self.subgrids[self._id2idx(node_id)]  # type: ignore

    @property
    def current_grid(self) -> GridBase:
        pass

    def _id2idx(self, node_id: int) -> tuple[int, ...]:
        """Convert linear id into node index.

        Args:
            node_id (int):
                Linear index identifying the node

        Returns:
            tuple: Full index with `num_axes` entries.
        """
        return np.unravel_index(node_id, self.shape)  # type: ignore

    def _idx2id(self, node_idx: Sequence[int]) -> int:
        """Convert node index to linear index.

        Args:
            node_idx (tuple):
                Full index with `num_axes` entries.

        Returns:
            int: Linear index identifying the node
        """
        return np.ravel_multi_index(node_idx, self.shape)  # type: ignore

    @cached_method()
    def _get_data_indices_1d(self, with_ghost_cells: bool = False) -> list[list[slice]]:
        pass

    @cached_method()
    def _get_data_indices(self, with_ghost_cells: bool = False) -> NumericArray:
        pass

    def get_boundary_flag(self, neighbor: int, upper: bool) -> int:
        pass

    def get_neighbor(
        self, axis: int, upper: bool, *, node_id: int | None = None
    ) -> int | None:
        """Get node id of the neighbor along the given axis and direction.

        Args:
            axis (int):
                The axis of the grid
            upper (bool):
                Flag deciding which boundary to consider
            node_id (int):
                The ID of the considered node. Derived from MPI.rank() if omitted.

        Returns:
            int: The id of the neighboring node
        """
        size = self.shape[axis]
        if size == 1:
            return None  # there are no other nodes along this axis

        if node_id is None:
            node_id = self.current_node

        idx = list(self._id2idx(node_id))

        if upper:
            if idx[axis] < size - 1:
                idx[axis] = idx[axis] + 1  # proper cell neighbor on upper side
            elif self.basegrid.periodic[axis]:
                idx[axis] = 0  # last upper cell, but periodic conditions
            else:
                return None  # no neighbor

        else:
            if idx[axis] > 0:
                idx[axis] = idx[axis] - 1  # proper cell neighbor on lower side
            elif self.basegrid.periodic[axis]:
                idx[axis] = size - 1  # last lower cell, but periodic conditions
            else:
                return None  # no neighbor

        return self._idx2id(idx)

    def extract_field_data(
        self,
        field_data: NumericArray,
        node_id: int | None = None,
        *,
        with_ghost_cells: bool = False,
    ) -> NumericArray:
        pass

    def extract_subfield(
        self,
        field: TField,
        node_id: int | None = None,
        *,
        with_ghost_cells: bool = False,
    ) -> TField:
        pass

    def extract_boundary_conditions(self, bcs_base: BoundariesBase) -> BoundariesList:
        """Extract boundary conditions for current subgrid from global conditions.

        Args:
            bcs_base (:class:`~pde.grids.boundaries.axes.BoundariesBase`):
                The boundary conditions that will be split

        Returns:
            :class:`~pde.grids.boundaries.axes.BoundariesList`: Boundary conditions of
            the subgrid
        """
        if not isinstance(bcs_base, BoundariesList):
            msg = (
                "Simulations parallelized with MPI only work with boundary conditions "
                "based on the `BoundariesList` class, i.e., conditions need to be "
                "specified for each axes separately and cannot be set using a "
                "function globally."
            )
            raise TypeError(msg)

        bcs: list[BoundaryAxisBase] = []
        for axis in range(self.num_axes):
            bcs_axis = []
            for upper in [False, True]:
                bc = bcs_base[axis][upper]
                if self.get_neighbor(axis, upper=upper) is None:
                    bc = bc.to_subgrid(self.current_grid)
                else:
                    bc = _MPIBC(self, axis, upper, rank=bc.rank)
                bcs_axis.append(bc)
            bcs.append(BoundaryPair(*bcs_axis))

        return BoundariesList(bcs)

    def split_field_data_mpi(
        self, field_data: NumericArray, *, with_ghost_cells: bool = False
    ) -> NumericArray:
        pass

    def split_field_mpi(self: GridMesh, field: TField) -> TField:
        pass

    def combine_field_data(
        self,
        subfields: Sequence[NumericArray],
        out: NumericArray | None = None,
        *,
        with_ghost_cells: bool = False,
    ) -> NumericArray:
        pass

    def combine_field_data_mpi(
        self,
        subfield: NumericArray,
        out: NumericArray | None = None,
        *,
        with_ghost_cells: bool = False,
    ) -> NumericArray | None:
        pass

    def broadcast(self, data: TData) -> TData:
        pass

    def gather(self, data: TData) -> list[TData] | None:
        pass

    def scatter(self, data: list[TData] | None) -> TData:
        pass

    def allgather(self, data: TData) -> list[TData]:
        pass

    @plot_on_axes()
    def plot(self, ax, **kwargs) -> None:
        pass

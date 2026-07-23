
from __future__ import annotations

import itertools
from typing import TYPE_CHECKING, Any

import numpy as np

from ..tools.cuboid import Cuboid
from ..tools.plotting import plot_on_axes
from .base import (
    CoordsType,
    DimensionError,
    GridBase,
    _check_shape,
    discretize_interval,
)
from .coordinates import CartesianCoordinates

if TYPE_CHECKING:
    from collections.abc import Generator, Sequence

    from ..tools.typing import FloatingArray, NumericArray


class CartesianGrid(GridBase):

    cuboid: Cuboid

    def __init__(
        self,
        bounds: Sequence[tuple[float, float]],
        shape: int | Sequence[int],
        periodic: bool | Sequence[bool] = False,
    ):
        """
        Args:
            bounds (list of tuple):
                Give the coordinate range for each axis. This should be a tuple of two
                number (lower and upper bound) for each axis. The length of `bounds`
                thus determines the grid dimension.
            shape (list):
                The number of support points for each axis. The length of `shape` needs
                to match the grid dimension.
            periodic (bool or list):
                Specifies which axes possess periodic boundary conditions. This is
                either a list of booleans defining periodicity for each individual axis
                or a single boolean value specifying the same periodicity for all axes.
        """
        bounds_arr: NumericArray = np.array(bounds, ndmin=1, dtype=np.double)
        if bounds_arr.shape == (2,):
            msg = (
                "`bounds with shape (2,) are ambiguous. Either use shape (1, 2) to set "
                "up a 1d system with two bounds or shape (2, 1) for a 2d system with "
                "only the upper bounds specified"
            )
            raise ValueError(msg)

        if bounds_arr.ndim == 1 or bounds_arr.shape[1] == 1:
            bounds_arr = np.atleast_1d(np.squeeze(bounds_arr))
            self.cuboid = Cuboid(np.zeros_like(bounds_arr), bounds_arr, mutable=False)

        elif bounds_arr.ndim == 2 and bounds_arr.shape[1] == 2:
            self.cuboid = Cuboid.from_bounds(bounds_arr, mutable=False)

        else:
            msg = f"Do not know how to interpret shape {bounds_arr.shape} for bounds"
            raise ValueError(msg)

        shape = _check_shape(shape)
        if len(shape) == 1 and self.cuboid.dim > 1:
            shape = (int(shape[0]),) * self.cuboid.dim
        if self.cuboid.dim != len(shape):
            msg = "Dimension of `bounds` and `shape` are not compatible"
            raise DimensionError(msg)
        self._shape = _check_shape(shape)
        self.c = CartesianCoordinates(dim=len(self.shape))

        super().__init__()

        if isinstance(periodic, (bool, np.bool_)):
            self._periodic = [bool(periodic)] * self.dim
        elif len(periodic) != self.dim:
            msg = (
                "Number of axes with specified periodicity does not match grid "
                f"dimension ({len(periodic)} != {self.dim})"
            )
            raise DimensionError(msg)
        else:
            self._periodic = list(periodic)

        p1, p2 = self.cuboid.corners
        axes_coords, discretization = [], []
        for d in range(self.dim):
            c, dc = discretize_interval(p1[d], p2[d], self.shape[d])
            axes_coords.append(c)
            discretization.append(dc)
        self._discretization = np.array(discretization)
        self._axes_coords = tuple(axes_coords)
        self._axes_bounds = tuple(self.cuboid.bounds)

        self.boundary_names = {"left": (0, False), "right": (0, True)}
        if self.num_axes > 1:
            self.boundary_names.update({"bottom": (1, False), "top": (1, True)})
        if self.num_axes > 2:
            self.boundary_names.update({"back": (2, False), "front": (2, True)})

    @property
    def state(self) -> dict[str, Any]:
        pass

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> CartesianGrid:  # type: ignore
        """Create a field from a stored `state`.

        Args:
            state (dict):
                The state from which the grid is reconstructed.

        Returns:
            :class:`CartesianGrid`: the grid re-created from the state data
        """
        state_copy = state.copy()
        obj = cls(
            bounds=state_copy.pop("bounds"),
            shape=state_copy.pop("shape"),
            periodic=state_copy.pop("periodic"),
        )
        if state_copy:
            msg = f"State items {list(state_copy)} were not used"
            raise ValueError(msg)
        return obj

    @classmethod
    def from_bounds(
        cls,
        bounds: Sequence[tuple[float, float]],
        shape: Sequence[int],
        periodic: Sequence[bool],
    ) -> CartesianGrid:
        pass

    @property
    def volume(self) -> float:
        pass

    @property
    def cell_volume_data(self):
        pass

    def iter_mirror_points(
        self, point: NumericArray, with_self: bool = False, only_periodic: bool = True
    ) -> Generator:
        pass

    def get_random_point(
        self,
        *,
        boundary_distance: float = 0,
        coords: CoordsType = "cartesian",
        rng: np.random.Generator | None = None,
    ) -> FloatingArray:
        pass

    def difference_vector(
        self, p1: FloatingArray, p2: FloatingArray, *, coords: CoordsType = "grid"
    ) -> FloatingArray:
        pass

    def get_line_data(
        self, data: NumericArray, extract: str = "auto"
    ) -> dict[str, Any]:
        pass

    def get_image_data(self, data: NumericArray) -> dict[str, Any]:
        if data.shape[-self.dim :] != self.shape:
            msg = (
                f"Shape {data.shape} of the data array is not compatible with grid "
                f"shape {self.shape}"
            )
            raise ValueError(msg)

        if self.dim == 2:
            image_data = data
        elif self.dim == 3:
            image_data = data[:, :, self.shape[-1] // 2]
        else:
            msg = "Creating images is only implemented for 2d and 3d grids"
            raise NotImplementedError(msg)

        extent: list[float] = []
        for c in self.axes_bounds[:2]:
            extent.extend(c)

        return {
            "data": image_data,
            "x": self.axes_coords[0],
            "y": self.axes_coords[1],
            "extent": extent,
            "label_x": self.axes[0],
            "label_y": self.axes[1],
        }

    def get_vector_data(self, data: NumericArray, **kwargs) -> dict[str, Any]:
        if self.dim != 2:
            msg = "Vector data only available for dim==2"
            raise DimensionError(msg)
        if data.shape != (2, *self.shape):
            msg = (
                f"Shape {data.shape} of the data array is not compatible with grid "
                f"shape {self.shape}"
            )
            raise ValueError(msg)

        return {
            "data_x": data[0],
            "data_y": data[1],
            "x": self.axes_coords[0],
            "y": self.axes_coords[1],
            "extent": np.ravel(self.axes_bounds).tolist(),
            "label_x": self.axes[0],
            "label_y": self.axes[1],
        }

    @plot_on_axes()
    def plot(self, ax, **kwargs):
        pass

    def slice(self, indices: Sequence[int]) -> CartesianGrid:
        """Return a subgrid of only the specified axes.

        Args:
            indices (list):
                Indices indicating the axes that are retained in the subgrid

        Returns:
            :class:`CartesianGrid`: The subgrid
        """
        subgrid = self.__class__(
            bounds=[self.axes_bounds[i] for i in indices],
            shape=tuple(self.shape[i] for i in indices),
            periodic=[self.periodic[i] for i in indices],
        )
        subgrid.axes = [self.axes[i] for i in indices]
        return subgrid


class UnitGrid(CartesianGrid):

    def __init__(
        self, shape: int | Sequence[int], periodic: bool | Sequence[bool] = False
    ):
        """
        Args:
            shape (list):
                The number of support points for each axis. The dimension of the grid is
                given by `len(shape)`.
            periodic (bool or list):
                Specifies which axes possess periodic boundary conditions. This is
                either a list of booleans defining periodicity for each individual axis
                or a single boolean value specifying the same periodicity for all axes.
        """
        if isinstance(shape, int):
            shape = [shape]
        super().__init__([(0, s) for s in shape], shape, periodic)
        self.cuboid = Cuboid(np.zeros(self.dim), self.shape)
        self._discretization = np.ones(self.dim)

        self._axes_coords = tuple(np.arange(n) + 0.5 for n in self.shape)
        self._axes_bounds = tuple(self.cuboid.bounds)

    @property
    def state(self) -> dict[str, Any]:
        pass

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> UnitGrid:  # type: ignore
        """Create a field from a stored `state`.

        Args:
            state (dict):
                The state from which the grid is reconstructed.
        """
        state_copy = state.copy()
        obj = cls(shape=state_copy.pop("shape"), periodic=state_copy.pop("periodic"))
        if state_copy:
            msg = f"State items {list(state_copy)} were not used"
            raise ValueError(msg)
        return obj

    def to_cartesian(self) -> CartesianGrid:
        pass

    def slice(self, indices: Sequence[int]) -> UnitGrid:
        """Return a subgrid of only the specified axes.

        Args:
            indices (list):
                Indices indicating the axes that are retained in the subgrid

        Returns:
            :class:`UnitGrid`: The subgrid
        """
        subgrid = self.__class__(
            shape=[self.shape[i] for i in indices],
            periodic=[self.periodic[i] for i in indices],
        )
        subgrid.axes = [self.axes[i] for i in indices]
        return subgrid

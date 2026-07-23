
from __future__ import annotations

from abc import ABCMeta
from typing import Any, Literal, TypeVar

import numpy as np

from ..tools.cache import cached_property
from ..tools.plotting import plot_on_axes
from ..tools.typing import FloatingArray, NumericArray
from .base import CoordsType, GridBase, _check_shape, discretize_interval
from .cartesian import CartesianGrid
from .coordinates import PolarCoordinates, SphericalCoordinates

TNumArr = TypeVar("TNumArr", float, NumericArray)


def volume_from_radius(radius: TNumArr, dim: int) -> TNumArr:
    pass


class SphericalSymGridBase(GridBase, metaclass=ABCMeta):

    _periodic = [False]  # the radial axis is not periodic
    boundary_names = {"inner": (0, False), "outer": (0, True)}

    def __init__(self, radius: float | tuple[float, float], shape: int | tuple[int]):
        r"""
        Args:
            radius (float or tuple of floats):
                Radius :math:`R_\mathrm{outer}` in case a simple float is given. If a
                tuple is supplied it is interpreted as the inner and outer radius,
                :math:`(R_\mathrm{inner}, R_\mathrm{outer})`.
            shape (tuple or int):
                The number :math:`N` of support points along the radial coordinate.
        """
        super().__init__()
        shape_list = _check_shape(shape)
        if len(shape_list) != 1:
            msg = f"`shape` must be a single number, not {shape_list}"
            raise ValueError(msg)
        self._shape: tuple[int] = (int(shape_list[0]),)

        try:
            r_inner, r_outer = radius  # type: ignore
        except TypeError:
            r_inner, r_outer = 0, float(radius)  # type: ignore

        if r_inner < 0:
            msg = "Inner radius must be positive"
            raise ValueError(msg)
        if r_inner >= r_outer:
            msg = "Outer radius must be larger than inner radius"
            raise ValueError(msg)

        rs, dr = discretize_interval(r_inner, r_outer, self.shape[0])

        self._axes_coords = (rs,)
        self._axes_bounds = ((r_inner, r_outer),)
        self._discretization = np.array((dr,))

    @property
    def state(self) -> dict[str, Any]:
        pass

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> SphericalSymGridBase:  # type: ignore
        """Create a field from a stored `state`.

        Args:
            state (dict):
                The state from which the grid is reconstructed.
        """
        state_copy = state.copy()
        obj = cls(radius=state_copy.pop("radius"), shape=state_copy.pop("shape"))
        if state_copy:
            msg = f"State items {list(state_copy)} were not used"
            raise ValueError(msg)
        return obj

    @classmethod
    def from_bounds(  # type: ignore
        cls,
        bounds: tuple[tuple[float, float]],
        shape: tuple[int],
        periodic: tuple[bool],
    ) -> SphericalSymGridBase:
        pass

    @property
    def has_hole(self) -> bool:
        pass

    @property
    def radius(self) -> float | tuple[float, float]:
        pass

    @property
    def volume(self) -> float:
        pass

    @cached_property()
    def cell_volume_data(self) -> tuple[NumericArray]:
        pass

    def get_random_point(
        self,
        *,
        boundary_distance: float = 0,
        avoid_center: bool = False,
        coords: CoordsType = "cartesian",
        rng: np.random.Generator | None = None,
    ) -> FloatingArray:
        pass

    def get_line_data(
        self, data: NumericArray, extract: str = "auto"
    ) -> dict[str, Any]:
        pass

    def get_image_data(
        self,
        data: NumericArray,
        *,
        performance_goal: Literal["speed", "quality"] = "speed",
        fill_value: float = 0,
        masked: bool = True,
    ) -> dict[str, Any]:
        """Return a 2d-image of the data.

        Args:
            data (:class:`~numpy.ndarray`):
                The values at the grid points
            performance_goal (str):
                Determines the method chosen for interpolation. Possible options are
                `speed` and `quality`.
            fill_value (float):
                The value assigned to invalid positions (those inside the hole or
                outside the region).
            masked (bool):
                Whether a :class:`numpy.ma.MaskedArray` is returned for the data instead
                of the normal :class:`~numpy.ndarray`.

        Returns:
            :dict: A dictionary with information about the image, which is  convenient
            for plotting.
        """
        from scipy import interpolate

        _, r_outer = self.axes_bounds[0]
        r_data = self.axes_coords[0]

        if self.has_hole:
            num = int(np.ceil(r_outer / self.discretization[0]))
            x_positive, _ = discretize_interval(0, r_outer, num)
        else:
            x_positive = r_data

        x = np.r_[-x_positive[::-1], x_positive]
        xs, ys = np.meshgrid(x, x, indexing="ij")
        r_img = np.hypot(xs, ys)

        if performance_goal == "speed":
            f = interpolate.interp1d(
                r_data,
                data,  # type: ignore
                copy=False,
                bounds_error=False,
                fill_value=fill_value,
                assume_sorted=True,
            )
            data_int = f(r_img.flat).reshape(r_img.shape)

        elif performance_goal == "quality":
            f = interpolate.Rbf(r_data, data, function="cubic")  # type: ignore
            data_int = f(r_img)

        else:
            msg = f"Performance goal `{performance_goal}` undefined"
            raise ValueError(msg)

        if masked:
            mask = (r_img < r_data[0]) | (r_data[-1] < r_img)
            data_int = np.ma.masked_array(data_int, mask=mask)

        return {
            "data": data_int,
            "x": x,
            "y": x,
            "xs": xs,
            "ys": ys,
            "extent": (-r_outer, r_outer, -r_outer, r_outer),
            "label_x": "x",
            "label_y": "y",
        }

    def get_cartesian_grid(
        self,
        mode: Literal["valid", "inscribed", "full", "circumscribed"] = "valid",
        num: int | None = None,
    ) -> CartesianGrid:
        """Return a Cartesian grid for this spherical one.

        Args:
            mode (str):
                Determines how the grid is determined. Setting it to 'valid' (or
                'inscribed') only returns points that are fully resolved in the
                spherical grid, e.g., the Cartesian grid is inscribed in the sphere.
                Conversely, 'full' (or 'circumscribed') returns all data, so the
                Cartesian grid is circumscribed.
            num (int):
                Number of support points along each axis of the returned grid.

        Returns:
            :class:`pde.grids.cartesian.CartesianGrid`: The requested grid
        """
        if mode == "valid":
            if self.has_hole:
                self._logger.warning("Sphere has holes, so not all points are valid")
            bounds = self.radius / np.sqrt(self.dim)
        elif mode == "inscribed":
            bounds = self.radius / np.sqrt(self.dim)
        elif mode == "full" or mode == "circumscribed":
            bounds = self.radius
        else:
            msg = f"Unsupported mode `{mode}`"
            raise ValueError(msg)

        if num is None:
            num = 2 * round(bounds / self.discretization[0])
        grid_bounds = [(-bounds, bounds)] * self.dim
        return CartesianGrid(grid_bounds, num)

    @plot_on_axes()
    def plot(self, ax, **kwargs):
        pass


class PolarSymGrid(SphericalSymGridBase):

    c = PolarCoordinates()
    _axes_symmetric = (1,)  # the angular axis is not described
    coordinate_constraints = [0, 1]  # axes not described explicitly


class SphericalSymGrid(SphericalSymGridBase):

    c = SphericalCoordinates()
    _axes_symmetric = (1, 2)  # the angular axes are not described
    coordinate_constraints = [0, 1, 2]  # axes not described explicitly

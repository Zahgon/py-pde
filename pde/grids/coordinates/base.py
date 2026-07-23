
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy import integrate, optimize

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from ...tools.typing import FloatingArray


class DimensionError(ValueError):
    pass


class CoordinatesBase:

    dim: int
    """int: spatial dimension of the coordinate system"""
    coordinate_limits: list[tuple[float, float]]
    """list of tuple: the limits of each coordinate axis"""
    axes: list[str]
    """list: name of each coordinate axis"""
    _axes_alt: dict[str, list[str]] = {}
    """dict: maps alternative names for axes to the canonical ones"""

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}()"

    @property
    def _axes_alt_repl(self) -> dict[str, str]:
        pass

    def _pos_to_cart(self, points: FloatingArray) -> FloatingArray:
        raise NotImplementedError

    def pos_to_cart(self, points: FloatingArray, *, axis: int = -1) -> FloatingArray:
        """Convert coordinates to Cartesian coordinates.

        Args:
            points (:class:`~numpy.ndarray`):
                The coordinates of points in the current coordinate system
            axis (int):
                Determines the axis along which the coordinates of the points are given

        Returns:
            :class:`~numpy.ndarray`: Cartesian coordinates of the points
        """
        points = np.atleast_1d(points)
        if points.shape[axis] != self.dim:
            msg = f"Shape {points.shape} cannot denote points"
            raise DimensionError(msg)
        if axis == -1 or axis == self.dim - 1:
            return self._pos_to_cart(points)
        return np.apply_along_axis(self._pos_to_cart, axis, points)

    def _pos_from_cart(self, points: FloatingArray) -> FloatingArray:
        raise NotImplementedError

    def pos_from_cart(self, points: FloatingArray, *, axis: int = -1) -> FloatingArray:
        pass

    def distance(
        self, p1: FloatingArray, p2: FloatingArray, *, axis: int = -1
    ) -> float:
        pass

    def _scale_factors(self, points: FloatingArray) -> FloatingArray:
        pass

    def scale_factors(self, points: FloatingArray) -> FloatingArray:
        pass

    def _mapping_jacobian(self, points: FloatingArray) -> FloatingArray:
        pass

    def mapping_jacobian(self, points: FloatingArray) -> FloatingArray:
        pass

    def _volume_factor(self, points: FloatingArray) -> ArrayLike:
        pass

    def volume_factor(self, points: FloatingArray) -> ArrayLike:
        pass

    def _cell_volume(
        self, c_low: FloatingArray, c_high: FloatingArray
    ) -> FloatingArray:
        pass

    def cell_volume(self, c_low: FloatingArray, c_high: FloatingArray) -> FloatingArray:
        pass

    def metric(self, points: FloatingArray) -> FloatingArray:
        pass

    def _basis_rotation(self, points: FloatingArray) -> FloatingArray:
        raise NotImplementedError

    def basis_rotation(self, points: FloatingArray) -> FloatingArray:
        """Returns rotation matrix rotating basis vectors to Cartesian coordinates.

        Args:
            points (:class:`~numpy.ndarray`):
                Coordinates of the point(s)

        Returns:
            :class:`~numpy.ndarray`: Rotation matrices for all points. The returned
            array has the shape `(dim, dim) + points_shape`, assuming `points` has the
            shape `points_shape + (dim,)`.
        """
        points = np.atleast_1d(points)
        if points.shape[-1] != self.dim:
            msg = f"Shape {points.shape} cannot denote points"
            raise DimensionError(msg)
        return self._basis_rotation(points)

    def vec_to_cart(
        self, points: FloatingArray, components: FloatingArray
    ) -> FloatingArray:
        pass

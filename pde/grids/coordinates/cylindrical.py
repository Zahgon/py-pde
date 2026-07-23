
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .base import CoordinatesBase

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from ...tools.typing import FloatingArray


class CylindricalCoordinates(CoordinatesBase):

    _singleton: CylindricalCoordinates | None = None
    dim = 3
    coordinate_limits = [(0, np.inf), (0, 2 * np.pi), (-np.inf, np.inf)]
    axes = ["r", "φ", "z"]
    _axes_alt = {"φ": ["phi"]}

    def __new__(cls):
        if cls._singleton is None:
            cls._singleton = super().__new__(cls)
        return cls._singleton

    def __eq__(self, other):
        return self.__class__ is other.__class__

    def _pos_to_cart(self, points: FloatingArray) -> FloatingArray:
        r, φ, z = points[..., 0], points[..., 1], points[..., 2]
        x = r * np.cos(φ)
        y = r * np.sin(φ)
        return np.stack((x, y, z), axis=-1)

    def _pos_from_cart(self, points: FloatingArray) -> FloatingArray:
        x, y, z = points[..., 0], points[..., 1], points[..., 2]
        r = np.hypot(x, y)
        φ = np.arctan2(y, x)
        return np.stack((r, φ, z), axis=-1)

    def _mapping_jacobian(self, points: FloatingArray) -> FloatingArray:
        pass

    def _volume_factor(self, points: FloatingArray) -> ArrayLike:
        pass

    def _cell_volume(self, c_low: FloatingArray, c_high: FloatingArray):
        pass

    def _scale_factors(self, points: FloatingArray) -> FloatingArray:
        pass

    def _basis_rotation(self, points: FloatingArray) -> FloatingArray:
        φ = points[..., 1]
        sinφ, cosφ = np.sin(φ), np.cos(φ)
        zero = np.zeros_like(φ)
        return np.array(
            [
                [cosφ, sinφ, zero],
                [-sinφ, cosφ, zero],
                [zero, zero, zero + 1],
            ]
        )

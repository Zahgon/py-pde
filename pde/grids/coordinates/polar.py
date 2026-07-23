
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .base import CoordinatesBase

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from ...tools.typing import FloatingArray


class PolarCoordinates(CoordinatesBase):

    dim = 2
    axes = ["r", "φ"]
    _axes_alt = {"r": ["radius"], "φ": ["phi"]}
    coordinate_limits = [(0, np.inf), (0, 2 * np.pi)]

    _singleton: PolarCoordinates | None = None

    def __new__(cls):
        if cls._singleton is None:
            cls._singleton = super().__new__(cls)
        return cls._singleton

    def __repr__(self) -> str:
        """Return instance as string."""
        return f"{self.__class__.__name__}()"

    def __eq__(self, other):
        return self.__class__ is other.__class__

    def _pos_to_cart(self, points: FloatingArray) -> FloatingArray:
        r, φ = points[..., 0], points[..., 1]
        x = r * np.cos(φ)
        y = r * np.sin(φ)
        return np.stack((x, y), axis=-1)

    def _pos_from_cart(self, points: FloatingArray) -> FloatingArray:
        x, y = points[..., 0], points[..., 1]
        r = np.hypot(x, y)
        φ = np.arctan2(y, x)
        return np.stack((r, φ), axis=-1)

    def _mapping_jacobian(self, points: FloatingArray) -> FloatingArray:
        pass

    def _volume_factor(self, points: FloatingArray) -> ArrayLike:
        pass

    def _cell_volume(
        self, c_low: FloatingArray, c_high: FloatingArray
    ) -> FloatingArray:
        pass

    def _scale_factors(self, points: FloatingArray) -> FloatingArray:
        pass

    def _basis_rotation(self, points: FloatingArray) -> FloatingArray:
        φ = points[..., 1]
        sinφ, cosφ = np.sin(φ), np.cos(φ)
        return np.array([[cosφ, sinφ], [-sinφ, cosφ]])


from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .base import CoordinatesBase

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from ...tools.typing import FloatingArray


class SphericalCoordinates(CoordinatesBase):

    dim = 3
    axes = ["r", "θ", "φ"]
    _axes_alt = {"r": ["radius"], "θ": ["theta"], "φ": ["phi"]}
    coordinate_limits = [(0, np.inf), (0, np.pi), (0, 2 * np.pi)]
    major_axis = 0

    _singleton: SphericalCoordinates | None = None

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
        r, θ, φ = points[..., 0], points[..., 1], points[..., 2]
        rsinθ = r * np.sin(θ)
        x = rsinθ * np.cos(φ)
        y = rsinθ * np.sin(φ)
        z = r * np.cos(θ)
        return np.stack((x, y, z), axis=-1)

    def _pos_from_cart(self, points: FloatingArray) -> FloatingArray:
        x, y, z = points[..., 0], points[..., 1], points[..., 2]
        r = np.linalg.norm(points, axis=-1)
        θ = np.arctan2(np.hypot(x, y), z)
        φ = np.arctan2(y, x)
        return np.stack((r, θ, φ), axis=-1)

    def _mapping_jacobian(self, points: FloatingArray) -> FloatingArray:
        pass

    def _volume_factor(self, points: FloatingArray) -> ArrayLike:
        pass

    def _cell_volume(self, c_low: FloatingArray, c_high: FloatingArray):
        pass

    def _scale_factors(self, points: FloatingArray) -> FloatingArray:
        pass

    def _basis_rotation(self, points: FloatingArray) -> FloatingArray:
        θ, φ = points[..., 1], points[..., 2]
        sinθ, cosθ = np.sin(θ), np.cos(θ)
        sinφ, cosφ = np.sin(φ), np.cos(φ)
        return np.array(
            [
                [cosφ * sinθ, sinφ * sinθ, cosθ],
                [cosφ * cosθ, sinφ * cosθ, -sinθ],
                [-sinφ, cosφ, np.zeros_like(θ)],
            ]
        )

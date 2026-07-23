
from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import torch

from .... import config
from ....grids import GridBase, SphericalSymGrid
from ....tools.docstrings import fill_in_docstring
from ..backend import TorchBackend
from .common import TorchDifferentialOperator

if TYPE_CHECKING:
    import numpy as np
    from torch import Tensor

    from ....grids.boundaries import BoundariesList


@TorchBackend.register_operator(SphericalSymGrid, "laplace", rank_in=0, rank_out=0)
@fill_in_docstring
class SphericalLaplacian(TorchDifferentialOperator):

    rank_in = 0

    def __init__(
        self,
        grid: GridBase,
        bcs: BoundariesList | None,
        *,
        dtype: np.dtype,
        conservative: bool | None = None,
    ):
        """Initialize the Spherical Laplacian operator.

        Args:
            grid (:class:`~pde.grids.base.GridBase`):
                The grid on which the operator acts
            bcs (:class:`~pde.grids.boundaries.axes.BoundariesList` or None):
                The boundary conditions applied to the field. If `None`, no boundary
                conditions are enforced.
            dtype:
                The data type of the field
            conservative (bool):
                Flag indicating whether the Laplace operator should be conservative
                (which results in slightly slower computations). Conservative operators
                ensure mass conservation. If `None`, the value is read from the
                configuration option `operators.conservative_stencil`.
        """
        super().__init__(grid, bcs, dtype=dtype)

        if conservative is None:
            conservative = config["operators.conservative_stencil"]
        self.conservative = conservative

        dr = grid.discretization[0]
        self.dr = dr
        rs = grid.axes_coords[0]
        self.dr_2 = 1 / dr**2
        if self.conservative:
            rl = rs - dr / 2  # inner radii of spherical shells
            rh = rs + dr / 2  # outer radii
            volumes = (rh**3 - rl**3) / 3  # volume of the spherical shells
            self.register_array("factor_l", rl**2 / (dr * volumes))
            self.register_array("factor_h", rh**2 / (dr * volumes))
        else:
            self.register_array("factor", 1 / (rs * dr))

    def forward(self, arr: Tensor, args=None) -> Tensor:
        pass


@TorchBackend.register_operator(SphericalSymGrid, "gradient", rank_in=0, rank_out=1)
@fill_in_docstring
class SphericalGradient(TorchDifferentialOperator):

    rank_in = 0

    def __init__(
        self,
        grid: GridBase,
        bcs: BoundariesList | None,
        *,
        dtype: np.dtype,
        method: Literal["central", "forward", "backward"] = "central",
    ):
        """Initialize the Spherical gradient operator.

        Args:
            grid (:class:`~pde.grids.base.GridBase`):
                The grid on which the operator acts
            bcs (:class:`~pde.grids.boundaries.axes.BoundariesList` or None):
                The boundary conditions applied to the field. If `None`, no boundary
                conditions are enforced.
            dtype:
                The data type of the field
            method (str):
                The method for calculating the derivative. Possible values are
                'central', 'forward', and 'backward'.
        """
        super().__init__(grid, bcs, dtype=dtype)
        self.result_shape = (3, *grid.shape)

        self.method = method
        if method == "central":
            self.scale_r = 0.5 / grid.discretization[0]
        elif method in {"forward", "backward"}:
            self.scale_r = 1 / grid.discretization[0]
        else:
            msg = f"Unknown derivative type `{method}`"
            raise ValueError(msg)

    def forward(self, arr: Tensor, args=None) -> Tensor:
        pass


@TorchBackend.register_operator(
    SphericalSymGrid, "gradient_squared", rank_in=0, rank_out=0
)
@fill_in_docstring
class SphericalGradientSquared(TorchDifferentialOperator):

    rank_in = 0

    def __init__(
        self,
        grid: GridBase,
        bcs: BoundariesList | None,
        *,
        central: bool = True,
        dtype: np.dtype,
    ):
        """Initialize the Spherical gradient squared operator.

        Args:
            grid (:class:`~pde.grids.base.GridBase`):
                The grid on which the operator acts
            bcs (:class:`~pde.grids.boundaries.axes.BoundariesList` or None):
                The boundary conditions applied to the field. If `None`, no boundary
                conditions are enforced.
            central (bool):
                Whether to use central differences. If `False`, forward and backward
                differences are used.
            dtype:
                The data type of the field
        """
        super().__init__(grid, bcs, dtype=dtype)
        self.central = central
        dr = grid.discretization[0]
        if self.central:
            self.scale = 0.25 / dr**2
        else:
            self.scale = 0.5 / dr**2

    def forward(self, arr: Tensor, args=None) -> Tensor:
        pass


@TorchBackend.register_operator(SphericalSymGrid, "divergence", rank_in=1, rank_out=0)
@fill_in_docstring
class SphericalDivergence(TorchDifferentialOperator):

    rank_in = 1

    def __init__(
        self,
        grid: GridBase,
        bcs: BoundariesList | None,
        *,
        dtype: np.dtype,
        conservative: bool | None = None,
        method: Literal["central", "forward", "backward"] = "central",
    ):
        """Initialize the Spherical divergence operator.

        Args:
            grid (:class:`~pde.grids.base.GridBase`):
                The grid on which the operator acts
            bcs (:class:`~pde.grids.boundaries.axes.BoundariesList` or None):
                The boundary conditions applied to the field. If `None`, no boundary
                conditions are enforced.
            dtype:
                The data type of the field
            conservative (bool):
                Flag indicating whether the operator should be conservative (which
                results in slightly slower computations). Conservative operators ensure
                mass conservation. If `None`, the value is read from the configuration
                option `operators.conservative_stencil`.
            method (str):
                The method for calculating the derivative. Possible values are
                'central', 'forward', and 'backward'.
        """
        super().__init__(grid, bcs, dtype=dtype)

        if conservative is None:
            conservative = config["operators.conservative_stencil"]
        self.conservative = conservative
        self.method = method

        dr = self.grid.discretization[0]
        self.dr = dr
        rs = self.grid.axes_coords[0]
        self.register_array("rs", rs)
        self.scale_r = 1 / (2 * dr)

        if self.conservative:
            rl = rs - dr / 2  # inner radii of spherical shells
            rh = rs + dr / 2  # outer radii
            volumes = (rh**3 - rl**3) / 3  # volume of the spherical shells
            self.register_array("factor_l", rl**2 / (2 * volumes))
            self.register_array("factor_h", rh**2 / (2 * volumes))
        else:
            self.register_array("factor", 1 / (rs * dr))

    def forward(self, arr: Tensor, args=None) -> Tensor:
        pass


@TorchBackend.register_operator(
    SphericalSymGrid, "vector_gradient", rank_in=1, rank_out=2
)
@fill_in_docstring
class SphericalVectorGradient(TorchDifferentialOperator):

    rank_in = 1

    def __init__(
        self,
        grid: GridBase,
        bcs: BoundariesList | None,
        *,
        dtype: np.dtype,
        method: Literal["central", "forward", "backward"] = "central",
    ):
        """Initialize the Spherical vector gradient operator.

        Args:
            grid (:class:`~pde.grids.base.GridBase`):
                The grid on which the operator acts
            bcs (:class:`~pde.grids.boundaries.axes.BoundariesList` or None):
                The boundary conditions applied to the field. If `None`, no boundary
                conditions are enforced.
            dtype:
                The data type of the field
            method (str):
                The method for calculating the derivative. Possible values are
                'central', 'forward', and 'backward'.
        """
        super().__init__(grid, bcs, dtype=dtype)

        self.method = method
        rs = grid.axes_coords[0]
        self.result_shape = (3, 3, *grid.shape)
        self.register_array("rs", rs)
        if method == "central":
            self.scale_r = 0.5 / grid.discretization[0]
        elif method in {"forward", "backward"}:
            self.scale_r = 1 / grid.discretization[0]
        else:
            msg = f"Unknown derivative type `{method}`"
            raise ValueError(msg)

    def forward(self, arr: Tensor, args=None) -> Tensor:
        pass


@TorchBackend.register_operator(
    SphericalSymGrid, "tensor_divergence", rank_in=2, rank_out=1
)
@fill_in_docstring
class SphericalTensorDivergence(TorchDifferentialOperator):

    rank_in = 2

    def __init__(
        self,
        grid: GridBase,
        bcs: BoundariesList | None,
        *,
        dtype: np.dtype,
        conservative: bool | None = False,
    ):
        """Initialize the Spherical tensor divergence operator.

        Args:
            grid (:class:`~pde.grids.base.GridBase`):
                The grid on which the operator acts
            bcs (:class:`~pde.grids.boundaries.axes.BoundariesList` or None):
                The boundary conditions applied to the field. If `None`, no boundary
                conditions are enforced.
            dtype:
                The data type of the field
            conservative (bool):
                Flag indicating whether the operator should be conservative (which
                results in slightly slower computations). Conservative operators ensure
                mass conservation. If `None`, the value is read from the configuration
                option `operators.conservative_stencil`.
        """
        super().__init__(grid, bcs, dtype=dtype)

        if conservative is None:
            conservative = config["operators.conservative_stencil"]
        self.conservative = conservative

        rs = grid.axes_coords[0]
        dr = grid.discretization[0]
        self.register_array("rs", rs)
        self.scale_r = 1 / (2 * dr)
        self.result_shape = (3, *grid.shape)

        if self.conservative:
            rl = rs - dr / 2  # inner radii
            rh = rs + dr / 2  # outer radii
            volumes = (rh**3 - rl**3) / 3
            self.register_array("factor_l", rl**2 / (2 * volumes))
            self.register_array("factor_h", rh**2 / (2 * volumes))
            self.register_array("area_factor", (rh**2 - rl**2) / volumes)

    def forward(self, arr: Tensor, args=None) -> Tensor:
        pass


__all__ = [
    "SphericalDivergence",
    "SphericalGradient",
    "SphericalGradientSquared",
    "SphericalLaplacian",
    "SphericalTensorDivergence",
    "SphericalVectorGradient",
]

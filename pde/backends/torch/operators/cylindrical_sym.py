
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ....grids import CylindricalSymGrid, GridBase
from ....tools.docstrings import fill_in_docstring
from ..backend import TorchBackend
from .common import TorchDifferentialOperator

if TYPE_CHECKING:
    import numpy as np
    from torch import Tensor

    from ....grids.boundaries import BoundariesList


@TorchBackend.register_operator(CylindricalSymGrid, "laplace", rank_in=0, rank_out=0)
@fill_in_docstring
class CylindricalLaplacian(TorchDifferentialOperator):

    rank_in = 0

    def __init__(self, grid: GridBase, bcs: BoundariesList | None, *, dtype: np.dtype):
        """Initialize the Cylindrical Laplacian operator.

        Args:
            grid (:class:`~pde.grids.base.GridBase`):
                The grid on which the operator acts
            bcs (:class:`~pde.grids.boundaries.axes.BoundariesList` or None):
                The boundary conditions applied to the field. If `None`, no boundary
                conditions are enforced.
            dtype:
                The data type of the field
        """
        super().__init__(grid, bcs, dtype=dtype)

        dr = grid.discretization[0]
        self.dr_2, self.dz_2 = 1 / grid.discretization**2
        factor_r = 1 / (2 * grid.axes_coords[0] * dr)
        self.register_array("factor_r", factor_r[:, None])

    def forward(self, arr: Tensor, args=None) -> Tensor:
        pass


@TorchBackend.register_operator(CylindricalSymGrid, "gradient", rank_in=0, rank_out=1)
@fill_in_docstring
class CylindricalGradient(TorchDifferentialOperator):

    rank_in = 0

    def __init__(self, grid: GridBase, bcs: BoundariesList | None, *, dtype: np.dtype):
        """Initialize the Cylindrical gradient operator.

        Args:
            grid (:class:`~pde.grids.base.GridBase`):
                The grid on which the operator acts
            bcs (:class:`~pde.grids.boundaries.axes.BoundariesList` or None):
                The boundary conditions applied to the field. If `None`, no boundary
                conditions are enforced.
            dtype:
                The data type of the field
        """
        super().__init__(grid, bcs, dtype=dtype)

        self.result_shape = (3, *grid.shape)
        self.scale_r, self.scale_z = 1 / (2 * grid.discretization)

    def forward(self, arr: Tensor, args=None) -> Tensor:
        pass


@TorchBackend.register_operator(
    CylindricalSymGrid, "gradient_squared", rank_in=0, rank_out=0
)
@fill_in_docstring
class CylindricalGradientSquared(TorchDifferentialOperator):

    rank_in = 0

    def __init__(
        self,
        grid: GridBase,
        bcs: BoundariesList | None,
        *,
        central: bool = True,
        dtype: np.dtype,
    ):
        """Initialize the Cylindrical gradient squared operator.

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
        if self.central:
            self.scale_r, self.scale_z = 0.25 / grid.discretization**2
        else:
            self.scale_r, self.scale_z = 0.5 / grid.discretization**2

    def forward(self, arr: Tensor, args=None) -> Tensor:
        pass


@TorchBackend.register_operator(CylindricalSymGrid, "divergence", rank_in=1, rank_out=0)
@fill_in_docstring
class CylindricalDivergence(TorchDifferentialOperator):

    rank_in = 1

    def __init__(self, grid: GridBase, bcs: BoundariesList | None, *, dtype: np.dtype):
        """Initialize the Cylindrical divergence operator.

        Args:
            grid (:class:`~pde.grids.base.GridBase`):
                The grid on which the operator acts
            bcs (:class:`~pde.grids.boundaries.axes.BoundariesList` or None):
                The boundary conditions applied to the field. If `None`, no boundary
                conditions are enforced.
            dtype:
                The data type of the field
        """
        super().__init__(grid, bcs, dtype=dtype)

        self.scale_r, self.scale_z = 1 / (2 * grid.discretization)
        rs = grid.axes_coords[0]
        self.register_array("rs", rs[:, None])

    def forward(self, arr: Tensor, args=None) -> Tensor:
        pass


@TorchBackend.register_operator(
    CylindricalSymGrid, "vector_gradient", rank_in=1, rank_out=2
)
@fill_in_docstring
class CylindricalVectorGradient(TorchDifferentialOperator):

    rank_in = 1

    def __init__(self, grid: GridBase, bcs: BoundariesList | None, *, dtype: np.dtype):
        """Initialize the Cylindrical vector gradient operator.

        Args:
            grid (:class:`~pde.grids.base.GridBase`):
                The grid on which the operator acts
            bcs (:class:`~pde.grids.boundaries.axes.BoundariesList` or None):
                The boundary conditions applied to the field. If `None`, no boundary
                conditions are enforced.
            dtype:
                The data type of the field
        """
        super().__init__(grid, bcs, dtype=dtype)

        self.scale_r, self.scale_z = 0.5 / grid.discretization
        self.result_shape = (3, 3, *grid.shape)
        rs = grid.axes_coords[0]
        self.register_array("rs", rs[:, None])

    def forward(self, arr: Tensor, args=None) -> Tensor:
        pass


@TorchBackend.register_operator(
    CylindricalSymGrid, "vector_laplace", rank_in=1, rank_out=1
)
@fill_in_docstring
class CylindricalVectorLaplacian(TorchDifferentialOperator):

    rank_in = 1

    def __init__(self, grid: GridBase, bcs: BoundariesList | None, *, dtype: np.dtype):
        """Initialize the Cylindrical vector Laplacian operator.

        Args:
            grid (:class:`~pde.grids.base.GridBase`):
                The grid on which the operator acts
            bcs (:class:`~pde.grids.boundaries.axes.BoundariesList` or None):
                The boundary conditions applied to the field. If `None`, no boundary
                conditions are enforced.
            dtype:
                The data type of the field
        """
        super().__init__(grid, bcs, dtype=dtype)

        rs = grid.axes_coords[0]
        self.result_shape = (3, *grid.shape)
        self.register_array("rs", rs[:, None])
        dr, dz = grid.discretization
        self.s1 = 1 / (2 * dr)
        self.s2 = 1 / dr**2
        self.scale_z = 1 / dz**2

    def forward(self, arr: Tensor, args=None) -> Tensor:
        pass


@TorchBackend.register_operator(
    CylindricalSymGrid, "tensor_divergence", rank_in=2, rank_out=1
)
@fill_in_docstring
class CylindricalTensorDivergence(TorchDifferentialOperator):

    rank_in = 2

    def __init__(self, grid: GridBase, bcs: BoundariesList | None, *, dtype: np.dtype):
        """Initialize the Cylindrical tensor divergence operator.

        Args:
            grid (:class:`~pde.grids.base.GridBase`):
                The grid on which the operator acts
            bcs (:class:`~pde.grids.boundaries.axes.BoundariesList` or None):
                The boundary conditions applied to the field. If `None`, no boundary
                conditions are enforced.
            dtype:
                The data type of the field
        """
        super().__init__(grid, bcs, dtype=dtype)

        rs = grid.axes_coords[0]
        self.result_shape = (3, *grid.shape)
        self.register_array("rs", rs[:, None])
        self.scale_r, self.scale_z = 0.5 / grid.discretization

    def forward(self, arr: Tensor, args=None) -> Tensor:
        pass


__all__ = [
    "CylindricalDivergence",
    "CylindricalGradient",
    "CylindricalGradientSquared",
    "CylindricalLaplacian",
    "CylindricalTensorDivergence",
    "CylindricalVectorGradient",
    "CylindricalVectorLaplacian",
]

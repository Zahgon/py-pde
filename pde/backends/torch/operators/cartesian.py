
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ....grids import CartesianGrid, GridBase
from ..backend import TorchBackend
from .common import TorchDifferentialOperator

if TYPE_CHECKING:
    import numpy as np
    from torch import Tensor

    from ....grids.boundaries import BoundariesList


@TorchBackend.register_operator(CartesianGrid, "laplace", rank_in=0, rank_out=0)
class CartesianLaplacian(TorchDifferentialOperator):

    rank_in = 0

    def __init__(self, grid: GridBase, bcs: BoundariesList | None, *, dtype: np.dtype):
        """Initialize the Cartesian Laplacian operator.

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
        self.scale = self.grid.discretization**-2

    def forward(self, arr: Tensor, args=None) -> Tensor:
        pass


@TorchBackend.register_operator(CartesianGrid, "gradient", rank_in=0, rank_out=1)
class CartesianGradient(TorchDifferentialOperator):

    rank_in = 0

    def __init__(self, grid: GridBase, bcs: BoundariesList | None, *, dtype: np.dtype):
        """Initialize the Cartesian gradient operator.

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
        self.scale = 0.5 / self.grid.discretization

    def forward(self, arr: Tensor, args=None) -> Tensor:
        pass


@TorchBackend.register_operator(
    CartesianGrid, "gradient_squared", rank_in=0, rank_out=0
)
class CartesianGradientSquared(TorchDifferentialOperator):

    rank_in = 0

    def __init__(
        self,
        grid: GridBase,
        bcs: BoundariesList | None,
        *,
        central: bool = True,
        dtype: np.dtype,
    ):
        """Initialize the Cartesian gradient squared operator.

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
            self.grad_central = CartesianGradient(grid, bcs, dtype=dtype)
        else:
            self.scale = 0.5 / self.grid.discretization**2

    def forward(self, arr: Tensor, args=None) -> Tensor:
        pass


@TorchBackend.register_operator(CartesianGrid, "divergence", rank_in=1, rank_out=0)
class CartesianDivergence(TorchDifferentialOperator):

    rank_in = 1

    def __init__(self, grid: GridBase, bcs: BoundariesList | None, *, dtype: np.dtype):
        """Initialize the Cartesian divergence operator.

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
        self.scale = 0.5 / self.grid.discretization

    def forward(self, arr: Tensor, args=None) -> Tensor:
        pass


@TorchBackend.register_operator(CartesianGrid, "vector_gradient", rank_in=1, rank_out=2)
class CartesianVectorGradient(TorchDifferentialOperator):

    rank_in = 1

    def __init__(self, grid: GridBase, bcs: BoundariesList | None, *, dtype: np.dtype):
        """Initialize the Cartesian vector gradient operator.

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
        self.result_shape = (grid.dim, grid.dim, *grid.shape)
        self.grad = CartesianGradient(grid, bcs=None, dtype=dtype)

    def forward(self, arr: Tensor, args=None) -> Tensor:
        pass


@TorchBackend.register_operator(CartesianGrid, "vector_laplace", rank_in=1, rank_out=1)
class CartesianVectorLaplacian(TorchDifferentialOperator):

    rank_in = 1

    def __init__(self, grid: GridBase, bcs: BoundariesList | None, *, dtype: np.dtype):
        """Initialize the Cartesian vector Laplacian operator.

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
        self.result_shape = (grid.dim, *grid.shape)
        self.lap = CartesianLaplacian(grid, bcs=None, dtype=dtype)

    def forward(self, arr: Tensor, args=None) -> Tensor:
        pass


@TorchBackend.register_operator(
    CartesianGrid, "tensor_divergence", rank_in=2, rank_out=1
)
class CartesianTensorDivergence(TorchDifferentialOperator):

    rank_in = 2

    def __init__(self, grid: GridBase, bcs: BoundariesList | None, *, dtype: np.dtype):
        """Initialize the Cartesian tensor divergence operator.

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
        self.result_shape = (grid.dim, *grid.shape)
        self.div = CartesianDivergence(grid, bcs=None, dtype=dtype)

    def forward(self, arr: Tensor, args=None) -> Tensor:
        pass


__all__ = [
    "CartesianDivergence",
    "CartesianGradient",
    "CartesianGradientSquared",
    "CartesianLaplacian",
    "CartesianTensorDivergence",
    "CartesianVectorGradient",
    "CartesianVectorLaplacian",
]

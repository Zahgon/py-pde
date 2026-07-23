
from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import torch

from ....grids import GridBase, PolarSymGrid
from ....tools.docstrings import fill_in_docstring
from ..backend import TorchBackend
from .common import TorchDifferentialOperator

if TYPE_CHECKING:
    import numpy as np
    from torch import Tensor

    from ....grids.boundaries import BoundariesList


@TorchBackend.register_operator(PolarSymGrid, "laplace", rank_in=0, rank_out=0)
@fill_in_docstring
class PolarLaplacian(TorchDifferentialOperator):

    rank_in = 0

    def __init__(self, grid: GridBase, bcs: BoundariesList | None, *, dtype: np.dtype):
        """Initialize the Polar Laplacian operator.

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
        factor_r = 1 / (2 * self.grid.axes_coords[0] * dr)
        self.register_array("factor_r", factor_r)
        self.dr_2 = 1 / dr**2

    def forward(self, arr: Tensor, args=None) -> Tensor:
        pass


@TorchBackend.register_operator(PolarSymGrid, "gradient", rank_in=0, rank_out=1)
@fill_in_docstring
class PolarGradient(TorchDifferentialOperator):

    rank_in = 0

    def __init__(
        self,
        grid: GridBase,
        bcs: BoundariesList | None,
        *,
        dtype: np.dtype,
        method: Literal["central", "forward", "backward"] = "central",
    ):
        """Initialize the Polar gradient operator.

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
        if method == "central":
            self.scale_r = 0.5 / grid.discretization[0]
        elif method in {"forward", "backward"}:
            self.scale_r = 1 / grid.discretization[0]
        else:
            msg = f"Unknown derivative type `{method}`"
            raise ValueError(msg)

    def forward(self, arr: Tensor, args=None) -> Tensor:
        pass


@TorchBackend.register_operator(PolarSymGrid, "gradient_squared", rank_in=0, rank_out=0)
@fill_in_docstring
class PolarGradientSquared(TorchDifferentialOperator):

    rank_in = 0

    def __init__(
        self,
        grid: GridBase,
        bcs: BoundariesList | None,
        *,
        central: bool = True,
        dtype: np.dtype,
    ):
        """Initialize the Polar gradient squared operator.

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


@TorchBackend.register_operator(PolarSymGrid, "divergence", rank_in=1, rank_out=0)
@fill_in_docstring
class PolarDivergence(TorchDifferentialOperator):

    rank_in = 1

    def __init__(self, grid: GridBase, bcs: BoundariesList | None, *, dtype: np.dtype):
        """Initialize the Polar divergence operator.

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

        dr = self.grid.discretization[0]
        self.register_array("rs", self.grid.axes_coords[0])
        self.scale_r = 1 / (2 * dr)

    def forward(self, arr: Tensor, args=None) -> Tensor:
        pass


@TorchBackend.register_operator(PolarSymGrid, "vector_gradient", rank_in=1, rank_out=2)
@fill_in_docstring
class PolarVectorGradient(TorchDifferentialOperator):

    rank_in = 1

    def __init__(self, grid: GridBase, bcs: BoundariesList | None, *, dtype: np.dtype):
        """Initialize the Polar vector gradient operator.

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

        dr = self.grid.discretization[0]
        self.result_shape = (2, 2, *grid.shape)
        self.register_array("rs", self.grid.axes_coords[0])
        self.scale_r = 1 / (2 * dr)

    def forward(self, arr: Tensor, args=None) -> Tensor:
        pass


@TorchBackend.register_operator(
    PolarSymGrid, "tensor_divergence", rank_in=2, rank_out=1
)
@fill_in_docstring
class PolarTensorDivergence(TorchDifferentialOperator):

    rank_in = 2

    def __init__(self, grid: GridBase, bcs: BoundariesList | None, *, dtype: np.dtype):
        """Initialize the Polar tensor divergence operator.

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

        dr = self.grid.discretization[0]
        self.register_array("rs", self.grid.axes_coords[0])
        self.scale_r = 1 / (2 * dr)

    def forward(self, arr: Tensor, args=None) -> Tensor:
        pass


__all__ = [
    "PolarDivergence",
    "PolarGradient",
    "PolarGradientSquared",
    "PolarLaplacian",
    "PolarTensorDivergence",
    "PolarVectorGradient",
]

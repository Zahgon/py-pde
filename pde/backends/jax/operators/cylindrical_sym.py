
from __future__ import annotations

from typing import TYPE_CHECKING

import jax.numpy as jnp

from ....grids.cylindrical import CylindricalSymGrid
from ..backend import JaxBackend

if TYPE_CHECKING:
    import jax

    from ....tools.typing import OperatorImplType


@JaxBackend.register_operator(CylindricalSymGrid, "laplace", rank_in=0, rank_out=0)
def make_laplace(grid: CylindricalSymGrid) -> OperatorImplType:
    pass


@JaxBackend.register_operator(CylindricalSymGrid, "gradient", rank_in=0, rank_out=1)
def make_gradient(grid: CylindricalSymGrid) -> OperatorImplType:
    pass


@JaxBackend.register_operator(
    CylindricalSymGrid, "gradient_squared", rank_in=0, rank_out=0
)
def make_gradient_squared(
    grid: CylindricalSymGrid, *, central: bool = True
) -> OperatorImplType:
    pass


@JaxBackend.register_operator(CylindricalSymGrid, "divergence", rank_in=1, rank_out=0)
def make_divergence(grid: CylindricalSymGrid) -> OperatorImplType:
    pass


@JaxBackend.register_operator(
    CylindricalSymGrid, "vector_gradient", rank_in=1, rank_out=2
)
def make_vector_gradient(grid: CylindricalSymGrid) -> OperatorImplType:
    pass


@JaxBackend.register_operator(
    CylindricalSymGrid, "vector_laplace", rank_in=1, rank_out=1
)
def make_vector_laplace(grid: CylindricalSymGrid) -> OperatorImplType:
    pass


@JaxBackend.register_operator(
    CylindricalSymGrid, "tensor_divergence", rank_in=2, rank_out=1
)
def make_tensor_divergence(grid: CylindricalSymGrid) -> OperatorImplType:
    pass


__all__ = [
    "make_divergence",
    "make_gradient",
    "make_gradient_squared",
    "make_laplace",
    "make_tensor_divergence",
    "make_vector_gradient",
    "make_vector_laplace",
]

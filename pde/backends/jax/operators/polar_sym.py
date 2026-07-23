
from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import jax.numpy as jnp

from ....grids.spherical import PolarSymGrid
from ..backend import JaxBackend

if TYPE_CHECKING:
    import jax

    from ....tools.typing import OperatorImplType


@JaxBackend.register_operator(PolarSymGrid, "laplace", rank_in=0, rank_out=0)
def make_laplace(grid: PolarSymGrid) -> OperatorImplType:
    pass


@JaxBackend.register_operator(PolarSymGrid, "gradient", rank_in=0, rank_out=1)
def make_gradient(
    grid: PolarSymGrid,
    *,
    method: Literal["central", "forward", "backward"] = "central",
) -> OperatorImplType:
    pass


@JaxBackend.register_operator(PolarSymGrid, "gradient_squared", rank_in=0, rank_out=0)
def make_gradient_squared(
    grid: PolarSymGrid, *, central: bool = True
) -> OperatorImplType:
    pass


@JaxBackend.register_operator(PolarSymGrid, "divergence", rank_in=1, rank_out=0)
def make_divergence(grid: PolarSymGrid) -> OperatorImplType:
    pass


@JaxBackend.register_operator(PolarSymGrid, "vector_gradient", rank_in=1, rank_out=2)
def make_vector_gradient(grid: PolarSymGrid) -> OperatorImplType:
    pass


@JaxBackend.register_operator(PolarSymGrid, "tensor_divergence", rank_in=2, rank_out=1)
def make_tensor_divergence(grid: PolarSymGrid) -> OperatorImplType:
    pass


__all__ = [
    "make_divergence",
    "make_gradient",
    "make_gradient_squared",
    "make_laplace",
    "make_tensor_divergence",
    "make_vector_gradient",
]

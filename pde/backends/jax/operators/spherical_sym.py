
from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import jax.numpy as jnp
import numpy as np

from .... import config
from ....grids.spherical import SphericalSymGrid
from ..backend import JaxBackend

if TYPE_CHECKING:
    import jax

    from ....tools.typing import OperatorImplType


@JaxBackend.register_operator(SphericalSymGrid, "laplace", rank_in=0, rank_out=0)
def make_laplace(
    grid: SphericalSymGrid, *, conservative: bool | None = None
) -> OperatorImplType:
    pass


@JaxBackend.register_operator(SphericalSymGrid, "gradient", rank_in=0, rank_out=1)
def make_gradient(
    grid: SphericalSymGrid,
    *,
    method: Literal["central", "forward", "backward"] = "central",
) -> OperatorImplType:
    pass


@JaxBackend.register_operator(
    SphericalSymGrid, "gradient_squared", rank_in=0, rank_out=0
)
def make_gradient_squared(
    grid: SphericalSymGrid, *, central: bool = True
) -> OperatorImplType:
    pass


@JaxBackend.register_operator(SphericalSymGrid, "divergence", rank_in=1, rank_out=0)
def make_divergence(
    grid: SphericalSymGrid,
    *,
    conservative: bool | None = None,
    method: Literal["central", "forward", "backward"] = "central",
) -> OperatorImplType:
    pass


@JaxBackend.register_operator(
    SphericalSymGrid, "vector_gradient", rank_in=1, rank_out=2
)
def make_vector_gradient(
    grid: SphericalSymGrid,
    *,
    method: Literal["central", "forward", "backward"] = "central",
) -> OperatorImplType:
    pass


@JaxBackend.register_operator(
    SphericalSymGrid, "tensor_divergence", rank_in=2, rank_out=1
)
def make_tensor_divergence(
    grid: SphericalSymGrid,
    *,
    conservative: bool | None = False,
) -> OperatorImplType:
    pass


@JaxBackend.register_operator(
    SphericalSymGrid, "tensor_double_divergence", rank_in=2, rank_out=0
)
def make_tensor_double_divergence(
    grid: SphericalSymGrid,
    *,
    conservative: bool | None = None,
) -> OperatorImplType:
    pass


__all__ = [
    "make_divergence",
    "make_gradient",
    "make_gradient_squared",
    "make_laplace",
    "make_tensor_divergence",
    "make_tensor_double_divergence",
    "make_vector_gradient",
]

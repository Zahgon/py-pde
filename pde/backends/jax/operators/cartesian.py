
from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import jax.numpy as jnp

from ....grids.cartesian import CartesianGrid
from ..backend import JaxBackend

if TYPE_CHECKING:
    from collections.abc import Callable

    import jax

    from ....tools.typing import OperatorImplType


def _make_laplace_jax_1d(grid: CartesianGrid) -> OperatorImplType:
    pass


def _make_laplace_jax_2d(grid: CartesianGrid) -> OperatorImplType:
    pass


def _make_laplace_jax_3d(grid: CartesianGrid) -> OperatorImplType:
    pass


@JaxBackend.register_operator(CartesianGrid, "laplace", rank_in=0, rank_out=0)
def make_laplace(grid: CartesianGrid, **kwargs) -> OperatorImplType:
    pass


def _make_gradient_jax_1d(
    grid: CartesianGrid, method: Literal["central", "forward", "backward"] = "central"
) -> OperatorImplType:
    pass


def _make_gradient_jax_2d(
    grid: CartesianGrid, method: Literal["central", "forward", "backward"] = "central"
) -> OperatorImplType:
    pass


def _make_gradient_jax_3d(
    grid: CartesianGrid, method: Literal["central", "forward", "backward"] = "central"
) -> OperatorImplType:
    pass


@JaxBackend.register_operator(CartesianGrid, "gradient", rank_in=0, rank_out=1)
def make_gradient(
    grid: CartesianGrid,
    *,
    method: Literal["central", "forward", "backward"] = "central",
) -> OperatorImplType:
    pass


def _make_gradient_squared_jax_1d(
    grid: CartesianGrid, central: bool = True
) -> OperatorImplType:
    pass


def _make_gradient_squared_jax_2d(
    grid: CartesianGrid, central: bool = True
) -> OperatorImplType:
    pass


def _make_gradient_squared_jax_3d(
    grid: CartesianGrid, central: bool = True
) -> OperatorImplType:
    pass


@JaxBackend.register_operator(CartesianGrid, "gradient_squared", rank_in=0, rank_out=0)
def make_gradient_squared(
    grid: CartesianGrid, *, central: bool = True
) -> OperatorImplType:
    pass


def _make_divergence_jax_1d(
    grid: CartesianGrid, method: Literal["central", "forward", "backward"] = "central"
) -> OperatorImplType:
    pass


def _make_divergence_jax_2d(
    grid: CartesianGrid, method: Literal["central", "forward", "backward"] = "central"
) -> OperatorImplType:
    pass


def _make_divergence_jax_3d(
    grid: CartesianGrid, method: Literal["central", "forward", "backward"] = "central"
) -> OperatorImplType:
    pass


@JaxBackend.register_operator(CartesianGrid, "divergence", rank_in=1, rank_out=0)
def make_divergence(
    grid: CartesianGrid,
    *,
    method: Literal["central", "forward", "backward"] = "central",
) -> OperatorImplType:
    pass


def _vectorize_operator(
    make_operator: Callable, grid: CartesianGrid, **kwargs
) -> OperatorImplType:
    pass


@JaxBackend.register_operator(CartesianGrid, "vector_gradient", rank_in=1, rank_out=2)
def make_vector_gradient(
    grid: CartesianGrid,
    *,
    method: Literal["central", "forward", "backward"] = "central",
) -> OperatorImplType:
    pass


@JaxBackend.register_operator(CartesianGrid, "vector_laplace", rank_in=1, rank_out=1)
def make_vector_laplace(grid: CartesianGrid) -> OperatorImplType:
    pass


@JaxBackend.register_operator(CartesianGrid, "tensor_divergence", rank_in=2, rank_out=1)
def make_tensor_divergence(
    grid: CartesianGrid,
    *,
    method: Literal["central", "forward", "backward"] = "central",
) -> OperatorImplType:
    pass


__all__ = [
    "make_divergence",
    "make_gradient",
    "make_laplace",
    "make_tensor_divergence",
    "make_vector_gradient",
    "make_vector_laplace",
]

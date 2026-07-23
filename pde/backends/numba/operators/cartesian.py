
from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numba as nb
import numpy as np
from numba.extending import overload, register_jitable

from .... import config, get_backend
from ....grids.cartesian import CartesianGrid
from ....tools.misc import module_available
from ..backend import NumbaBackend
from ..utils import jit

if TYPE_CHECKING:
    from collections.abc import Callable

    from ....tools.typing import NumericArray, OperatorImplType


def make_corner_point_setter_2d(
    grid: CartesianGrid, *, backend: NumbaBackend | None = None
) -> Callable[[NumericArray], None]:
    pass


def _make_laplace_numba_1d(
    grid: CartesianGrid, *, backend: NumbaBackend | None = None
) -> OperatorImplType:
    pass


def _make_laplace_numba_2d(
    grid: CartesianGrid,
    *,
    backend: NumbaBackend,
    corner_weight: float | None = None,
) -> OperatorImplType:
    pass


def _make_laplace_numba_3d(
    grid: CartesianGrid, *, backend: NumbaBackend
) -> OperatorImplType:
    pass


def _make_laplace_numba_spectral_1d(
    grid: CartesianGrid, *, backend: NumbaBackend | None = None
) -> OperatorImplType:
    pass


def _make_laplace_numba_spectral_2d(
    grid: CartesianGrid, *, backend: NumbaBackend | None = None
) -> OperatorImplType:
    pass


@NumbaBackend.register_operator(CartesianGrid, "laplace", rank_in=0, rank_out=0)
def make_laplace(
    grid: CartesianGrid,
    *,
    backend: NumbaBackend | None = None,
    spectral: bool | None = None,
    **kwargs,
) -> OperatorImplType:
    pass


def _make_gradient_numba_1d(
    grid: CartesianGrid,
    method: Literal["central", "forward", "backward"] = "central",
    *,
    backend: NumbaBackend | None = None,
) -> OperatorImplType:
    pass


def _make_gradient_numba_2d(
    grid: CartesianGrid,
    method: Literal["central", "forward", "backward"] = "central",
    *,
    backend: NumbaBackend,
) -> OperatorImplType:
    pass


def _make_gradient_numba_3d(
    grid: CartesianGrid,
    method: Literal["central", "forward", "backward"] = "central",
    *,
    backend: NumbaBackend,
) -> OperatorImplType:
    pass


@NumbaBackend.register_operator(CartesianGrid, "gradient", rank_in=0, rank_out=1)
def make_gradient(
    grid: CartesianGrid,
    *,
    backend: NumbaBackend | None = None,
    method: Literal["central", "forward", "backward"] = "central",
) -> OperatorImplType:
    pass


def _make_gradient_squared_numba_1d(
    grid: CartesianGrid, central: bool = True, *, backend: NumbaBackend | None = None
) -> OperatorImplType:
    pass


def _make_gradient_squared_numba_2d(
    grid: CartesianGrid,
    central: bool = True,
    *,
    backend: NumbaBackend,
) -> OperatorImplType:
    pass


def _make_gradient_squared_numba_3d(
    grid: CartesianGrid,
    central: bool = True,
    *,
    backend: NumbaBackend,
) -> OperatorImplType:
    pass


@NumbaBackend.register_operator(
    CartesianGrid, "gradient_squared", rank_in=0, rank_out=0
)
def make_gradient_squared(
    grid: CartesianGrid,
    *,
    backend: NumbaBackend | None = None,
    central: bool = True,
) -> OperatorImplType:
    pass


def _make_divergence_numba_1d(
    grid: CartesianGrid,
    method: Literal["central", "forward", "backward"] = "central",
    *,
    backend: NumbaBackend | None = None,
) -> OperatorImplType:
    pass


def _make_divergence_numba_2d(
    grid: CartesianGrid,
    method: Literal["central", "forward", "backward"] = "central",
    *,
    backend: NumbaBackend,
) -> OperatorImplType:
    pass


def _make_divergence_numba_3d(
    grid: CartesianGrid,
    method: Literal["central", "forward", "backward"] = "central",
    *,
    backend: NumbaBackend,
) -> OperatorImplType:
    pass


@NumbaBackend.register_operator(CartesianGrid, "divergence", rank_in=1, rank_out=0)
def make_divergence(
    grid: CartesianGrid,
    *,
    backend: NumbaBackend | None = None,
    method: Literal["central", "forward", "backward"] = "central",
) -> OperatorImplType:
    pass


def _vectorize_operator(
    make_operator: Callable, grid: CartesianGrid, **kwargs
) -> OperatorImplType:
    pass


@NumbaBackend.register_operator(CartesianGrid, "vector_gradient", rank_in=1, rank_out=2)
def make_vector_gradient(
    grid: CartesianGrid,
    *,
    backend: NumbaBackend | None = None,
    method: Literal["central", "forward", "backward"] = "central",
) -> OperatorImplType:
    pass


@NumbaBackend.register_operator(CartesianGrid, "vector_laplace", rank_in=1, rank_out=1)
def make_vector_laplace(
    grid: CartesianGrid, *, backend: NumbaBackend | None = None
) -> OperatorImplType:
    pass


@NumbaBackend.register_operator(
    CartesianGrid, "tensor_divergence", rank_in=2, rank_out=1
)
def make_tensor_divergence(
    grid: CartesianGrid,
    *,
    backend: NumbaBackend | None = None,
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

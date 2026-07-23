
from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np

from .... import config, get_backend
from ....grids.spherical import SphericalSymGrid
from ....tools.docstrings import fill_in_docstring
from ..backend import NumbaBackend
from ..utils import jit

if TYPE_CHECKING:
    from ....tools.typing import NumericArray, OperatorImplType


@NumbaBackend.register_operator(SphericalSymGrid, "laplace", rank_in=0, rank_out=0)
@fill_in_docstring
def make_laplace(
    grid: SphericalSymGrid,
    *,
    backend: NumbaBackend | None = None,
    conservative: bool | None = None,
) -> OperatorImplType:
    pass


@NumbaBackend.register_operator(SphericalSymGrid, "gradient", rank_in=0, rank_out=1)
@fill_in_docstring
def make_gradient(
    grid: SphericalSymGrid,
    *,
    backend: NumbaBackend | None = None,
    method: Literal["central", "forward", "backward"] = "central",
) -> OperatorImplType:
    pass


@NumbaBackend.register_operator(
    SphericalSymGrid, "gradient_squared", rank_in=0, rank_out=0
)
@fill_in_docstring
def make_gradient_squared(
    grid: SphericalSymGrid,
    *,
    backend: NumbaBackend | None = None,
    central: bool = True,
) -> OperatorImplType:
    pass


@NumbaBackend.register_operator(SphericalSymGrid, "divergence", rank_in=1, rank_out=0)
@fill_in_docstring
def make_divergence(
    grid: SphericalSymGrid,
    *,
    backend: NumbaBackend | None = None,
    safe: bool | None = None,
    conservative: bool | None = None,
    method: Literal["central", "forward", "backward"] = "central",
) -> OperatorImplType:
    pass


@NumbaBackend.register_operator(
    SphericalSymGrid, "vector_gradient", rank_in=1, rank_out=2
)
@fill_in_docstring
def make_vector_gradient(
    grid: SphericalSymGrid,
    *,
    backend: NumbaBackend | None = None,
    method: Literal["central", "forward", "backward"] = "central",
    safe: bool | None = None,
) -> OperatorImplType:
    pass


@NumbaBackend.register_operator(
    SphericalSymGrid, "tensor_divergence", rank_in=2, rank_out=1
)
@fill_in_docstring
def make_tensor_divergence(
    grid: SphericalSymGrid,
    *,
    backend: NumbaBackend | None = None,
    safe: bool | None = None,
    conservative: bool | None = False,
) -> OperatorImplType:
    pass


@NumbaBackend.register_operator(
    SphericalSymGrid, "tensor_double_divergence", rank_in=2, rank_out=0
)
@fill_in_docstring
def make_tensor_double_divergence(
    grid: SphericalSymGrid,
    *,
    backend: NumbaBackend | None = None,
    safe: bool | None = None,
    conservative: bool | None = None,
) -> OperatorImplType:
    pass


from __future__ import annotations

from typing import TYPE_CHECKING

import numba as nb

from .... import get_backend
from ....grids.cylindrical import CylindricalSymGrid
from ....tools.docstrings import fill_in_docstring
from ..backend import NumbaBackend
from ..utils import jit

if TYPE_CHECKING:
    from ....tools.typing import NumericArray, OperatorImplType


@NumbaBackend.register_operator(CylindricalSymGrid, "laplace", rank_in=0, rank_out=0)
@fill_in_docstring
def make_laplace(
    grid: CylindricalSymGrid, *, backend: NumbaBackend | None = None
) -> OperatorImplType:
    pass


@NumbaBackend.register_operator(CylindricalSymGrid, "gradient", rank_in=0, rank_out=1)
@fill_in_docstring
def make_gradient(
    grid: CylindricalSymGrid, *, backend: NumbaBackend | None = None
) -> OperatorImplType:
    pass


@NumbaBackend.register_operator(
    CylindricalSymGrid, "gradient_squared", rank_in=0, rank_out=0
)
@fill_in_docstring
def make_gradient_squared(
    grid: CylindricalSymGrid,
    *,
    backend: NumbaBackend | None = None,
    central: bool = True,
) -> OperatorImplType:
    pass


@NumbaBackend.register_operator(CylindricalSymGrid, "divergence", rank_in=1, rank_out=0)
@fill_in_docstring
def make_divergence(
    grid: CylindricalSymGrid, *, backend: NumbaBackend | None = None
) -> OperatorImplType:
    pass


@NumbaBackend.register_operator(
    CylindricalSymGrid, "vector_gradient", rank_in=1, rank_out=2
)
@fill_in_docstring
def make_vector_gradient(
    grid: CylindricalSymGrid, *, backend: NumbaBackend | None = None
) -> OperatorImplType:
    pass


@NumbaBackend.register_operator(
    CylindricalSymGrid, "vector_laplace", rank_in=1, rank_out=1
)
@fill_in_docstring
def make_vector_laplace(
    grid: CylindricalSymGrid, *, backend: NumbaBackend | None = None
) -> OperatorImplType:
    pass


@NumbaBackend.register_operator(
    CylindricalSymGrid, "tensor_divergence", rank_in=2, rank_out=1
)
@fill_in_docstring
def make_tensor_divergence(
    grid: CylindricalSymGrid, *, backend: NumbaBackend | None = None
) -> OperatorImplType:
    pass

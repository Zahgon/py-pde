
from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from .... import get_backend
from ....grids.spherical import PolarSymGrid
from ....tools.docstrings import fill_in_docstring
from ..backend import NumbaBackend
from ..utils import jit

if TYPE_CHECKING:
    from ....tools.typing import NumericArray, OperatorImplType


@NumbaBackend.register_operator(PolarSymGrid, "laplace", rank_in=0, rank_out=0)
@fill_in_docstring
def make_laplace(
    grid: PolarSymGrid, *, backend: NumbaBackend | None = None
) -> OperatorImplType:
    pass


@NumbaBackend.register_operator(PolarSymGrid, "gradient", rank_in=0, rank_out=1)
@fill_in_docstring
def make_gradient(
    grid: PolarSymGrid,
    *,
    backend: NumbaBackend | None = None,
    method: Literal["central", "forward", "backward"] = "central",
) -> OperatorImplType:
    pass


@NumbaBackend.register_operator(PolarSymGrid, "gradient_squared", rank_in=0, rank_out=0)
@fill_in_docstring
def make_gradient_squared(
    grid: PolarSymGrid,
    *,
    backend: NumbaBackend | None = None,
    central: bool = True,
) -> OperatorImplType:
    pass


@NumbaBackend.register_operator(PolarSymGrid, "divergence", rank_in=1, rank_out=0)
@fill_in_docstring
def make_divergence(
    grid: PolarSymGrid, *, backend: NumbaBackend | None = None
) -> OperatorImplType:
    pass


@NumbaBackend.register_operator(PolarSymGrid, "vector_gradient", rank_in=1, rank_out=2)
@fill_in_docstring
def make_vector_gradient(
    grid: PolarSymGrid, *, backend: NumbaBackend | None = None
) -> OperatorImplType:
    pass


@NumbaBackend.register_operator(
    PolarSymGrid, "tensor_divergence", rank_in=2, rank_out=1
)
@fill_in_docstring
def make_tensor_divergence(
    grid: PolarSymGrid, *, backend: NumbaBackend | None = None
) -> OperatorImplType:
    pass

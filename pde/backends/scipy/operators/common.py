
from __future__ import annotations

import logging
import warnings
from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

    from ....grids.base import GridBase
    from ....tools.typing import NumericArray, OperatorImplType


def uniform_discretization(grid: GridBase) -> float:
    pass


def make_laplace_from_matrix(
    matrix, vector
) -> Callable[[NumericArray, NumericArray | None], NumericArray]:
    """Make a Laplace operator using matrix vector products.

    Args:
        matrix:
            (Sparse) matrix representing the laplace operator on the given grid
        vector:
            Constant part representing the boundary conditions of the Laplace operator

    Returns:
        A function that can be applied to an array of values to obtain the result of
        applying the linear operator `matrix` and the offset given by `vector`.
    """
    mat = matrix.tocsc()
    vec = vector.toarray()[:, 0]

    def laplace(arr: NumericArray, out: NumericArray | None = None) -> NumericArray:
        pass

    return laplace


def make_general_poisson_solver(
    matrix, vector, method: Literal["auto", "scipy"] = "auto"
) -> OperatorImplType:
    pass

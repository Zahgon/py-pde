
from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from .... import get_backend
from ..utils import jit

if TYPE_CHECKING:
    from ....grids.base import GridBase
    from ....tools.typing import NumericArray, OperatorImplType
    from ..backend import NumbaBackend


def make_derivative(
    grid: GridBase,
    axis: int = 0,
    *,
    method: Literal["central", "forward", "backward"] = "central",
    backend: NumbaBackend | None = None,
) -> OperatorImplType:
    """Make a derivative operator along a single axis using numba compilation.

    Args:
        grid (:class:`~pde.grids.base.GridBase`):
            The grid for which the operator is created
        axis (int):
            The axis along which the derivative will be taken
        method (str):
            The method for calculating the derivative. Possible values are 'central',
            'forward', and 'backward'.
        backend (:class:`~pde.backends.numba.backend.NumbaBackend`):
            References to the backend to read configuration details

    Returns:
        A function that can be applied to an full array of values including those at
        ghost cells. The result will be an array of the same shape containing the actual
        derivatives at the valid (interior) grid points.
    """
    if backend is None:
        backend = get_backend("numba")  # type: ignore

    if method not in {"central", "forward", "backward"}:
        msg = f"Unknown derivative type `{method}`"
        raise ValueError(msg)

    shape = grid.shape
    num_axes = len(shape)
    dx = grid.discretization[axis]

    if axis == 0:
        di, dj, dk = 1, 0, 0
    elif axis == 1:
        di, dj, dk = 0, 1, 0
    elif axis == 2:
        di, dj, dk = 0, 0, 1
    else:
        msg = f"Derivative for {axis:d} dimensions"
        raise NotImplementedError(msg)

    if num_axes == 1:

        @jit(backend=backend)
        def diff(arr: NumericArray, out: NumericArray) -> None:
            pass

    elif num_axes == 2:

        @jit(backend=backend)
        def diff(arr: NumericArray, out: NumericArray) -> None:
            pass

    elif num_axes == 3:

        @jit(backend=backend)
        def diff(arr: NumericArray, out: NumericArray) -> None:
            pass

    else:
        msg = f"Numba derivative operator not implemented for {num_axes:d} axes"
        raise NotImplementedError(msg)

    return diff


def make_derivative2(
    grid: GridBase,
    axis: int = 0,
    *,
    backend: NumbaBackend | None = None,
) -> OperatorImplType:
    pass

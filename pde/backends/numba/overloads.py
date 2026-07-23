
from __future__ import annotations

import math

import numba as nb
import numpy as np
from numba.experimental import jitclass
from numba.extending import overload

from ...tools.math import OnlineStatistics as OnlineStatistics_np
from ...tools.misc import get_array_namespace


@overload(get_array_namespace)
def ol_get_array_namespace(arr):
    pass


@nb.vectorize()
def _heaviside_implementation_ufunc(x1, x2):
    pass


def _heaviside_implementation(x1, x2):
    pass


@overload(np.heaviside)
def ol_heaviside(x1, x2):
    pass


OnlineStatistics = jitclass(
    [
        ("min", nb.double),
        ("max", nb.double),
        ("mean", nb.double),
        ("_mean2", nb.double),
        ("count", nb.uint),
    ]
)(OnlineStatistics_np)


__all__ = ["OnlineStatistics"]


from __future__ import annotations

import numba as nb
import numpy as np
from numba import types
from numba.extending import SentryLiteralArgs, overload, register_jitable

from ...tools.mpi import MPIOperator, mpi_allreduce, mpi_recv, mpi_send, size

try:
    from numba.types import Literal
except ImportError:
    from numba.types.misc import Literal


@overload(mpi_send)
def ol_mpi_send(data, dest: int, tag: int):
    pass


@overload(mpi_recv)
def ol_mpi_recv(data, source: int, tag: int):
    pass


@overload(mpi_allreduce)
def ol_mpi_allreduce(data, operator):
    pass

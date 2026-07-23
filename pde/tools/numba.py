
from __future__ import annotations

import warnings

warnings.warn(
    "Module `pde.tools.numba` has been moved to `pde.backends.numba.utils`",
    DeprecationWarning,
    stacklevel=2,
)

from ..backends.numba.utils import (  # noqa: F401
    get_common_numba_dtype,
    jit,
    make_array_constructor,
    numba_dict,
    numba_environment,
    random_seed,
)

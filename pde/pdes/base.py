
from __future__ import annotations

import copy
import logging
import warnings
from abc import ABCMeta, abstractmethod
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np

from ..backends import BackendBase, get_backend
from ..fields import FieldCollection
from ..fields.datafield_base import DataFieldBase

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..fields.base import FieldBase
    from ..solvers.base import SolverBase
    from ..solvers.controller import TRangeType
    from ..tools.typing import (
        ArrayLike,
        NumericArray,
        StepperHook,
        TField,
        TNativeArray,
    )
    from ..trackers.base import TrackerCollectionDataType

_base_logger = logging.getLogger(__name__.rsplit(".", 1)[0])
""":class:`logging.Logger`: Base logger for PDEs."""


NOISE_INTERPRETATIONS: dict[str, float] = {
    "ito": 0.0,
    "itô": 0.0,
    "stratonovich": 0.5,
    "anti-ito": 1.0,
    "anti-itô": 1.0,
    "hänggi-klimontovich": 1.0,
    "hanggi-klimontovich": 1.0,
}
"""dict: dictionary translating noise interpretations to the respective fraction."""


class PDEBase(metaclass=ABCMeta):

    diagnostics: dict[str, Any]
    """dict: Diagnostic information (available after the PDE has been solved)"""

    check_implementation: bool = True
    """bool: Flag determining whether numba-compiled functions should be checked against
    their numpy counter-parts. This can help with implementing a correct compiled
    version for a PDE class.

    Warning: This flag is deprecated since 2025-12-13 and this check will not be
    performed automatically anymore.
    """

    cache_rhs: bool = False
    """bool: Flag indicating whether the right hand side of the equation should be
    cached. If True, the same implementation is used in subsequent calls to `solve`.
    Note that the cache is only invalidated when the grid of the underlying state
    changes. Consequently, the simulation might lead to wrong results if the parameters
    of the PDE are changed after the first call. This option is thus disabled by default
    and should be used with care.

    Warning: This flag is deprecated since 2025-12-13 and caching is not implemented
    anymore.
    """

    explicit_time_dependence: bool | None = None
    """bool: Flag indicating whether the right hand side of the PDE has an explicit
    time dependence."""

    complex_valued: bool = False
    """bool: Flag indicating whether the right hand side is a complex-valued PDE, which
    requires all involved variables to have complex data type."""

    _mpi_synchronization: bool = False
    """bool: Flag indicating whether the PDE will be solved on multiple nodes using MPI.
    This flag will be set by the solver. If it is true and the PDE requires global
    values in its evaluation, the synchronization between nodes needs to be handled. In
    many cases, PDEs are defined locally and no such synchronization is necessary. Note
    that the virtual points at the boundaries are synchronized automatically."""

    use_noise_variance: bool = False
    """bool: Flag indicating that a stochastic differential equation should be solved
    with noise given via :meth:`~pde.pdes.base.SDEBase.make_noise_variance`."""
    use_noise_realization: bool = False
    """bool: Flag indicating that a stochastic differential equation should be solved
    with noise given via :meth:`~pde.pdes.base.SDEBase.make_noise_realization`."""

    _logger: logging.Logger

    def __init__(self, *, rng: np.random.Generator | None = None):
        """
        Args:
            rng (:class:`~numpy.random.Generator`):
                Random number generator (default: :func:`~numpy.random.default_rng()`)
                used for stochastic simulations. Note that this random number generator
                is only used for numpy functions, while other backends might not use it.
                Moreover, in simulations using multiprocessing, setting the same
                generator in all processes might yield unintended correlations in the
                simulation results.
        """
        self._cache: dict[str, Any] = {}
        self.diagnostics = {}
        self.rng = np.random.default_rng(rng)

    def __init_subclass__(cls, **kwargs):
        """Initialize class-level attributes of subclasses.

        Args:
            **kwargs:
                Additional keyword arguments passed to the superclass
        """
        super().__init_subclass__(**kwargs)
        cls._logger = _base_logger.getChild(cls.__qualname__)

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        del state["_cache"]
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._cache = {}

    @property
    def is_sde(self) -> bool:
        pass

    @property
    def _noise_drift_factor(self) -> float:
        pass

    def make_post_step_hook(
        self, state: FieldBase, backend: str | BackendBase[TNativeArray] = "numpy"
    ) -> tuple[StepperHook, Any]:
        """Returns a function that is called after each step.

        This function receives three arguments: the current state as a numpy array, the
        current time point, and a numpy array that can store data for the hook function.
        The function must return the state data and the hook data, which it can both
        modify in place.

        The hook can also be used to abort the simulation when a user-defined condition
        is met by raising `StopIteration`. Note that this interrupts the inner-most
        loop, so that some final information might be still reflect the values they
        assumed at the last tracker interrupt. Additional information (beside the
        current state) should be returned by the `post_step_data`. Note that raising
        `StopIteration` only works for some backends.

        Example:
            The following code provides an example that creates a hook function that
            limits the state to a maximal value of 1 and keeps track of the total
            correction that is applied. This is achieved using `post_step_data`, which
            is initialized with the second value (0) returned by the method and
            incremented each time the hook is called.

            .. code-block:: python

                def make_post_step_hook(self, state, backend):
                    def post_step_hook(state_data, t, post_step_data):
                        i = state_data > 1  # get violating entries
                        overshoot = (state_data[i] - 1).sum()  # get total correction
                        state_data[i] = 1  # limit data entries
                        post_step_data += overshoot  # accumulate total correction
                        return state_data, post_step_data

                    return post_step_hook, 0.0  # hook function and initial value

        Args:
            state (:class:`~pde.fields.FieldBase`):
                An example for the state from which the grid and other information can
                be extracted
            backend (str):
                Determines how the function is created (like 'numpy' and 'numba')

        Returns:
            tuple: The first entry is the function that implements the hook. The second
                entry gives the initial data that is used as auxiliary data in the hook.
                This can be `None` if no data is used.
        """
        raise NotImplementedError

    @abstractmethod
    def evolution_rate(self, state: TField, t: float = 0) -> TField:
        """Evaluate the right hand side of the PDE.

        Args:
            state (:class:`~pde.fields.base.FieldBase`):
                The field at the current time point
            t (float):
                The current time point

        Returns:
            :class:`~pde.fields.base.FieldBase`:
                Field describing the evolution rate of the PDE
        """

    def _make_pde_rhs_numba(
        self, state: FieldBase
    ) -> Callable[[NumericArray, float], NumericArray]:
        pass

    def check_rhs_consistency(
        self,
        rhs_implementation: Callable,
        state: TField,
        t: float = 0,
        *,
        tol: float = 1e-7,
    ) -> None:
        pass

    def _make_pde_rhs_numba_cached(
        self, state: TField
    ) -> Callable[[NumericArray, float], NumericArray]:
        pass

    def determine_backend(
        self,
        state: TField,
        backend: str | BackendBase = "auto",
        *,
        use_mpi: bool = False,
    ) -> BackendBase:
        pass

    def make_pde_rhs(
        self,
        state: TField,
        backend: str | BackendBase = "auto",
    ) -> Callable[[TNativeArray, float], TNativeArray]:
        pass

    def make_evolution_rate(
        self, state, backend: BackendBase
    ) -> Callable[[TNativeArray, float], TNativeArray]:
        """Return function evaluating right hand side of the PDE using given backend.

        Note:
            This factory function must return a function that processes fields stored
            in the native format of the backend. For instance, a function returned for
            the `jax` backend must deal with :class:`jax.Array` objects.

        Args:
            state (:class:`~pde.fields.FieldBase`):
                An example for the state from which the grid and other information can
                be extracted.
            backend (str):
                Determines the backend.

        Returns:
            callable: Function determining the right hand side of the PDE
        """
        raise NotImplementedError

    def solve(
        self,
        state: TField,
        t_range: TRangeType,
        dt: float | None = None,
        tracker: TrackerCollectionDataType = "auto",
        *,
        backend: str | BackendBase = "auto",
        solver: str | SolverBase = "euler",
        ret_info: bool = False,
        **kwargs,
    ) -> None | TField | tuple[TField | None, dict[str, Any]]:
        pass


class SDEBase(PDEBase):

    use_noise_variance: bool = True
    use_noise_realization: bool = False

    def __init__(
        self,
        *,
        noise: ArrayLike = 0,
        noise_interpretation: str = "ito",
        rng: np.random.Generator | None = None,
    ):
        """
        Args:
            noise (float or :class:`~numpy.ndarray`):
                Variance of the additive Gaussian white noise that is supported for all
                PDEs by default. If set to zero, a deterministic partial differential
                equation will be solved. Different noise magnitudes can be supplied for
                each field in coupled PDEs.
            noise_interpretation (str):
                Interpretation of the stochastic differential equation. Possible values
                are `ito`, `stratonovich`, and `anti-ito`. Solvers can use this
                information to implement drift terms that appear for multiplicative
                noise, which typically only works when
                :meth:`~pde.pdes.base.SDEBase.make_noise_variance` also returns the
                derivative of the variance.
            rng (:class:`~numpy.random.Generator`):
                Random number generator (default: :func:`~numpy.random.default_rng()`)
                used for stochastic simulations. Note that this random number generator
                is only used for numpy functions, while other backends might not use it.
                Moreover, in simulations using multiprocessing, setting the same
                generator in all processes might yield unintended correlations in the
                simulation results.

        Note:
            If more complicated noise structures are required, overwrite
            :meth:`SDEBase.make_noise_variance` to provide a custom noise variance for
            all backends.
        """
        super().__init__(rng=rng)
        self.noise = np.asanyarray(noise)
        self.noise_interpretation = noise_interpretation

    @property
    def is_sde(self) -> bool:
        pass

    @overload
    def make_noise_variance(
        self, state: TField, *, backend: BackendBase[TNativeArray]
    ) -> Callable[[TNativeArray, float], TNativeArray]: ...

    @overload
    def make_noise_variance(
        self,
        state: TField,
        *,
        backend: BackendBase[TNativeArray],
        ret_diff: Literal[False],
    ) -> Callable[[TNativeArray, float], TNativeArray]: ...

    @overload
    def make_noise_variance(
        self,
        state: TField,
        *,
        backend: BackendBase[TNativeArray],
        ret_diff: Literal[True],
    ) -> Callable[[TNativeArray, float], tuple[TNativeArray, TNativeArray]]: ...

    def make_noise_variance(
        self,
        state: TField,
        *,
        backend: BackendBase[TNativeArray],
        ret_diff: bool = False,
    ) -> Callable[
        [TNativeArray, float], TNativeArray | tuple[TNativeArray, TNativeArray]
    ]:
        pass


def expr_prod(factor: float, expression: str) -> str:
    pass

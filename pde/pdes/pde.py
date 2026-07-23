
from __future__ import annotations

import keyword
import numbers
import re
from typing import TYPE_CHECKING, Any

import numpy as np

from ..backends import get_backend
from ..fields import FieldCollection, VectorField
from ..fields.datafield_base import DataFieldBase
from ..grids.boundaries import set_default_bc
from ..grids.boundaries.local import BCDataError
from ..pdes.base import SDEBase
from ..tools.docstrings import fill_in_docstring

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    import jax
    import sympy
    import torch

    from ..backends import BackendBase
    from ..fields.base import FieldBase
    from ..grids.boundaries.axes import BoundariesData
    from ..tools.expressions import ScalarExpression
    from ..tools.typing import (
        ArrayLike,
        NumberOrArray,
        NumericArray,
        PostStepHook,
        StepperHook,
        TField,
        TNativeArray,
    )

_EXPRESSION_REPLACEMENT: dict[str, str] = {
    r"\|\s*∇\s*(\w+)\s*\|(²|\*\*2)": r"gradient_squared(\1)",  # |∇c|² or |∇c|**2
    r"∇(²|\*\*2)\s*(\w+)": r"laplace(\2)",  # ∇²c or ∇**2 c
    r"∇(²|\*\*2)\s*\(": r"laplace(",  # ∇²(c) or ∇**2(c)
    r"²": r"**2",
    r"³": r"**3",
}

_OPERATOR_FOURIER_MAPPING = {
    "laplace": "-wave_vector**2 * argument",
    "gradient": "I * wave_vector * argument",
    "divergence": "I * wave_vector * argument",
}


class PDE(SDEBase):

    default_bc = "auto_periodic_neumann"
    """Default boundary condition used when no specific conditions are chosen."""

    @fill_in_docstring
    def __init__(
        self,
        rhs: dict[str, str],
        *,
        bc: BoundariesData | None = None,
        bc_ops: dict[str, BoundariesData] | None = None,
        post_step_hook: PostStepHook | None = None,
        user_funcs: dict[str, Callable] | None = None,
        consts: dict[str, NumberOrArray] | None = None,
        noise: ArrayLike | dict[str, NumberOrArray] = 0,
        noise_interpretation: str = "ito",
        rng: np.random.Generator | None = None,
    ):
        r"""
        Warning:
            {WARNING_EXEC}

        Args:
            rhs (dict):
                The expressions defining the evolution rate. The dictionary keys define
                the name of the fields whose evolution is considered, while the values
                specify their evolution rate as a string that can be parsed by
                :mod:`sympy`. These expression may contain variables (i.e., the fields
                themselves, spatial coordinates of the grid, and `t` for the time),
                standard local mathematical operators defined by sympy, and the
                operators defined in the :mod:`pde` package. Note that operators need to
                be specified with their full name, i.e., `laplace` for a scalar
                Laplacian and `vector_laplace` for a Laplacian operating on a vector
                field. Moreover, the dot product between two vector fields can be
                denoted by using `dot(field1, field2)` in the expression, an outer
                product is calculated using `outer(field1, field2)`, and
                `integral(field)` denotes an integral over a field.
                More information can be found in the
                :ref:`expression documentation <documentation-expressions>`.
            bc:
                General boundary conditions for all operators that do not have a
                specialized condition given in `bc_ops`.
                {ARG_BOUNDARIES}
            bc_ops (dict):
                Special boundary conditions for specific operators. The keys in this
                dictionary specify where the boundary condition will be applied.
                The keys follow the format "VARIABLE:OPERATOR", where VARIABLE specifies
                the expression in `rhs` where the boundary condition is applied to the
                operator specified by OPERATOR. For both identifiers, the wildcard
                symbol "\*" denotes that all fields and operators are affected,
                respectively. For instance, the identifier "c:\*" allows specifying a
                condition for all operators of the field named `c`.
            post_step_hook (callable):
                A function with signature `(state_data, t)` that will be called after
                every time step. The function must return `state_data`, which can be
                modified in place. The hook can also abort the simulation immediately by
                raising `StopIteration` (might not work with all backends).
            user_funcs (dict, optional):
                A dictionary with user defined functions that can be used in the
                expressions in `rhs`.
            consts (dict, optional):
                A dictionary with user defined constants that can be used in the
                expression. These can be either scalar numbers or fields defined on the
                same grid as the actual simulation.
            noise (float, :class:`~numpy.ndarray`, or dict):
                Variance of additive Gaussian white noise. The default value of zero
                implies deterministic partial differential equations will be solved.
                Different noise magnitudes can be supplied for each field in coupled
                PDEs by either specifying a sequence of numbers or a dictionary with
                values for each field.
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
                is only used for numpy functions, while compiled numba code uses the
                random number generator of numba. Moreover, in simulations using
                multiprocessing, setting the same generator in all processes might yield
                unintended correlations in the simulation results.

        Note:
            The order in which the fields are given in `rhs` defines the order in which
            they need to appear in the `state` variable when the evolution rate is
            calculated. Note that `dict` keep the insertion order since Python version
            3.7, so a normal dictionary can be used to define the equations.
        """
        from sympy.core.function import AppliedUndef

        from ..tools.expressions import ScalarExpression

        if isinstance(noise, dict):
            noise_arr: ArrayLike = np.array([noise.get(var, 0) for var in rhs])
        else:
            noise_arr = noise
        if hasattr(noise_arr, "__iter__") and len(noise_arr) != len(rhs):  # type: ignore
            msg = "Number of noise strengths does not match field count"
            raise ValueError(msg)

        super().__init__(
            noise=noise_arr, noise_interpretation=noise_interpretation, rng=rng
        )

        if not isinstance(rhs, dict):
            rhs = dict(rhs)
        for name in rhs:
            self._check_identifier(name)
        if consts is None:
            consts = {}

        self._rhs_expr, self._operators = {}, {}
        explicit_time_dependence = False
        complex_valued = False
        for var, rhs_item in rhs.items():
            if isinstance(rhs_item, str):
                rhs_item_old = rhs_item
                for search, repl in _EXPRESSION_REPLACEMENT.items():
                    rhs_item = re.sub(search, repl, rhs_item)
                if rhs_item != rhs_item_old:
                    self._logger.info("Transformed expression to `%s`", rhs_item)

            consts_d: dict[str, NumberOrArray] = dict.fromkeys(consts, 0)
            rhs_expr = ScalarExpression(
                rhs_item,
                user_funcs=user_funcs,
                consts=consts_d,
                explicit_symbols=rhs.keys(),  # type: ignore
            )

            if rhs_expr.depends_on("t"):
                explicit_time_dependence = True
            if rhs_expr.complex:
                complex_valued = True

            self._operators[var] = {
                func.__class__.__name__
                for func in rhs_expr._sympy_expr.atoms(AppliedUndef)
                if func.__class__.__name__ not in rhs_expr.user_funcs
            }

            self._rhs_expr[var] = rhs_expr

        self.rhs = rhs
        self.variables = tuple(rhs.keys())
        self.consts = consts
        self.explicit_time_dependence = explicit_time_dependence
        self.complex_valued = complex_valued

        bc = set_default_bc(bc, self.default_bc)
        if bc_ops is None:
            bcs = {"*:*": bc}
        elif isinstance(bc_ops, dict):
            bcs = dict(bc_ops)
            if "*:*" in bcs and bc != "auto_periodic_neumann":
                self._logger.warning("Found default BCs in `bcs` and `bc_ops`")
            bcs["*:*"] = bc  # append default boundary conditions
        else:
            msg = f'`bc_ops` must be a dictionary, but got {type(bc_ops)}"'
            raise TypeError(msg)

        self.bcs: dict[str, Any] = {}
        for key_str, value in bcs.items():
            parts = re.split(r"\.|:", key_str)
            if len(parts) == 1:
                if len(self.variables):
                    key = f"{self.variables[0]}:{key_str}"
                else:
                    msg = (
                        f'Boundary condition "{key_str}" is ambiguous. Use format '
                        '"VARIABLE:OPERATOR" instead.'
                    )
                    raise ValueError(msg)
            elif len(parts) == 2:
                key = ":".join(parts)
            else:
                msg = f'Cannot parse boundary condition "{key_str}"'
                raise ValueError(msg)
            if key in self.bcs:
                self._logger.warning("Two boundary conditions for key %s", key)
            self.bcs[key] = value

        self.diagnostics["pde"] = {
            "variables": list(self.variables),
            "constants": sorted(self.consts),
            "explicit_time_dependence": explicit_time_dependence,
            "complex_valued_rhs": complex_valued,
            "operators": sorted(set().union(*self._operators.values())),
        }
        self._cache: dict[str, dict[str, Any]] = {}
        self.post_step_hook = post_step_hook

    @property
    def expressions(self) -> dict[str, str]:
        pass

    def _check_identifier(self, name: str) -> None:
        pass

    def _add_operators_to_expr(
        self,
        var: str,
        expr: ScalarExpression,
        ops: dict[str, Callable],
        *,
        state: FieldBase,
        backend: BackendBase,
    ) -> None:
        pass

    def _compile_rhs_single(
        self,
        var: str,
        ops: dict[str, Callable],
        state: FieldBase,
        *,
        backend: BackendBase,
    ):
        pass

    def _prepare_cache(self, state: TField, *, backend: BackendBase) -> dict[str, Any]:
        pass

    def evolution_rate(self, state: TField, t: float = 0.0) -> TField:
        pass

    def make_post_step_hook(
        self, state: FieldBase, backend: str | BackendBase[TNativeArray] = "numpy"
    ) -> tuple[StepperHook, Any]:
        pass

    def _make_pde_rhs_collection_numba(
        self, state: FieldCollection, *, backend: BackendBase, cache: dict[str, Any]
    ) -> Callable[[NumericArray, float], NumericArray]:
        pass

    def _make_pde_rhs_collection_torch(
        self, state: FieldCollection, *, backend: BackendBase, cache: dict[str, Any]
    ) -> Callable[[torch.Tensor, float], torch.Tensor]:
        pass

    def _make_pde_rhs_collection_jax(
        self, state: FieldCollection, *, backend: BackendBase, cache: dict[str, Any]
    ) -> Callable[[jax.Array, float], jax.Array]:
        pass

    def make_evolution_rate(
        self, state: FieldCollection, backend: BackendBase
    ) -> Callable[[TNativeArray, float], TNativeArray]:
        pass

    def _jacobian_spectral(
        self,
        state_hom: numbers.Number | list | dict[str, float] | None = None,
        *,
        t: float = 0,
        wave_vector: str | sympy.Symbol = "q",
        check_steady_state: bool = True,
    ) -> sympy.Matrix:
        pass

    def _dispersion_relation(
        self,
        state_hom: list | dict[str, float],
        qs: NumericArray | None = None,
        *,
        t: float = 0,
    ) -> tuple[NumericArray, NumericArray]:
        pass

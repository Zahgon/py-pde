
from __future__ import annotations

import functools
import warnings
from typing import TYPE_CHECKING, Any

import numba as nb
import numpy as np
from numba.extending import is_jitted, register_jitable
from numba.extending import overload as nb_overload

from ...fields import DataFieldBase, VectorField
from ...grids import DimensionError, DomainError, GridBase
from ...grids.boundaries.axes import BoundariesBase, BoundariesList, BoundariesSetter
from ...grids.boundaries.local import BCBase, UserBC
from ...tools.cache import cached_method
from ...tools.config import is_hpc_environment
from ...tools.typing import OperatorInfo
from ..numpy.backend import NumpyBackend

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from numpy.typing import DTypeLike

    from ...grids.boundaries.axis import BoundaryAxisBase
    from ...pdes import PDEBase
    from ...solvers.base import SolverBase
    from ...tools.expressions import ExpressionBase, TensorExpression
    from ...tools.typing import (
        BinaryOperatorImplType,
        FloatingArray,
        GhostCellSetter,
        InexactArray,
        Number,
        NumberOrArray,
        NumericArray,
        OperatorType,
        StepperType,
        TField,
        TFunc,
    )


class NumbaBackend(NumpyBackend):

    implementation = "numba"

    def compile_function(self, func: TFunc, **kwargs) -> TFunc:
        """General method that compiles a user function.

        Args:
            func (callable):
                The function that needs to be compiled for this backend
            **kwargs:
                Additional arguments forwarded to :func:`pde.backends.numba.utils.jit`
        """
        from .utils import jit

        return jit(backend=self, **kwargs)(func)

    def use_multithreading(self) -> bool:
        """Determine whether multithreading should be used in numba-compiled code.

        This method checks the configuration setting for `numba.multithreading` and
        determines whether multithreading should be enabled based on the value of this
        setting. The possible values for `numba.multithreading` are:
        - 'always': Multithreading is always enabled.
        - 'never': Multithreading is never enabled.
        - 'only_local': Multithreading is enabled only if the code is not running in a
        high-performance computing (HPC) environment.

        Returns:
            bool: True if multithreading should be enabled, False otherwise.

        Raises:
            ValueError: If the `numba.multithreading` setting is not one of the expected
            values ('always', 'never', 'only_local').
        """
        setting = self._config_parameter("multithreading")
        if setting == "always":
            return True
        if setting == "never":
            return False
        if setting == "only_local":
            return not is_hpc_environment()
        msg = (
            "Parameter `backend.numba.multithreading` must be in {'always', 'never', "
            f"'only_local'}}, not `{setting}`"
        )
        raise ValueError(msg)

    def get_registered_operators(self, grid_id: GridBase | type[GridBase]) -> set[str]:
        """Returns all operators defined for a backend.

        Args:
            grid_id (:class:`~pde.grid.base.GridBase` or its type):
                Grid for which the operator need to be returned
        """
        operators = super().get_registered_operators(grid_id)

        for ax in getattr(grid_id, "axes", []):
            operators |= {
                f"d_d{ax}",
                f"d_d{ax}_forward",
                f"d_d{ax}_backward",
                f"d2_d{ax}2",
            }

        return operators

    def get_operator_info(
        self, grid: GridBase, operator: str | OperatorInfo
    ) -> OperatorInfo:
        """Return the operator defined for this backend.

        Args:
            grid (:class:`~pde.grid.base.GridBase`):
                Grid for which the operator is needed
            operator (str):
                Identifier for the operator. Some examples are 'laplace', 'gradient', or
                'divergence'. The registered operators for this grid can be obtained
                from the :attr:`~pde.grids.base.GridBase.operators` attribute.

        Returns:
            :class:`~pde.grids.base.OperatorInfo`: information for the operator
        """
        if isinstance(operator, OperatorInfo):
            return operator
        assert isinstance(operator, str)

        try:
            return super().get_operator_info(grid, operator)

        except NotImplementedError:
            if operator.startswith("d_d"):
                from .operators.common import make_derivative

                axis_name = operator[len("d_d") :]
                for direction in ["central", "forward", "backward"]:
                    if axis_name.endswith("_" + direction):
                        method = direction
                        axis_name = axis_name[: -len("_" + direction)]
                        break
                else:
                    method = "central"

                axis_id = grid.axes.index(axis_name)
                factory = functools.partial(
                    make_derivative,
                    axis=axis_id,
                    method=method,  # type: ignore
                )
                return OperatorInfo(factory, rank_in=0, rank_out=0, name=operator)

            if operator.startswith("d2_d") and operator.endswith("2"):
                from .operators.common import make_derivative2

                axis_id = grid.axes.index(operator[len("d2_d") : -1])
                factory = functools.partial(make_derivative2, axis=axis_id)
                return OperatorInfo(factory, rank_in=0, rank_out=0, name=operator)

        op_list = ", ".join(sorted(self.get_registered_operators(grid)))
        msg = (
            f"'{operator}' is not defined for {grid.__class__.__name__} on backend "
            f"{self.__class__.__name__}. Operators can be added using the "
            f"`register_operator` method. Defined operators: {op_list})."
        )
        raise NotImplementedError(msg)

    def _make_local_ghost_cell_setter(self, bc: BCBase) -> GhostCellSetter:
        """Return function that sets the ghost cells for a particular side of an axis.

        Args:
            bc (:class:`~pde.grids.boundaries.local.BCBase`):
                Defines the boundary conditions for a particular side, for which the
                setter should be defined.

        Returns:
            Callable with signature :code:`(data_full: NumericArray, args=None)`, which
            sets the ghost cells of the full data, potentially using additional
            information in `args` (e.g., the time `t` during solving a PDE)
        """
        from ._boundaries import make_virtual_point_evaluator

        normal = bc.normal
        axis = bc.axis

        vp_idx = bc.grid.shape[bc.axis] + 1 if bc.upper else 0
        np_idx = bc._get_value_cell_index(with_ghost_cells=False)
        vp_value = make_virtual_point_evaluator(bc)

        if bc.grid.num_axes == 1:  # 1d grid

            @register_jitable
            def ghost_cell_setter(data_full: NumericArray, args=None) -> None:
                """Helper function setting the conditions on all axes."""
                data_valid = data_full[..., 1:-1]
                val = vp_value(data_valid, (np_idx,), args=args)
                if normal:
                    data_full[..., axis, vp_idx] = val
                else:
                    data_full[..., vp_idx] = val

        elif bc.grid.num_axes == 2:  # 2d grid
            if bc.axis == 0:
                num_y = bc.grid.shape[1]

                @register_jitable
                def ghost_cell_setter(data_full: NumericArray, args=None) -> None:
                    """Helper function setting the conditions on all axes."""
                    data_valid = data_full[..., 1:-1, 1:-1]
                    for j in range(num_y):
                        val = vp_value(data_valid, (np_idx, j), args=args)
                        if normal:
                            data_full[..., axis, vp_idx, j + 1] = val
                        else:
                            data_full[..., vp_idx, j + 1] = val

            elif bc.axis == 1:
                num_x = bc.grid.shape[0]

                @register_jitable
                def ghost_cell_setter(data_full: NumericArray, args=None) -> None:
                    """Helper function setting the conditions on all axes."""
                    data_valid = data_full[..., 1:-1, 1:-1]
                    for i in range(num_x):
                        val = vp_value(data_valid, (i, np_idx), args=args)
                        if normal:
                            data_full[..., axis, i + 1, vp_idx] = val
                        else:
                            data_full[..., i + 1, vp_idx] = val

        elif bc.grid.num_axes == 3:  # 3d grid
            if bc.axis == 0:
                num_y, num_z = bc.grid.shape[1:]

                @register_jitable
                def ghost_cell_setter(data_full: NumericArray, args=None) -> None:
                    """Helper function setting the conditions on all axes."""
                    data_valid = data_full[..., 1:-1, 1:-1, 1:-1]
                    for j in range(num_y):
                        for k in range(num_z):
                            val = vp_value(data_valid, (np_idx, j, k), args=args)
                            if normal:
                                data_full[..., axis, vp_idx, j + 1, k + 1] = val
                            else:
                                data_full[..., vp_idx, j + 1, k + 1] = val

            elif bc.axis == 1:
                num_x, num_z = bc.grid.shape[0], bc.grid.shape[2]

                @register_jitable
                def ghost_cell_setter(data_full: NumericArray, args=None) -> None:
                    """Helper function setting the conditions on all axes."""
                    data_valid = data_full[..., 1:-1, 1:-1, 1:-1]
                    for i in range(num_x):
                        for k in range(num_z):
                            val = vp_value(data_valid, (i, np_idx, k), args=args)
                            if normal:
                                data_full[..., axis, i + 1, vp_idx, k + 1] = val
                            else:
                                data_full[..., i + 1, vp_idx, k + 1] = val

            elif bc.axis == 2:
                num_x, num_y = bc.grid.shape[:2]

                @register_jitable
                def ghost_cell_setter(data_full: NumericArray, args=None) -> None:
                    """Helper function setting the conditions on all axes."""
                    data_valid = data_full[..., 1:-1, 1:-1, 1:-1]
                    for i in range(num_x):
                        for j in range(num_y):
                            val = vp_value(data_valid, (i, j, np_idx), args=args)
                            if normal:
                                data_full[..., axis, i + 1, j + 1, vp_idx] = val
                            else:
                                data_full[..., i + 1, j + 1, vp_idx] = val

        else:
            msg = "Too many axes"
            raise NotImplementedError(msg)

        if isinstance(bc, UserBC):

            @register_jitable
            def ghost_cell_setter_wrapped(data_full: NumericArray, args=None) -> None:
                pass

            return ghost_cell_setter_wrapped  # type: ignore
        return ghost_cell_setter  # type: ignore

    def _make_axis_ghost_cell_setter(
        self, bc_axis: BoundaryAxisBase
    ) -> GhostCellSetter:
        """Return function that sets the ghost cells for a particular axis.

        Args:
            bc_axis (:class:`~pde.grids.boundaries.axis.BoundaryAxisBase`):
                Defines the boundary conditions for a particular axis, for which the
                setter should be defined.

        Returns:
            Callable with signature :code:`(data_full: NumericArray, args=None)`, which
            sets the ghost cells of the full data, potentially using additional
            information in `args` (e.g., the time `t` during solving a PDE)
        """
        ghost_cell_setter_low = self._make_local_ghost_cell_setter(bc_axis.low)
        ghost_cell_setter_high = self._make_local_ghost_cell_setter(bc_axis.high)

        @register_jitable
        def ghost_cell_setter(data_full: NumericArray, args=None) -> None:
            """Helper function setting the conditions on all axes."""
            ghost_cell_setter_high(data_full, args=args)
            ghost_cell_setter_low(data_full, args=args)

        return ghost_cell_setter  # type: ignore

    def make_ghost_cell_setter(self, bcs: BoundariesBase) -> GhostCellSetter:
        """Return function that sets the ghost cells on a full array.

        Args:
            bcs (:class:`~pde.grids.boundaries.axes.BoundariesBase`):
                Defines the boundary conditions for a particular grid, for which the
                setter should be defined.

        Returns:
            Callable with signature :code:`(data_full: NumericArray, args=None)`, which
            sets the ghost cells of the full data, potentially using additional
            information in `args` (e.g., the time `t` during solving a PDE)
        """
        if isinstance(bcs, BoundariesList):
            ghost_cell_setters = tuple(
                self._make_axis_ghost_cell_setter(bc_axis) for bc_axis in bcs
            )


            def chain(
                fs: Sequence[GhostCellSetter], inner: GhostCellSetter | None = None
            ) -> GhostCellSetter:
                """Helper function composing setters of all axes recursively."""

                first, rest = fs[0], fs[1:]

                if inner is None:

                    @register_jitable
                    def wrap(data_full: NumericArray, args=None) -> None:
                        first(data_full, args=args)

                else:

                    @register_jitable
                    def wrap(data_full: NumericArray, args=None) -> None:
                        inner(data_full, args=args)
                        first(data_full, args=args)

                if rest:
                    return chain(rest, wrap)
                return wrap  # type: ignore

            return chain(ghost_cell_setters)

        if isinstance(bcs, BoundariesSetter):
            return self.compile_function(bcs._setter)

        msg = f"Cannot handle following boundary conditions: {bcs}"
        raise NotImplementedError(msg)

    @cached_method()
    def make_operator(
        self,
        grid: GridBase,
        operator: str | OperatorInfo,
        *,
        bcs: BoundariesBase,
        dtype: DTypeLike | None = None,
        **kwargs,
    ) -> OperatorType:
        """Return a compiled function applying an operator with boundary conditions.

        Args:
            grid (:class:`~pde.grid.base.GridBase`):
                Grid for which the operator is needed
            operator (str):
                Identifier for the operator. Some examples are 'laplace', 'gradient', or
                'divergence'. The registered operators for this grid can be obtained
                from the :attr:`~pde.grids.base.GridBase.operators` attribute.
            bcs (:class:`~pde.grids.boundaries.axes.BoundariesBase`, optional):
                The boundary conditions used before the operator is applied
            dtype (numpy dtype):
                The data type of the field.
            **kwargs:
                Specifies extra arguments influencing how the operator is created.

        The returned function takes the discretized data on the grid as an input and
        returns the data to which the operator `operator` has been applied. The function
        only takes the valid grid points and allocates memory for the ghost points
        internally to apply the boundary conditions specified as `bc`. Note that the
        function supports an optional argument `out`, which if given should provide
        space for the valid output array without the ghost cells. The result of the
        operator is then written into this output array.

        The function also accepts an optional parameter `args`, which is forwarded to
        `set_ghost_cells`. This allows setting boundary conditions based on external
        parameters, like time. Note that since the returned operator will always be
        compiled by Numba, the arguments need to be compatible with Numba. The
        following example shows how to pass the current time `t`:

        Returns:
            callable: the function that applies the operator. This function has the
            signature (arr: NumericArray, out: NumericArray = None, args=None).
        """
        operator_info = self.get_operator_info(grid, operator)
        operator_raw = operator_info.factory(grid, backend=self, **kwargs)

        shape_in_valid = (grid.dim,) * operator_info.rank_in + grid.shape
        shape_in_full = (grid.dim,) * operator_info.rank_in + grid._shape_full
        shape_out = (grid.dim,) * operator_info.rank_out + grid.shape

        def apply_op(
            arr: NumericArray, out: NumericArray | None = None, args=None
        ) -> NumericArray:
            """Set boundary conditions and apply operator."""
            if arr.shape != shape_in_valid:
                msg = f"Incompatible shapes {arr.shape} != {shape_in_valid}"
                raise ValueError(msg)

            if out is None:
                out = np.empty(shape_out, dtype=arr.dtype)
            elif out.shape != shape_out:
                msg = f"Incompatible shapes {out.shape} != {shape_out}"
                raise ValueError(msg)

            arr_full = np.empty(shape_in_full, dtype=arr.dtype)
            arr_full[(..., *grid._idx_valid)] = arr  # type: ignore
            bcs.set_ghost_cells(arr_full, args=args)

            operator_raw(arr_full, out)  # type: ignore

            return out

        set_valid_and_bcs = self.make_full_data_setter(bcs=bcs)

        if not is_jitted(operator_raw):
            operator_raw = self.compile_function(operator_raw)

        @nb_overload(apply_op, inline="always")
        def apply_op_ol(
            arr: NumericArray, out: NumericArray | None = None, args=None
        ) -> NumericArray:
            pass

        @self.compile_function
        def apply_op_compiled(
            arr: NumericArray, out: NumericArray | None = None, args=None
        ) -> NumericArray:
            pass

        return apply_op_compiled

    def _make_local_integrator(
        self, grid: GridBase
    ) -> Callable[[NumericArray], NumberOrArray]:
        pass

    def make_integrator(  # type: ignore
        self, grid: GridBase
    ) -> Callable[[NumericArray], NumberOrArray]:
        pass

    def make_inner_prod_operator(
        self, field: DataFieldBase, *, conjugate: bool = True
    ) -> BinaryOperatorImplType:
        """Return operator calculating the dot product between two fields.

        This supports both products between two vectors as well as products
        between a vector and a tensor.

        Args:
            field (:class:`~pde.fields.datafield_base.DataFieldBase`):
                Field for which the inner product is defined
            conjugate (bool):
                Whether to use the complex conjugate for the second operand

        Returns:
            function that takes two instance of :class:`~numpy.ndarray`, which contain
            the discretized data of the two operands. An optional third argument can
            specify the output array to which the result is written.
        """
        from .utils import get_common_numba_dtype

        dot = super().make_inner_prod_operator(field, conjugate=conjugate)

        dim = field.grid.dim
        num_axes = field.grid.num_axes

        @register_jitable
        def maybe_conj(arr: NumericArray) -> NumericArray:
            """Helper function implementing optional conjugation."""
            return arr.conj() if conjugate else arr

        def get_rank(arr: nb.types.Type | nb.types.Optional) -> int:
            """Determine rank of field with type `arr`"""
            arr_typ = arr.type if isinstance(arr, nb.types.Optional) else arr
            if not isinstance(arr_typ, (np.ndarray, nb.types.Array)):
                msg = f"Dot argument must be array, not  {arr_typ.__class__}"
                raise nb.errors.TypingError(msg)
            rank = arr_typ.ndim - num_axes
            if rank < 1:
                msg = (
                    f"Rank={rank} too small for dot product. Use a normal product "
                    "instead."
                )
                raise nb.NumbaTypeError(msg)
            return rank

        @nb_overload(dot, inline="always")
        def dot_ol(
            a: NumericArray, b: NumericArray, out: NumericArray | None = None
        ) -> NumericArray:
            pass

        @self.compile_function
        def dot_compiled(
            a: NumericArray, b: NumericArray, out: NumericArray | None = None
        ) -> NumericArray:
            pass

        return dot_compiled

    def make_outer_prod_operator(self, field: DataFieldBase) -> BinaryOperatorImplType:
        """Return operator calculating the outer product between two fields.

        This supports typically only supports products between two vector fields.

        Args:
            field (:class:`~pde.fields.datafield_base.DataFieldBase`):
                Field for which the outer product is defined

        Returns:
            function that takes two instance of :class:`~numpy.ndarray`, which contain
            the discretized data of the two operands. An optional third argument can
            specify the output array to which the result is written.
        """
        from .utils import get_common_numba_dtype

        if not isinstance(field, VectorField):
            msg = "Can only define outer product between vector fields"
            raise TypeError(msg)

        def outer(
            a: NumericArray, b: NumericArray, out: NumericArray | None = None
        ) -> NumericArray:
            """Calculate the outer product using numpy."""
            return np.einsum("i...,j...->ij...", a, b, out=out)


        dim = field.grid.dim
        num_axes = field.grid.num_axes

        def check_rank(arr: nb.types.Type | nb.types.Optional) -> None:
            """Determine rank of field with type `arr`"""
            arr_typ = arr.type if isinstance(arr, nb.types.Optional) else arr
            if not isinstance(arr_typ, (np.ndarray, nb.types.Array)):
                msg = f"Arguments must be array, not  {arr_typ.__class__}"
                raise nb.errors.TypingError(msg)
            assert arr_typ.ndim == 1 + num_axes

        @register_jitable
        def calc(a: NumericArray, b: NumericArray, out: NumericArray) -> NumericArray:
            """Calculate outer product between fields `a` and `b`"""
            for i in range(dim):
                for j in range(dim):
                    out[i, j, :] = a[i] * b[j]
            return out

        @nb_overload(outer, inline="always")
        def outer_ol(
            a: NumericArray, b: NumericArray, out: NumericArray | None = None
        ) -> NumericArray:
            pass

        @self.compile_function
        def outer_compiled(
            a: NumericArray, b: NumericArray, out: NumericArray | None = None
        ) -> NumericArray:
            pass

        return outer_compiled

    def make_interpolator(
        self,
        field: DataFieldBase,
        *,
        fill: Number | None = None,
        with_ghost_cells: bool = False,
    ) -> Callable[[FloatingArray, NumericArray], NumberOrArray]:
        pass

    def make_inserter(
        self, grid: GridBase, *, with_ghost_cells: bool = False
    ) -> Callable[[InexactArray, FloatingArray, NumberOrArray], None]:
        pass

    def make_pde_rhs(
        self, eq: PDEBase, state: TField
    ) -> Callable[[NumericArray, float], NumericArray]:
        pass

    def make_expression_function(
        self,
        expression: ExpressionBase,
        *,
        single_arg: bool = False,
        user_funcs: dict[str, Callable] | None = None,
    ) -> Callable[..., NumberOrArray]:
        """Return a function evaluating an expression.

        Args:
            expression (:class:`~pde.tools.expression.ExpressionBase`):
                The expression that is converted to a function
            single_arg (bool):
                Determines whether the returned function accepts all variables in a
                single argument as an array or whether all variables need to be
                supplied separately.
            user_funcs (dict):
                Additional functions that can be used in the expression.

        Returns:
            function: the function
        """
        import sympy
        from sympy.printing.pycode import PythonCodePrinter

        from ...tools.expressions import SPECIAL_FUNCTIONS

        user_functions = expression.user_funcs.copy()
        if user_funcs is not None:
            user_functions.update(user_funcs)
        user_functions.update(SPECIAL_FUNCTIONS)

        def compile_func(func):
            if isinstance(func, np.ufunc):
                return self.compile_function(lambda *args: func(*args))
            return self.compile_function(func)

        user_functions = {k: compile_func(v) for k, v in user_functions.items()}


        class ListArrayPrinter(PythonCodePrinter):

            def _print_ImmutableDenseNDimArray(self, arr):
                pass

        printer = ListArrayPrinter(
            {
                "fully_qualified_modules": False,
                "inline": True,
                "allow_unknown_functions": True,
                "user_functions": {k: k for k in user_functions},
            }
        )

        variables = (expression.vars,) if single_arg else tuple(expression.vars)
        constants = tuple(expression.consts)

        self._logger.info("Parse sympy expression `%s`", expression._sympy_expr)
        func = sympy.lambdify(
            variables + constants,
            expression._sympy_expr,
            modules=[user_functions, "numpy"],
            printer=printer,
        )

        if constants:
            const_values = tuple(expression.consts[c] for c in constants)

            func = register_jitable(func)

            def result(*args):
                pass

        else:
            result = func
        return self.compile_function(result)

    def _make_expression_array(
        self, expression: TensorExpression, *, single_arg: bool = True
    ) -> Callable[[NumericArray, NumericArray | None], NumericArray]:
        pass

    def make_mpi_synchronizer(
        self, operator: int | str = "MAX"
    ) -> Callable[[float], float]:
        pass

    def make_gaussian_noise(
        self, field: TField, *, rng: np.random.Generator
    ) -> Callable[[], NumericArray]:
        pass

    def make_stepper(self, solver: SolverBase, state: TField) -> StepperType:
        pass

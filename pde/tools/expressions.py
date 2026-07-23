
from __future__ import annotations

import copy
import logging
import numbers
import re
import warnings
from abc import ABCMeta, abstractmethod
from typing import TYPE_CHECKING, Any, Union

import numpy as np
import sympy
from scipy import special
from sympy.core import basic

from ..fields.base import FieldBase
from ..fields.collection import FieldCollection
from ..fields.datafield_base import DataFieldBase
from ..grids.boundaries.local import BCDataError
from .cache import cached_method, cached_property
from .docstrings import fill_in_docstring
from .misc import number, number_array
from .typing import Number, NumberOrArray, NumericArray

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from ..backends.base import BackendBase
    from ..grids.base import GridBase
    from ..grids.boundaries.axes import BoundariesData


_base_logger = logging.getLogger(__name__)
""":class:`logging.Logger`: Logger for expressions."""


@fill_in_docstring
def parse_number(
    expression: str | Number, variables: Mapping[str, Number] | None = None
) -> Number:
    r"""Return a number compiled from an expression.

    Warning:
        {WARNING_EXEC}

    Args:
        expression (str or Number):
            An expression that can be interpreted as a number
        variables (dict):
            A dictionary of values that replace variables in the expression

    Returns:
        Number: the calculated value
    """
    from sympy.parsing import sympy_parser

    if variables is None:
        variables = {}

    expr = sympy_parser.parse_expr(str(expression))
    try:
        value = number(expr.subs(variables))
    except TypeError as err:
        if not err.args:
            err.args = ("",)
        err.args = (*err.args, f"Expression: `{expr}`")
        raise

    return value


SPECIAL_FUNCTIONS: dict[str, Callable] = {
    "Heaviside": np.heaviside,
    "hypot": np.hypot,
    "erf": special.erf,
}


def parse_expr_guarded(expression: str, symbols=None, functions=None) -> basic.Basic:
    """Parse an expression using sympy with extra guards.

    This function essentially uses :func:`~sympy.parse_expr`, albeit with a carefully
    curated dictionary for local variables so extra symbols and functions are not parsed
    as sympy functions. We also treat the heaviside function specially, since we
    otherwise could only support very specific syntax.

    Args:
        expression (str):
            The expression to be parsed
        symbols:
            (nested) collection of symbols explicitly treated as symbols by sympy
        functions:
            (nested) collection of symbols explicitly treated as functions by sympy

    Returns:
        :class:`sympy.core.basic.Basic`: The sympy expression
    """
    from sympy.parsing import sympy_parser

    local_dict = {}

    def fill_locals(element, sympy_cls):
        """Recursive function for obtaining all symbols.

        Args:
            element: Element to process (can be a string or iterable)
            sympy_cls: Sympy class to use for creating symbols
        """
        if isinstance(element, str):
            local_dict[element] = sympy_cls(element)
        elif hasattr(element, "__iter__"):
            for el in element:
                fill_locals(el, sympy_cls)

    fill_locals(symbols, sympy_cls=sympy.Symbol)
    fill_locals(functions, sympy_cls=sympy.Function)

    expr = sympy_parser.parse_expr(expression, local_dict=local_dict)

    def substitute(expr):
        """Helper function substituting expressions.

        Args:
            expr: The expression to substitute
        """
        if isinstance(expr, list):
            return [substitute(e) for e in expr]
        return expr.subs(sympy.Function("heaviside"), sympy.Heaviside)

    return substitute(expr)


ExpressionType = Union[float, str, NumericArray, basic.Basic, "ExpressionBase"]


class ExpressionBase(metaclass=ABCMeta):

    _logger: logging.Logger

    @fill_in_docstring
    def __init__(
        self,
        expression: basic.Basic,
        signature: Sequence[str | list[str]] | None = None,
        *,
        user_funcs: dict[str, Callable] | None = None,
        consts: dict[str, NumberOrArray] | None = None,
        repl: dict[str, str] | None = None,
    ):
        """
        Warning:
            {WARNING_EXEC}

        Args:
            expression (:class:`sympy.core.basic.Basic`):
                A sympy expression or array. This could for instance be an
                instance of :class:`~sympy.core.expr.Expr` or
                :class:`~sympy.tensor.array.ndim_array.NDimArray`.
            signature (list of str, optional):
                The signature defines which variables are expected in the expression.
                This is typically a list of strings identifying the variable names.
                Individual names can be specified as list, in which case any of these
                names can be used. The first item in such a list is the definite name
                and if another name of the list is used, the associated variable is
                renamed to the definite name. If signature is `None`, all variables in
                `expressions` are allowed.
            user_funcs (dict, optional):
                A dictionary with user defined functions that can be used in the
                expression.
            consts (dict, optional):
                A dictionary with user defined constants that can be used in the
                expression. The values of these constants should either be numbers or
                :class:`~numpy.ndarray`.
            repl (dict, optional):
                Replacements that are applied to symbols before turning the expression
                into a python equivalent.
        """
        try:
            self._sympy_expr = sympy.simplify(expression)
        except TypeError:
            self._sympy_expr = expression
        if repl is not None:
            self._sympy_expr = self._sympy_expr.subs(repl)
        self.user_funcs = {} if user_funcs is None else user_funcs
        self.consts = {} if consts is None else consts

        self._check_signature(signature)
        for name, value in self.consts.items():
            if isinstance(value, FieldBase):
                self._logger.warning(
                    "Constant `%(name)s` is a field, but expressions usually require "
                    "numerical arrays. Did you mean to use `%(name)s.data`?",
                    {"name": name},
                )

    def __init_subclass__(cls, **kwargs):
        """Initialize class-level attributes of subclasses.

        Args:
            **kwargs: Keyword arguments passed to parent class
        """
        super().__init_subclass__(**kwargs)
        cls._logger = _base_logger.getChild(cls.__qualname__)

    def __repr__(self):
        return f'{self.__class__.__name__}("{self.expression}", signature={self.vars})'

    def __eq__(self, other):
        """Compare this expression to another one.

        Args:
            other: The expression to compare to
        """
        if not isinstance(other, self.__class__):
            return NotImplemented
        if set(self.vars) != set(other.vars):
            return False

        if self.user_funcs != other.user_funcs or self.consts != other.consts:
            return False

        difference = sympy.simplify(self._sympy_expr - other._sympy_expr)
        if isinstance(self._sympy_expr, sympy.NDimArray):
            return difference == sympy.Array(np.zeros(self._sympy_expr.shape, int))
        return difference == 0

    @property
    def _free_symbols(self) -> set:
        pass

    @property
    def constant(self) -> bool:
        pass

    @property
    def complex(self) -> bool:
        """bool: whether the expression contains the imaginary unit I"""
        return sympy.I in self._sympy_expr.atoms()

    @property
    @abstractmethod
    def shape(self) -> tuple[int, ...]:
        """tuple: the shape of the tensor"""

    def _check_signature(self, signature: Sequence[str | list[str]] | None = None):
        pass

    @property
    def expression(self) -> str:
        pass

    @property
    def rank(self) -> int:
        """int: the rank of the expression"""
        return len(self.shape)

    def depends_on(self, variable: str) -> bool:
        """Determine whether the expression depends on `variable`

        Args:
            variable (str): the name of the variable to check for

        Returns:
            bool: whether the variable appears in the expression
        """
        if self.constant:
            return False
        return any(variable == str(symbol) for symbol in self._free_symbols)

    def get_function(
        self,
        backend: str | BackendBase = "numpy",
        *,
        single_arg: bool = False,
        user_funcs: dict[str, Callable] | None = None,
    ) -> Callable[..., NumberOrArray]:
        """Return a function evaluating expression for a particular backend.

        Args:
            backend (str):
                The backend (e.g., `numba` or `numpy`) for constructing the function
            single_arg (bool):
                Determines whether the returned function accepts all variables in a
                single argument as an array or whether all variables need to be
                supplied separately.
            user_funcs (dict):
                Additional functions that can be used in the expression.

        Returns:
            function: the function
        """
        from ..backends import get_backend

        return get_backend(backend).make_expression_function(
            self, single_arg=single_arg, user_funcs=user_funcs
        )

    def _get_function(
        self,
        single_arg: bool = False,
        user_funcs: dict[str, Callable] | None = None,
        prepare_compilation: bool = False,
    ) -> Callable[..., NumberOrArray]:
        pass

    @cached_method()
    def _get_function_cached(self) -> Callable[..., NumberOrArray]:
        pass

    def __call__(self, *args, **kwargs) -> NumberOrArray:
        """Return the value of the expression for the given values.

        Args:
            *args: Positional arguments passed to the expression
            **kwargs: Keyword arguments passed to the expression
        """
        return self._get_function_cached()(*args, **kwargs)

    @cached_method()
    def get_compiled(self, single_arg: bool = False) -> Callable[..., NumberOrArray]:
        pass


class ScalarExpression(ExpressionBase):

    shape: tuple[int, ...] = ()

    @fill_in_docstring
    def __init__(
        self,
        expression: ExpressionType = 0,
        signature: Sequence[str | list[str]] | None = None,
        *,
        user_funcs: dict[str, Callable] | None = None,
        consts: dict[str, NumberOrArray] | None = None,
        repl: dict[str, str] | None = None,
        explicit_symbols: Sequence[str] | None = None,
        allow_indexed: bool = False,
    ):
        """
        Warning:
            {WARNING_EXEC}

        Args:
            expression (str or float):
                The expression, either a number or a string that sympy can parse.
            signature (list of str):
                The signature defines which variables are expected in the expression.
                This is typically a list of strings identifying the variable names.
                Individual names can be specified as lists, in which case any of these
                names can be used. The first item in such a list is the definite name
                and if another name of the list is used, the associated variable is
                renamed to the definite name. If signature is `None`, all variables in
                `expressions` are allowed.
            user_funcs (dict, optional):
                A dictionary with user defined functions that can be used in the
                expression.
            consts (dict, optional):
                A dictionary with user defined constants that can be used in the
                expression. The values of these constants should either be numbers or
                :class:`~numpy.ndarray`.
            repl (dict, optional):
                Replacements that are applied to symbols before turning the expression
                into a python equivalent.
            explicit_symbols (list of str):
                List of symbols that need to be interpreted as general sympy symbols
            allow_indexed (bool):
                Whether to allow indexing of variables. If enabled, array variables are
                allowed to be indexed using square bracket notation.
        """
        self.allow_indexed = allow_indexed

        if isinstance(expression, ScalarExpression):
            sympy_expr = copy.copy(expression._sympy_expr)
            if signature is None:
                signature = expression.vars
            self.allow_indexed = expression.allow_indexed

            if user_funcs is None:
                user_funcs = expression.user_funcs
            else:
                user_funcs.update(expression.user_funcs)

            if consts is None:
                consts = expression.consts
            else:
                consts.update(expression.consts)

        elif callable(expression):
            msg = "Expression must be a string and not a function"
            raise TypeError(msg)

        elif isinstance(expression, numbers.Number):
            if np.iscomplex(expression):  # type: ignore
                sympy_expr = sympy.sympify(expression)
            else:
                sympy_expr = sympy.Float(expression)

        elif bool(expression):
            expression = self._prepare_expression(str(expression))
            sympy_expr = parse_expr_guarded(
                expression,
                symbols=[signature, consts, explicit_symbols],
                functions=user_funcs,
            )

        else:
            sympy_expr = sympy.Float(0)

        super().__init__(
            expression=sympy_expr,
            signature=signature,
            user_funcs=user_funcs,
            consts=consts,
            repl=repl,
        )

    def copy(self) -> ScalarExpression:
        """Return a copy of the current expression."""
        return self.__class__(self)

    @property
    def value(self) -> Number:
        pass

    @property
    def is_zero(self) -> bool:
        pass

    def __bool__(self) -> bool:
        """Tests whether the expression is nonzero."""
        return not self.constant or self.value != 0

    def __eq__(self, other):
        if not isinstance(other, self.__class__):
            return NotImplemented
        return super().__eq__(other) and self.allow_indexed == other.allow_indexed

    def _prepare_expression(self, expression: str) -> str:
        pass

    def _var_indexed(self, var: str) -> bool:
        pass

    def differentiate(self, var: str) -> ScalarExpression:
        pass

    @cached_property()
    def derivatives(self) -> TensorExpression:
        pass


class TensorExpression(ExpressionBase):

    @fill_in_docstring
    def __init__(
        self,
        expression: ExpressionType,
        signature: Sequence[str | list[str]] | None = None,
        *,
        user_funcs: dict[str, Callable] | None = None,
        consts: dict[str, NumberOrArray] | None = None,
        repl: dict[str, str] | None = None,
        explicit_symbols: Sequence[str] | None = None,
    ):
        """
        Warning:
            {WARNING_EXEC}

        Args:
            expression (str or float):
                The expression, either a number or a string that sympy can parse.
            signature (list of str):
                The signature defines which variables are expected in the expression.
                This is typically a list of strings identifying the variable names.
                Individual names can be specified as list, in which case any of these
                names can be used. The first item in such a list is the definite name
                and if another name of the list is used, the associated variable is
                renamed to the definite name. If signature is `None`, all variables in
                `expressions` are allowed.
            user_funcs (dict, optional):
                A dictionary with user defined functions that can be used in the
                expression.
            consts (dict, optional):
                A dictionary with user defined constants that can be used in the
                expression. The values of these constants should either be numbers or
                :class:`~numpy.ndarray`.
            repl (dict, optional):
                Replacements that are applied to symbols before turning the expression
                into a python equivalent.
            explicit_symbols (list of str):
                List of symbols that need to be interpreted as general sympy symbols
        """
        from sympy.tensor.array.ndim_array import ImmutableNDimArray

        if isinstance(expression, TensorExpression):
            sympy_expr = copy.copy(expression._sympy_expr)
            if user_funcs is None:
                user_funcs = expression.user_funcs
            else:
                user_funcs.update(expression.user_funcs)
            if consts is None:
                consts = expression.consts
            else:
                consts.update(expression.consts)

        elif isinstance(expression, (np.ndarray, list, tuple)):
            sympy_expr = sympy.Array(sympy.sympify(expression))

        elif isinstance(expression, ImmutableNDimArray):
            sympy_expr = expression

        else:
            sympy_expr_raw = parse_expr_guarded(
                str(expression),
                symbols=[signature, consts, explicit_symbols],
                functions=user_funcs,
            )
            sympy_expr = sympy.Array(sympy_expr_raw)

        super().__init__(
            expression=sympy_expr,
            signature=signature,
            user_funcs=user_funcs,
            consts=consts,
            repl=repl,
        )

    def __repr__(self):
        if self.shape == (0,):
            return f'{self.__class__.__name__}("[]", signature={self.vars})'
        return super().__repr__()

    @property
    def shape(self) -> tuple[int, ...]:
        pass

    @property
    def rank(self) -> int:
        """int: rank of the tensor expression"""
        return len(self.shape)

    def __getitem__(self, index):
        expr = self._sympy_expr[index]
        if isinstance(expr, sympy.Array):
            return TensorExpression(
                expr,
                signature=self.vars,
                user_funcs=self.user_funcs,
                consts=self.consts,
            )
        return ScalarExpression(
            expr,
            signature=self.vars,
            user_funcs=self.user_funcs,
            consts=self.consts,
        )

    @property
    def value(self):
        pass

    def differentiate(self, var: str) -> TensorExpression:
        pass

    @cached_property()
    def derivatives(self) -> TensorExpression:
        pass

    def get_compiled_array(
        self, single_arg: bool = True
    ) -> Callable[[NumericArray, NumericArray | None], NumericArray]:
        pass


@fill_in_docstring
def evaluate(
    expression: str,
    fields: dict[str, DataFieldBase] | FieldCollection,
    *,
    bc: BoundariesData = "auto_periodic_neumann",
    bc_ops: dict[str, BoundariesData] | None = None,
    user_funcs: dict[str, Callable] | None = None,
    consts: dict[str, NumberOrArray] | None = None,
    backend: str | BackendBase = "numpy",
    label: str | None = None,
) -> DataFieldBase:
    """Evaluate an expression involving fields.

    Warning:
        {WARNING_EXEC}

    Args:
        expression (str):
            The expression, which is parsed by :mod:`sympy`. The expression may contain
            variables (i.e., fields and spatial coordinates of the grid), standard local
            mathematical operators defined by sympy, and the operators defined in the
            :mod:`pde` package. Note that operators need to be specified with their full
            name, i.e., `laplace` for a scalar Laplacian and `vector_laplace` for a
            Laplacian operating on a vector field. Moreover, the dot product between
            two vector fields can be denoted by using `dot(field1, field2)` in the
            expression, and `outer(field1, field2)` calculates an outer product.
            More information can be found in the
            :ref:`expression documentation <documentation-expressions>`.
        fields (dict or :class:`~pde.fields.collection.FieldCollection`):
            Dictionary of the fields involved in the expression. The dictionary keys
            specify the field names allowed in `expression`. Alternatively, `fields` can
            be a :class:`~pde.fields.collection.FieldCollection` with unique labels.
        bc:
            Boundary conditions for the operators used in the expression. The conditions
            here are applied to all operators that do not have a specialized condition
            given in `bc_ops`.
            {ARG_BOUNDARIES}
        bc_ops (dict):
            Special boundary conditions for some operators. The keys in this dictionary
            specify the operator to which the boundary condition will be applied.
        user_funcs (dict, optional):
            A dictionary with user defined functions that can be used in the expressions
            in `rhs`.
        consts (dict, optional):
            A dictionary with user defined constants that can be used in the expression.
            These can be either scalar numbers or fields defined on the same grid as the
            actual simulation.
        backend (str):
            The backend used to evaluate the expression
        label (str):
            Name of the field that is returned.

    Returns:
        :class:`pde.fields.base.DataFieldBase`: The resulting field. The rank of the
        returned field (and thus the precise class) is determined automatically.
    """
    from sympy.core.function import AppliedUndef

    from ..backends import get_backend
    from ..fields import VectorField

    backend = get_backend(backend)

    if consts is None:
        consts = {}

    if isinstance(fields, FieldCollection):
        fields_keys = fields.labels
        fields_values = fields.fields
        if len(set(fields_keys)) != len(fields_values):
            msg = "Field names need to be unique"
            raise RuntimeError(msg)
    elif isinstance(fields, dict):
        fields_keys = fields.keys()  # type: ignore
        fields_values = fields.values()  # type: ignore
    else:
        msg = "`fields` must be dict or FieldCollection"
        raise TypeError(msg)

    expr = ScalarExpression(expression, user_funcs=user_funcs, consts=consts)

    operators = {
        func.__class__.__name__
        for func in expr._sympy_expr.atoms(AppliedUndef)
        if func.__class__.__name__ not in expr.user_funcs
    }

    if bc_ops is None:
        bcs: dict[str, Any] = {"*": bc}
    else:
        bcs = dict(bc_ops)
        if "*" in bcs and bc != "auto_periodic_neumann":
            _base_logger.warning("Found default BCs in `bcs` and `bc_ops`")
        bcs["*"] = bc  # append default boundary conditions

    grid: GridBase | None = None
    for field in fields_values:
        if grid is None:
            grid = field.grid
        else:
            field.grid.assert_grid_compatible(grid)
    if grid is None:
        msg = "No fields given"
        raise ValueError(msg)


    name_overlap = set(fields_keys) & set(grid.axes)
    if name_overlap:
        msg = f"Coordinate {name_overlap} cannot be used as field name"
        raise ValueError(msg)

    bcs_used = set()
    ops: dict[str, Callable] = {}
    for func in operators:
        if func == "dot" or func == "inner":
            ops[func] = VectorField(grid).make_dot_operator(backend=backend)

        elif func == "outer":
            ops[func] = VectorField(grid).make_outer_prod_operator(backend=backend)

        else:
            for bc_key, bc in bcs.items():
                if bc_key == func or bc_key == "*":  # found a matching condition
                    bcs_used.add(bc_key)  # mark it as being used
                    break
            else:
                msg = (
                    f"Could not find suitable boundary condition for function `{func}`"
                )
                raise RuntimeError(msg)

            _base_logger.info("Using BC `%s` for operator `%s` in expression", bc, func)

            op_backend = "numba" if backend.implementation == "numpy" else backend
            try:
                ops[func] = grid.make_operator(func, bc=bc, backend=op_backend)
            except BCDataError:
                raise
            except ValueError:
                _base_logger.info(
                    "Assuming that sympy knows undefined operator `%s`", func
                )

    bcs_left = set(bcs.keys()) - bcs_used - {"*:*", "*"}
    if bcs_left:
        _base_logger.warning("Unused BCs: %s", sorted(bcs_left))

    signature = (*tuple(fields_keys), "none", "bc_args")

    if any(expr.depends_on(c) for c in grid.axes):

        signature += tuple(grid.axes)
        extra_args = tuple(
            backend.numpy_to_native(grid.cell_coords[..., i])
            for i in range(grid.num_axes)
        )

    else:
        extra_args = ()

    extra_vars = set(expr.vars) - set(signature)
    if extra_vars:
        extra_vars_str = ", ".join(sorted(extra_vars))
        msg = f"Undefined variable in expression: {extra_vars_str}"
        raise RuntimeError(msg)
    expr.vars = signature

    _base_logger.info("Expression has signature %s", signature)

    field_data = [backend.numpy_to_native(field.data) for field in fields_values]

    func = expr.get_function(single_arg=False, user_funcs=ops, backend=backend)
    if backend.implementation == "numba":
        from numba import types
        from numba.typed import Dict as NumbaDict

        bc_args = NumbaDict.empty(key_type=types.string, value_type=types.double)
    else:
        bc_args = {}
    result_data: NumericArray = func(*field_data, None, bc_args, *extra_args)  # type: ignore

    result_data = backend.native_to_numpy(result_data)
    if np.isscalar(result_data) or result_data.shape == ():
        result_data = np.broadcast_to(result_data, grid.shape)
    result_rank = result_data.ndim - grid.num_axes
    result_cls = DataFieldBase.get_class_by_rank(result_rank)
    return result_cls(grid, result_data, label=label)


__all__ = [
    "ExpressionBase",
    "ScalarExpression",
    "TensorExpression",
    "evaluate",
    "parse_number",
]

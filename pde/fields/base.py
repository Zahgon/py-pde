
from __future__ import annotations

import json
import logging
import warnings
from abc import ABCMeta, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeVar

import numpy as np
from typing_extensions import Self

from ..tools.plotting import napari_add_layers, napari_viewer

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import DTypeLike

    from ..grids.base import GridBase
    from ..tools.typing import NumberOrArray, NumericArray

_base_logger = logging.getLogger(__name__.rsplit(".", 1)[0])
""":class:`logging.Logger`: Base logger for fields."""

TField = TypeVar("TField", bound="FieldBase")


class RankError(TypeError):
    pass


class FieldBase(metaclass=ABCMeta):

    data_shape: tuple[int, ...]
    """tuple: the shape of the data at each grid point"""

    _subclasses: dict[str, type[FieldBase]] = {}  # all classes inheriting from this
    _grid: GridBase  # the grid on which the field is defined
    __data_full: NumericArray  # the data on the grid including ghost points
    _data_valid: NumericArray  # the valid data without ghost points
    _label: str | None  # name of the field
    _logger: logging.Logger  # logger instance to output information

    def __init__(
        self,
        grid: GridBase,
        data: NumericArray,
        *,
        label: str | None = None,
    ):
        """
        Args:
            grid (:class:`~pde.grids.base.GridBase`):
                Grid defining the space on which this field is defined
            data (:class:`~numpy.ndarray`, optional):
                Field values at the support points of the grid and the ghost cells
            label (str, optional):
                Name of the field
        """
        self._grid = grid
        self._data_full = data
        self.label = label

    def __init_subclass__(cls, **kwargs):
        """Initialize class-level attributes of subclasses."""
        super().__init_subclass__(**kwargs)

        cls._logger = _base_logger.getChild(cls.__qualname__)

        if cls is not FieldBase:
            if cls.__name__ in cls._subclasses:
                warnings.warn(f"Redefining class {cls.__name__}", stacklevel=2)
            cls._subclasses[cls.__name__] = cls

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state.pop("_cache_methods", None)  # delete method cache if present
        return state

    @property
    def data(self) -> NumericArray:
        pass

    @data.setter
    def data(self, value: NumberOrArray) -> None:
        pass

    @property
    def _idx_valid(self) -> tuple[slice, ...]:
        pass

    @property
    def _data_full(self) -> NumericArray:
        pass

    @_data_full.setter
    def _data_full(self, value: NumberOrArray) -> None:
        pass

    @property
    def _data_flat(self) -> NumericArray:
        pass

    @_data_flat.setter
    def _data_flat(self, value: NumericArray) -> None:
        pass

    @property
    def writeable(self) -> bool:
        pass

    @writeable.setter
    def writeable(self, value: bool) -> None:
        pass

    @property
    def label(self) -> str | None:
        pass

    @label.setter
    def label(self, value: str | None = None):
        pass

    @classmethod
    def from_state(
        cls, attributes: dict[str, Any], data: NumericArray | None = None
    ) -> FieldBase:
        """Create a field from given state.

        Args:
            attributes (dict):
                The attributes that describe the current instance
            data (:class:`~numpy.ndarray`, optional):
                Data values at the support points of the grid defining the field

        Returns:
            :class:`FieldBase`: The field created from the state
        """
        class_name = attributes.pop("class")

        if class_name == cls.__name__:
            msg = f"Cannot reconstruct abstract class `{class_name}`"
            raise RuntimeError(msg)

        return cls._subclasses[class_name].from_state(attributes, data)

    @classmethod
    def from_file(cls, filename: str) -> FieldBase:
        pass

    @classmethod
    def _from_hdf_dataset(cls, dataset) -> FieldBase:
        pass

    @property
    def grid(self) -> GridBase:
        pass

    def to_file(self, filename: str, **kwargs) -> None:
        pass

    def _write_hdf_dataset(self, hdf_path, key: str = "data") -> None:
        pass

    def _write_to_image(self, filename: str, **kwargs):
        pass

    @abstractmethod
    def copy(
        self: TField, *, label: str | None = None, dtype: DTypeLike | None = None
    ) -> TField:
        """Return a new field with the data (but not the grid) copied.

        Args:
            label (str, optional):
                Name of the returned field
            dtype (numpy dtype):
                The data type of the field. If omitted, it will be determined from
                `data` automatically or the dtype of the current field is used.

        Returns:
            :class:`DataFieldBase`: A copy of the current field
        """

    def assert_field_compatible(
        self, other: FieldBase, accept_scalar: bool = False
    ) -> None:
        """Checks whether `other` is compatible with the current field.

        Args:
            other (FieldBase):
                The other field this one is compared to
            accept_scalar (bool, optional):
                Determines whether it is acceptable that `other` is an instance of
                :class:`~pde.fields.scalar.ScalarField`.
        """
        from .scalar import ScalarField

        is_scalar = accept_scalar and isinstance(other, ScalarField)
        class_compatible = self.__class__ == other.__class__ or is_scalar
        if not class_compatible:
            msg = f"Fields {self} and {other} are incompatible"
            raise TypeError(msg)

        if not self.grid.compatible_with(other.grid):
            msg = f"Grids {self.grid} and {other.grid} are incompatible"
            raise ValueError(msg)

    @property
    def dtype(self) -> DTypeLike:
        """:class:`~DTypeLike`: the numpy dtype of the underlying data."""
        return self.data.dtype

    @property
    def is_complex(self) -> bool:
        pass

    @property
    def attributes(self) -> dict[str, Any]:
        pass

    @property
    def attributes_serialized(self) -> dict[str, str]:
        pass

    @classmethod
    def unserialize_attributes(cls, attributes: dict[str, str]) -> dict[str, Any]:
        """Unserializes the given attributes.

        Args:
            attributes (dict):
                The serialized attributes

        Returns:
            dict: The unserialized attributes
        """
        class_name = json.loads(attributes["class"])

        if class_name == cls.__name__:
            msg = f"Cannot reconstruct abstract class `{class_name}`"
            raise RuntimeError(msg)

        return cls._subclasses[class_name].unserialize_attributes(attributes)

    def __eq__(self, other):
        """Test fields for equality, ignoring the label."""
        if not isinstance(other, self.__class__):
            return NotImplemented
        return self.grid == other.grid and np.array_equal(self.data, other.data)

    def _unary_operation(self, op: Callable) -> Self:
        """Perform an unary operation on this field.

        Args:
            op (callable):
                A function calculating the result

        Returns:
            :class:`FieldBase`: An field that contains the result of the operation.
        """
        return self.__class__(grid=self.grid, data=op(self.data), label=self.label)

    @property
    def real(self) -> Self:
        """:class:`FieldBase`: Real part of the field."""
        return self._unary_operation(np.real)

    @property
    def imag(self) -> Self:
        """:class:`FieldBase`: Imaginary part of the field."""
        return self._unary_operation(np.imag)

    def conjugate(self) -> Self:
        pass

    def __neg__(self):
        """Return the negative of the current field.

        :class:`FieldBase`: The negative of the current field
        """
        return self._unary_operation(np.negative)

    def _binary_operation(
        self, other, op: Callable, scalar_second: bool = True
    ) -> FieldBase:
        pass

    def _binary_operation_inplace(
        self, other, op_inplace: Callable, scalar_second: bool = True
    ) -> Self:
        pass

    def __add__(self, other) -> FieldBase:
        """Add two fields."""
        return self._binary_operation(other, np.add, scalar_second=False)

    __radd__ = __add__

    def __iadd__(self, other) -> Self:
        """Add `other` to the current field."""
        return self._binary_operation_inplace(other, np.add, scalar_second=False)

    def __sub__(self, other) -> FieldBase:
        """Subtract two fields."""
        return self._binary_operation(other, np.subtract, scalar_second=False)

    def __rsub__(self, other) -> FieldBase:
        """Subtract two fields."""
        return self._binary_operation(
            other, lambda x, y, out: np.subtract(y, x, out=out), scalar_second=False
        )

    def __isub__(self, other) -> Self:
        """Add `other` to the current field."""
        return self._binary_operation_inplace(other, np.subtract, scalar_second=False)

    def __mul__(self, other) -> FieldBase:
        """Multiply field by value."""
        return self._binary_operation(other, np.multiply, scalar_second=False)

    __rmul__ = __mul__

    def __imul__(self, other) -> Self:
        """Multiply field by value."""
        return self._binary_operation_inplace(other, np.multiply, scalar_second=False)

    def __truediv__(self, other) -> FieldBase:
        """Divide field by value."""
        return self._binary_operation(other, np.true_divide, scalar_second=True)

    def __rtruediv__(self, other) -> FieldBase:
        """Divide field by value."""

        def rdivision(x, y, **kwargs):
            pass

        return self._binary_operation(other, rdivision, scalar_second=True)

    def __itruediv__(self, other) -> Self:
        """Divide field by value."""
        return self._binary_operation_inplace(other, np.true_divide, scalar_second=True)

    def __pow__(self, exponent: float) -> FieldBase:
        """Raise data of the field to a certain power."""
        if not np.isscalar(exponent):
            msg = "Only scalar exponents are supported"
            raise NotImplementedError(msg)
        return self._binary_operation(exponent, np.power, scalar_second=True)

    def __ipow__(self, exponent: float) -> Self:
        """Raise data of the field to a certain power in-place."""
        if not np.isscalar(exponent):
            msg = "Only scalar exponents are supported"
            raise NotImplementedError(msg)
        self.data **= exponent  # type: ignore
        return self

    def apply(
        self,
        func: Callable | str,
        out: Self | None = None,
        *,
        label: str | None = None,
        evaluate_args: dict[str, Any] | None = None,
    ) -> Self:
        """Applies a function/expression to the data and returns it as a field.

        Args:
            func (callable or str):
                (Vectorized) function being applied to the data or an expression
                that can be parsed using sympy (:func:`~pde.tools.expressions.evaluate`
                is used in this case). The local field values can be accessed using the
                field labels for a field collection and via the variable `c` otherwise.
            out (FieldBase, optional):
                Optional field into which the data is written
            label (str, optional):
                Name of the returned field
            evaluate_args (dict):
                Additional arguments passed to :func:`~pde.tools.expressions.evaluate`.
                Only used when `func` is a string.

        Returns:
            :class:`FieldBase`: Field with new data. Identical to `out` if given.
        """
        from .datafield_base import DataFieldBase  # avoid circular import

        if isinstance(func, str):
            from ..tools.expressions import evaluate
            from .collection import FieldCollection

            if evaluate_args is None:
                evaluate_args = {}
            if isinstance(self, DataFieldBase):
                fields: dict[str, DataFieldBase] = {"c": self}
                if self.label is not None:
                    fields[self.label] = self
                result = evaluate(func, fields, **evaluate_args)
            elif isinstance(self, FieldCollection):
                result = evaluate(func, self, **evaluate_args)
            else:
                msg = "self must be DataFieldBase or FieldCollection"
                raise TypeError(msg)

            if out is None:
                out = result  # type: ignore
            else:
                result.assert_field_compatible(out)
                out.data[...] = result.data

        elif callable(func):
            if out is None:
                out = self.copy(label=label)
            else:
                self.assert_field_compatible(out)
            out.data[...] = func(self.data)

        else:
            msg = "`func` must be string or callable"
            raise TypeError(msg)

        if not isinstance(out, FieldBase):
            msg = "`out` must be of type `FieldBase`"
            raise TypeError(msg)
        if label:
            out.label = label
        return out

    @abstractmethod
    def get_line_data(
        self, scalar: str = "auto", extract: str = "auto"
    ) -> dict[str, Any]:
        """Return data for a line plot of the field.

        Args:
            scalar (str or int):
                The method for extracting scalars as described in
                :meth:`DataFieldBase.to_scalar`.
            extract (str):
                The method used for extracting the line data. See the docstring
                of the grid method `get_line_data` to find supported values.

        Returns:
            dict: Information useful for performing a line plot of the field
        """

    @abstractmethod
    def get_image_data(self) -> dict[str, Any]:
        r"""Return data for plotting an image of the field.

        Returns:
            dict: Information useful for plotting an image of the field
        """

    @abstractmethod
    def plot(self, *args, **kwargs):
        """Visualize the field."""

    @abstractmethod
    def _get_napari_data(self, **kwargs) -> dict[str, dict[str, Any]]:
        """Returns data for plotting this field using :mod:`napari`"""

    def plot_interactive(
        self, viewer_args: dict[str, Any] | None = None, **kwargs
    ) -> None:
        pass

    def split_mpi(
        self, decomposition: Literal["auto"] | int | list[int] = "auto"
    ) -> Self:
        pass

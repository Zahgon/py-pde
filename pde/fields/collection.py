
from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np

from ..tools.docstrings import fill_in_docstring
from ..tools.misc import number_array
from ..tools.plotting import PlotReference, plot_on_axes, plot_on_figure
from .base import FieldBase
from .datafield_base import DataFieldBase
from .scalar import ScalarField

if TYPE_CHECKING:
    from numpy.typing import DTypeLike

    from ..grids.base import GridBase
    from ..tools.typing import Number, NumberOrArray, NumericArray


class FieldCollection(FieldBase):

    def __init__(
        self,
        fields: Sequence[DataFieldBase] | Mapping[str, DataFieldBase],
        *,
        copy_fields: bool = False,
        label: str | None = None,
        labels: list[str | None] | _FieldLabels | None = None,
        dtype: DTypeLike | None = None,
    ):
        """
        Args:
            fields (sequence or mapping of :class:`DataFieldBase`):
                Sequence or mapping of the individual fields. If a mapping is used, the
                keys set the names of the individual fields.
            copy_fields (bool):
                Flag determining whether the individual fields given in `fields` are
                copied. Note that fields are always copied if some of the supplied
                fields are identical. If fields are copied the original fields will be
                left untouched. Conversely, if `copy_fields == False`, the original
                fields are modified so their data points to the collection. It is thus
                basically impossible to have fields that are linked to multiple
                collections at the same time.
            label (str):
                Label of the field collection
            labels (list of str):
                Labels of the individual fields. If omitted, the labels from the
                `fields` argument are used.
            dtype (numpy dtype):
                The data type of the field. All the numpy dtypes are supported. If
                omitted, it will be determined from `data` automatically.
        """
        if isinstance(fields, FieldCollection):
            fields = fields.fields
        elif isinstance(fields, Mapping):
            if labels is not None:
                self._logger.warning("`labels` argument is ignored")
            labels = list(fields.keys())
            fields = list(fields.values())

        if len(fields) == 0:
            msg = "At least one field must be defined"
            raise ValueError(msg)

        grid = fields[0].grid
        if any(grid != f.grid for f in fields[1:]):
            grids = [f.grid for f in fields]
            msg = f"Grids are incompatible: {grids}"
            raise RuntimeError(msg)

        if not copy_fields and len(fields) != len({id(field) for field in fields}):
            self._logger.warning("Creating a copy of identical fields in collection")
            copy_fields = True

        if copy_fields:
            self._fields = [field.copy() for field in fields]
        else:
            self._fields = fields  # type: ignore

        fields_data: list[NumericArray] = []
        self._slices: list[slice] = []
        for field in self.fields:
            if not isinstance(field, DataFieldBase):
                msg = (
                    "Individual fields must be of type `DataFieldBase`. Field "
                    "collections cannot be nested."
                )
                raise TypeError(msg)
            start = len(fields_data)
            this_data = field._data_flat
            fields_data.extend(this_data)
            self._slices.append(slice(start, len(fields_data)))

        data_arr = number_array(fields_data, dtype=dtype, copy=None)
        self.data_shape = (len(data_arr),)

        super().__init__(grid, data_arr, label=label)

        if not copy_fields:
            for i, field in enumerate(self.fields):
                field_shape = field.data.shape
                field._data_flat = self._data_full[self._slices[i]]

                if field.data.shape != field_shape:
                    msg = "Field shapes have changed!"
                    raise RuntimeError(msg)
                if not np.may_share_memory(field._data_full, self._data_full):
                    msg = "Spurious copy of data detected!"
                    raise RuntimeError(msg)

        if labels is not None:
            self.labels = labels  # type: ignore

    def __repr__(self):
        """Return instance as string."""
        fields = []
        for f in self.fields:
            name = f.__class__.__name__
            if f.label:
                fields.append(f'{name}(..., label="{f.label}")')
            else:
                fields.append(f"{name}(...)")
        return f"{self.__class__.__name__}({', '.join(fields)})"

    def __len__(self):
        """Return the number of stored fields."""
        return len(self.fields)

    def __iter__(self) -> Iterator[DataFieldBase]:
        """Return iterator over the actual fields."""
        return iter(self.fields)

    @overload
    def __getitem__(self, index: int | str) -> DataFieldBase: ...

    @overload
    def __getitem__(self, index: slice) -> FieldCollection: ...

    def __getitem__(self, index: int | str | slice) -> DataFieldBase | FieldCollection:
        """Returns one or many fields from the collection.

        If `index` is an integer or string, the field at this position or with this
        label is returned, respectively. If `index` is a :class:`slice`, a collection is
        returned. In this case the field data is copied.
        """
        if isinstance(index, int):
            return self.fields[index]

        if isinstance(index, str):
            for field in self.fields:
                if field.label == index:
                    return field
            msg = f"No field with name `{index}`"
            raise KeyError(msg)

        if isinstance(index, slice):
            return FieldCollection(self.fields[index], copy_fields=True)

        msg = f"Unsupported index `{index}`"
        raise TypeError(msg)

    def __setitem__(self, index: int | str, value: NumberOrArray):
        """Set the value of a specific field.

        Args:
            index (int or str):
                Determines which field is updated. If `index` is an integer it specifies
                the position of the field that will be updated. If `index` is a string,
                the first field with this name will be updated.
            value (float or :class:`~numpy.ndarray`):
                The updated value(s) of the chosen field.
        """
        if isinstance(index, int):
            self.fields[index].data = value

        elif isinstance(index, str):
            for field in self.fields:
                if field.label == index:
                    field.data = value
                    break  # indicates that a field has been found
            else:
                msg = f"No field with name `{index}`"
                raise KeyError(msg)

        else:
            msg = f"Unsupported index `{index}`"
            raise TypeError(msg)

    @property
    def fields(self) -> list[DataFieldBase]:
        pass

    @property
    def labels(self) -> _FieldLabels:
        pass

    @labels.setter
    def labels(self, values: list[str | None]):
        pass

    def __eq__(self, other):
        """Test fields for equality, ignoring the label."""
        if not isinstance(other, self.__class__):
            return NotImplemented
        return self.fields == other.fields

    @classmethod
    def from_state(
        cls,
        attributes: dict[str, Any],
        data: NumericArray | Literal["empty", "zeros", "ones"] | None = None,
    ) -> FieldCollection:
        """Create a field collection from given state.

        Args:
            attributes (dict):
                The attributes that describe the current instance
            data (:class:`~numpy.ndarray`, optional):
                Data values at support points of the grid defining all fields
        """
        if "class" in attributes:
            class_name = attributes.pop("class")
            assert class_name == cls.__name__
        attributes["copy_fields"] = False  # fields will be created from scratch

        fields = [
            FieldBase.from_state(field_state)
            for field_state in attributes.pop("fields")
        ]

        collection = cls(fields, **attributes)  # type: ignore

        if data is None:
            pass  # data will not be set
        elif isinstance(data, str):
            if data == "empty":
                pass  # data will not be set
            elif data == "zeros":
                collection.data = 0
            elif data == "ones":
                collection.data = 1
            else:
                msg = f"Data `{data}` is not accepted."
                raise ValueError(msg)
        else:
            collection.data = np.asanyarray(data)  # set the data of all fields

        return collection

    @classmethod
    def from_data(
        cls,
        field_classes,
        grid: GridBase,
        data: NumericArray,
        *,
        with_ghost_cells: bool = True,
        label: str | None = None,
        labels: list[str | None] | _FieldLabels | None = None,
        dtype: DTypeLike | None = None,
    ) -> FieldCollection:
        """Create a field collection from classes and data.

        Args:
            field_classes (list):
                List of the classes that define the individual fields
            data (:class:`~numpy.ndarray`, optional):
                Data values of all fields at support points of the grid
            grid (:class:`~pde.grids.base.GridBase`):
                Grid defining the space on which this field is defined.
            with_ghost_cells (bool):
                Indicates whether the ghost cells are included in data
            label (str):
                Label of the field collection
            labels (list of str):
                Labels of the individual fields. If omitted, the labels from the
                `fields` argument are used.
            dtype (numpy dtype):
                The data type of the field. All the numpy dtypes are supported. If
                omitted, it will be determined from `data` automatically.
        """
        data = np.asanyarray(data)
        fields = []
        start = 0
        for field_class in field_classes:
            if not issubclass(field_class, DataFieldBase):
                msg = "Individual fields must be of type DataFieldBase."
                raise TypeError(msg)
            field = field_class(grid)
            end = start + grid.num_axes**field.rank
            if with_ghost_cells:
                field._data_flat = data[start:end]
            else:
                field.data.flat = data[start:end].flat
            fields.append(field)
            start = end

        return cls(fields, copy_fields=False, label=label, labels=labels, dtype=dtype)

    @classmethod
    def _from_hdf_dataset(cls, dataset) -> FieldCollection:
        pass

    def _write_hdf_dataset(self, hdf_path):
        pass

    def assert_field_compatible(self, other: FieldBase, accept_scalar: bool = False):
        """Checks whether `other` is compatible with the current field.

        Args:
            other (FieldBase): Other field this is compared to
            accept_scalar (bool, optional): Determines whether it is acceptable
                that `other` is an instance of
                :class:`~pde.fields.scalar.ScalarField`.
        """
        super().assert_field_compatible(other, accept_scalar=accept_scalar)

        if isinstance(other, FieldCollection):
            for f1, f2 in zip(self, other, strict=False):
                f1.assert_field_compatible(f2, accept_scalar=accept_scalar)

    @classmethod
    @fill_in_docstring
    def from_scalar_expressions(
        cls,
        grid: GridBase,
        expressions: Sequence[str],
        *,
        user_funcs: dict[str, Callable] | None = None,
        consts: dict[str, NumberOrArray] | None = None,
        label: str | None = None,
        labels: Sequence[str] | None = None,
        dtype: DTypeLike | None = None,
    ) -> FieldCollection:
        pass

    @classmethod
    def scalar_random_uniform(
        cls,
        num_fields: int,
        grid: GridBase,
        vmin: float = 0,
        vmax: float = 1,
        *,
        label: str | None = None,
        labels: Sequence[str] | None = None,
        rng: np.random.Generator | None = None,
    ) -> FieldCollection:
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
        results = {}
        for key, value in attributes.items():
            if key == "fields":
                results[key] = [
                    FieldBase.unserialize_attributes(attrs)
                    for attrs in json.loads(value)
                ]
            else:
                results[key] = json.loads(value)
        return results

    def copy(
        self: FieldCollection,
        *,
        label: str | None = None,
        dtype: DTypeLike | None = None,
    ) -> FieldCollection:
        """Return a copy of the data, but not of the grid.

        Args:
            label (str, optional):
                Name of the returned field
            dtype (numpy dtype):
                The data type of the field. If omitted, it will be determined from
                `data` automatically.
        """
        if label is None:
            label = self.label
        fields = [f.copy() for f in self.fields]

        return self.__class__(fields, copy_fields=False, label=label, dtype=dtype)

    def append(
        self,
        *fields: DataFieldBase | FieldCollection,
        label: str | None = None,
    ) -> FieldCollection:
        """Create new collection with appended field(s)

        Args:
            *fields (`FieldCollection` or `DataFieldBase`):
                A sequence of single fields or collection of fields that will be
                appended to the fields in the current collection. The data of all fields
                will be copied.
            label (str):
                Label of the new field collection. If omitted, the current label is used

        Returns:
            :class:`~pde.fields.collection.FieldCollection`: A new field collection,
            which combines the current one with fields given by `fields`.
        """
        _fields, _labels = self.fields[:], list(self.labels)
        for field in fields:
            if isinstance(field, FieldCollection):
                _fields.extend(field.fields)
                _labels.extend(field.labels)
            else:
                _fields.append(field)
                _labels.append(field.label)

        return FieldCollection(
            _fields,
            copy_fields=True,
            label=self.label if label is None else label,
            labels=_labels,
        )

    def _apply_to_fields(
        self,
        func: Callable[[DataFieldBase], DataFieldBase],
        *,
        label: str | None = None,
    ) -> FieldCollection:
        """Apply function to every individual field.

        Args:
            func (callable):
                Function applied to every field of this collections
            label (str, optional):
                Name of the returned collection. If omitted, the current label is used.

        Returns:
            :class:`~pde.fields.collection.FieldCollection`: Modified fields
        """
        if label is None:
            label = self.label
        fields = [func(fields) for fields in self.fields]
        return self.__class__(fields, label=label)

    def _unary_operation(self: FieldCollection, op: Callable) -> FieldCollection:
        """Perform an unary operation on this field collection.

        Args:
            op (callable):
                A function calculating the result

        Returns:
            FieldBase: An field that contains the result of the operation.
        """
        fields = [fields._unary_operation(op) for fields in self.fields]
        return self.__class__(fields, label=self.label)

    def interpolate_to_grid(
        self,
        grid: GridBase,
        *,
        fill: Number | None = None,
        label: str | None = None,
    ) -> FieldCollection:
        pass

    def smooth(
        self,
        sigma: float = 1,
        *,
        out: FieldCollection | None = None,
        label: str | None = None,
    ) -> FieldCollection:
        pass

    @property
    def integrals(self) -> list:
        pass

    @property
    def averages(self) -> list:
        pass

    @property
    def magnitudes(self) -> NumericArray:
        pass

    def project(
        self, axes: str | Sequence[str], *, label: str | None = None, **kwargs
    ) -> FieldCollection:
        pass

    def slice(
        self, position: dict[str, float], *, label: str | None = None, **kwargs
    ) -> FieldCollection:
        """Slice all fields at a given position.

        This is currently only implemented for scalar fields. If any field in the
        collection has higher rank, the entire process fails.

        Args:
            position (dict):
                Determines the location of the slice using a dictionary supplying
                coordinate values for a subset of axes. Axes not mentioned in the
                dictionary are retained and form the slice. For instance, in a 2d
                Cartesian grid, `position = {'x': 1}` slices along the y-direction at
                x=1. Additionally, the special positions 'low', 'mid', and 'high' are
                supported to reference relative positions along the axis.
            label (str, optional):
                Name of the returned collection. If omitted, the current label is used.
            **kwargs:
                Additional arguments forwarded to the slicing method (e.g., method).

        Returns:
            :class:`~pde.fields.collection.FieldCollection`:
                The projected data of all fields on a subgrid of the original grid.
        """
        if not all(isinstance(f, ScalarField) for f in self):
            msg = "All fields must be scalar fields to slice data"
            raise TypeError(msg)
        return self._apply_to_fields(lambda f: f.slice(position, **kwargs), label=label)  # type: ignore

    def get_line_data(  # type: ignore
        self,
        index: int = 0,
        scalar: str = "auto",
        extract: str = "auto",
    ) -> dict[str, Any]:
        pass

    def get_image_data(self, index: int = 0, **kwargs) -> dict[str, Any]:
        r"""Return data for plotting an image of the field.

        Args:
            index (int): Index of the field whose data is returned
            **kwargs: Arguments forwarded to the `get_image_data` method

        Returns:
            dict: Information useful for plotting an image of the field
        """
        return self[index].get_image_data(**kwargs)

    def _get_merged_image_data(
        self,
        colors: list[str] | None = None,
        projection: Literal["max", "mean", "min", "product", "sum"] = "min",
        *,
        background_color: str = "w",
        inverse_projection: bool = False,
        transpose: bool = False,
        vmin: float | list[float | None] | None = None,
        vmax: float | list[float | None] | None = None,
    ) -> tuple[NumericArray, dict[str, Any]]:
        pass

    def _update_merged_image_plot(self, reference: PlotReference) -> None:
        pass

    @plot_on_axes(update_method="_update_merged_image_plot")
    def _plot_merged_image(
        self,
        ax,
        colors: list[str] | None = None,
        projection: Literal["max", "mean", "min", "product", "sum"] = "max",
        inverse_projection: bool = False,
        background_color: str = "w",
        transpose: bool = False,
        vmin: float | list[float | None] | None = None,
        vmax: float | list[float | None] | None = None,
        **kwargs,
    ) -> PlotReference:
        pass

    def _update_plot(self, reference: list[PlotReference]) -> None:
        pass

    @plot_on_figure(update_method="_update_plot")
    def plot(
        self,
        kind: str | Sequence[str] = "auto",
        figsize: Literal["auto"] | tuple[float, float] = "auto",
        arrangement: Literal["horizontal", "vertical", "square"]
        | tuple[int, int] = "horizontal",
        subplot_args=None,
        fig=None,
        **kwargs,
    ) -> list[PlotReference]:
        pass

    def _get_napari_data(self, **kwargs) -> dict[str, dict[str, Any]]:
        r"""Returns data for plotting all fields.

        Args:
            **kwargs: all arguments are forwarded to `_get_napari_layer_data`

        Returns:
            dict: all the information necessary to plot all fields
        """
        result = {}
        for i, field in enumerate(self, 1):
            name = f"Field {i}" if field.label is None else field.label
            result[name] = field._get_napari_layer_data(**kwargs)
        return result


class _FieldLabels:

    def __init__(self, collection: FieldCollection):
        """
        Args:
            collection (:class:`pde.fields.collection.FieldCollection`):
                The field collection that these labels are associated with
        """
        self.collection = collection

    def __repr__(self):
        return repr(list(self))

    def __str__(self):
        return str(list(self))

    def __len__(self):
        return len(self.collection)

    def __eq__(self, other):
        return list(self) == list(other)

    def __iter__(self) -> Iterator[str | None]:
        for field in self.collection:
            yield field.label

    def __getitem__(self, index: int | slice) -> str | None | list[str | None]:
        """Return one or many labels of a field in the collection."""
        if isinstance(index, int):
            return self.collection[index].label
        if isinstance(index, slice):
            return list(self)[index]
        msg = "Unsupported index type"
        raise TypeError(msg)

    def __setitem__(self, index: int | slice, value: None | str | list[str | None]):
        """Change one or many labels of a field in the collection."""
        if isinstance(index, int):
            self.collection.fields[index].label = value  # type: ignore
        elif isinstance(index, slice):
            fields = self.collection.fields[index]
            if value is None or isinstance(value, str):
                value = [value] * len(fields)
            if len(fields) != len(value):
                msg = "Require a label for each field"
                raise ValueError(msg)
            for field, label in zip(fields, value, strict=False):
                field.label = label
        else:
            msg = "Unsupported index type"
            raise TypeError(msg)

    def index(self, label: str) -> int:
        """Return the index in the field labels where a certain label is stored.

        Args:
            label (str):
                The label that is sought

        Returns:
            int: The index in the list (or `ValueError` if it cannot be found)
        """
        for i, field in enumerate(self.collection):
            if field.label == label:
                return i
        msg = f"Label `{label}` is not present in the collection"
        raise ValueError(msg)

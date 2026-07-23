
from __future__ import annotations

import functools
import json
import warnings
from abc import ABCMeta, abstractmethod
from inspect import isabstract
from typing import TYPE_CHECKING, Any, Literal, TypeVar

import numpy as np
from typing_extensions import Self

from ..grids.base import DimensionError, DomainError, GridBase, discretize_interval
from ..tools.cache import cached_method
from ..tools.docstrings import fill_in_docstring
from ..tools.misc import number_array
from ..tools.plotting import PlotReference, plot_on_axes
from ..tools.spectral import CorrelationType, make_correlated_noise
from .base import FieldBase, RankError

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import DTypeLike

    from ..backends.base import BackendBase
    from ..grids.boundaries.axes import BoundariesData
    from ..tools.typing import (
        ArrayLike,
        BinaryOperatorImplType,
        FloatingArray,
        Number,
        NumberOrArray,
        NumericArray,
    )
    from .scalar import ScalarField


TDataField = TypeVar("TDataField", bound="DataFieldBase")


class DataFieldBase(FieldBase, metaclass=ABCMeta):

    rank: int  # the rank of the tensor field

    def __init__(
        self,
        grid: GridBase,
        data: ArrayLike | Literal["empty", "zeros", "ones"] | None = "zeros",
        *,
        label: str | None = None,
        dtype: DTypeLike | None = None,
        with_ghost_cells: bool = False,
    ):
        """
        Args:
            grid (:class:`~pde.grids.base.GridBase`):
                Grid defining the space on which this field is defined.
            data (Number or :class:`~numpy.ndarray`, optional):
                Field values at the support points of the grid. The flag
                `with_ghost_cells` determines whether this data array contains values
                for the ghost cells, too. The resulting field will contain real data
                unless the `data` argument contains complex values. Special values are
                "zeros" or None, initializing the field with zeros, and "empty", just
                allocating memory with unspecified values.
            label (str, optional):
                Name of the field
            dtype (numpy dtype):
                The data type of the field. If omitted, it will be determined from
                `data` automatically.
            with_ghost_cells (bool):
                Indicates whether the ghost cells are included in data
        """
        if isinstance(data, self.__class__):
            data_arr = number_array(data._data_full, dtype=dtype, copy=True)
            super().__init__(grid, data=data_arr, label=label)

        elif with_ghost_cells:
            if data is None or isinstance(data, str):
                msg = "`data` must be supplied if with_ghost_cells==True"
                raise ValueError(msg)
            data_arr = number_array(data, dtype=dtype, copy=None)
            super().__init__(grid, data=data_arr, label=label)

        else:
            full_shape = (grid.dim,) * self.rank + tuple(s + 2 for s in grid.shape)

            if data is None:
                data_arr = np.zeros(full_shape, dtype=dtype)
                super().__init__(grid, data=data_arr, label=label)

            elif isinstance(data, str):
                if data == "empty":
                    data_arr = np.empty(full_shape, dtype=dtype)
                elif data == "zeros":
                    data_arr = np.zeros(full_shape, dtype=dtype)
                elif data == "ones":
                    data_arr = np.ones(full_shape, dtype=dtype)
                else:
                    msg = f"Unknown data '{data}'"
                    raise ValueError(msg)
                super().__init__(grid, data=data_arr, label=label)

            elif isinstance(data, DataFieldBase):
                grid.assert_grid_compatible(data.grid)
                data_arr = number_array(data._data_full, dtype=dtype, copy=True)
                super().__init__(grid, data=data_arr, label=label)

            else:
                data_arr = number_array(data, dtype=dtype, copy=None)
                empty_data = np.empty(full_shape, dtype=data_arr.dtype)
                super().__init__(grid, data=empty_data, label=label)
                self.data = data_arr

    def __repr__(self) -> str:
        """Return instance as string."""
        class_name = self.__class__.__name__
        result = f"{class_name}(grid={self.grid!r}, data={self.data}"
        if self.label:
            result += f', label="{self.label}"'
        if self.dtype != np.double:
            result += f', dtype="{self.dtype}"'
        return result + ")"

    def __str__(self) -> str:
        """Return instance as string."""
        result = (
            f"{self.__class__.__name__}(grid={self.grid}, data=Array{self.data.shape}"
        )
        if self.dtype != np.double:
            result = result[:-1] + f', dtype="{self.dtype}")'
        if self.label:
            result += f', label="{self.label}"'
        return result + ")"

    @classmethod
    def random_uniform(
        cls,
        grid: GridBase,
        vmin: float = 0,
        vmax: float = 1,
        *,
        label: str | None = None,
        dtype: DTypeLike | None = None,
        rng: np.random.Generator | None = None,
    ) -> Self:
        pass

    @classmethod
    def random_normal(
        cls,
        grid: GridBase,
        mean: float = 0,
        std: float = 1,
        *,
        scaling: Literal["none", "physical"] = "none",
        correlation: CorrelationType = "none",
        label: str | None = None,
        dtype: DTypeLike | None = None,
        rng: np.random.Generator | None = None,
        **kwargs,
    ) -> Self:
        r"""Creates Gaussian random field with normal distributed random values.

        A complex field is returned when either `mean` or `std` is a complex number. In
        this case, the real and imaginary parts of these arguments are used to determine
        the distribution of the real and imaginary parts of the resulting field.
        Consequently, :code:`ScalarField.random_normal(grid, 0, 1 + 1j)` creates a
        complex field where the real and imaginary parts are chosen from a standard
        normal distribution.

        Real and imaginary parts of fields, as well as all components of vector and
        tensor fields, are always uncorrelated. Correlations in spatial positions are
        supported through the `correlation` argument. If set, the returned field
        :math:`f` obeys the selected correlation function :math:`C(k)` (see table below
        for details). In Fourier space, we thus have

        .. math::
            \langle f(\boldsymbol k) f(\boldsymbol k’) \rangle =
                C(|\boldsymbol k|) \delta(\boldsymbol k-\boldsymbol k’)

        For simplicity, the correlations respect periodic boundary conditions.

        Args:
            grid (:class:`~pde.grids.base.GridBase`):
                Grid defining the space on which this field is defined
            mean (float):
                Mean of the Gaussian distribution
            std (float):
                Standard deviation of the Gaussian distribution
            scaling (str):
                Determines how the values are scaled. Possible choices are 'none'
                (values are drawn from a normal distribution with given mean and
                standard deviation) or 'physical' (the variance of the random number is
                scaled by the inverse volume of the grid cell; this is for instance
                useful for concentration fields, which vary less in larger cells).
            correlation (str):
                Selects the autocorrelation function to create spatially correlated
                noise. Many of the options (described below) support additional
                parameters that can be supplied as keyword arguments.
            label (str, optional):
                Name of the returned field
            dtype (numpy dtype):
                The data type of the field. If omitted, it defaults to `float` if both
                `mean` and `std` are real, otherwise it is `complex`. Note that if a
                complex dtype is supplied, the mean and std are also assumed to be
                complex, so that specifying them as real will lead to a vanishing
                imaginary part of the returned field.
            rng (:class:`~numpy.random.Generator`):
                Random number generator (default: :func:`~numpy.random.default_rng()`)
            **kwargs:
                Additional parameters can affect details of the correlation function.

        .. table:: Supported correlation functions
            :widths: 20 80

            ================= ==========================================================
            Identifier        Correlation function
            ================= ==========================================================
            :code:`none`      No correlation, :math:`C(k) = \delta(k)`

            :code:`gaussian`  :math:`C(k) = \exp(\frac12 k^2 \lambda^2)` with the length
                              scale :math:`\lambda` set by argument :code:`length_scale`

            :code:`power law` :math:`C(k) = k^{\nu/2}` with exponent :math:`\nu` set by
                              argument :code:`exponent`.

            :code:`cosine`    :math:`C(k) = \exp\bigl(-s^2(\lambda k - 1)^2\bigr)` with
                              the length scale :math:`\lambda` set by argument
                              :code:`length_scale`, whereas the sharpness parameter
                              :math:`s` is set by :code:`sharpness` and defaults to 10.
            ================= ==========================================================

        Note:
            The returned field only has the correct standard deviation (set by `std`)
            for correlation functions that decrease monotonously. In other cases (i.e.,
            for :code:`cosine` correlation), the variance depends on details, like the
            resolution of the grid.
        """
        rng = np.random.default_rng(rng)

        ret_complex = np.iscomplexobj(mean) or np.iscomplexobj(std)
        if ret_complex:
            if dtype is None:
                dtype = complex
            dtype = np.dtype(dtype)
            if not issubclass(dtype.type, np.complexfloating):
                msg = "Complex `mean` or `std`, but `dtype` is not complex"
                raise TypeError(msg)

        else:
            if dtype is None:
                dtype = float
            dtype = np.dtype(dtype)
            if issubclass(dtype.type, np.complexfloating):
                cls._logger.warning(
                    "Requested complex `dtype` but both `mean` and `std` are real."
                )

        make_scalar_field = make_correlated_noise(
            grid.shape,
            correlation=correlation,
            discretization=grid.discretization,
            dtype=dtype,
            rng=rng,
            **kwargs,
        )

        if cls.rank == 0:
            make_random_field = make_scalar_field
        else:
            tensor_shape = (grid.dim,) * cls.rank

            def make_random_field() -> NumericArray:
                """Helper function that creates a single tensor field."""
                out = np.empty(tensor_shape + grid.shape, dtype=dtype)
                for idx in np.ndindex(tensor_shape):
                    out[idx] = make_scalar_field()
                return out

        if scaling == "none":
            scale = 1
        elif scaling == "physical":
            scale = 1 / np.sqrt(grid.cell_volumes)
        else:
            msg = f"Unknown noise scaling {scaling}"
            raise ValueError(msg)

        if ret_complex:
            assert issubclass(dtype.type, np.complexfloating)  # assert complex dtype
            data: NumericArray = scale * make_random_field()
            real_part = np.real(mean) + np.real(std) * data.real
            imag_part = np.imag(mean) + np.imag(std) * data.imag
            data = real_part + 1j * imag_part
        else:
            data = mean + std * scale * make_random_field()

        return cls(grid, data=data, label=label, dtype=dtype)

    @classmethod
    def random_harmonic(
        cls,
        grid: GridBase,
        modes: int = 3,
        harmonic=np.cos,
        axis_combination=np.multiply,
        *,
        label: str | None = None,
        dtype: DTypeLike | None = None,
        rng: np.random.Generator | None = None,
    ) -> Self:
        pass

    @classmethod
    def random_colored(
        cls,
        grid: GridBase,
        exponent: float = 0,
        scale: float = 1,
        *,
        label: str | None = None,
        dtype: DTypeLike | None = None,
        rng: np.random.Generator | None = None,
    ) -> Self:
        pass

    @classmethod
    def get_class_by_rank(cls, rank: int) -> type[DataFieldBase]:
        """Return a :class:`DataFieldBase` subclass describing a field with a given
        rank.

        Args:
            rank (int): The rank of the tensor field

        Returns:
            The DataField class that corresponds to the rank
        """
        for field_cls in cls._subclasses.values():
            if (
                issubclass(field_cls, DataFieldBase)
                and not isabstract(field_cls)
                and field_cls.rank == rank
            ):
                return field_cls
        msg = f"Could not find field class for rank {rank}"
        raise RuntimeError(msg)

    @classmethod
    def from_state(
        cls,
        attributes: dict[str, Any],
        data: NumericArray | Literal["empty", "zeros", "ones"] | None = None,
    ) -> Self:
        """Create a field from given state.

        Args:
            attributes (dict):
                The attributes that describe the current instance
            data (:class:`~numpy.ndarray`, optional):
                Data values at the support points of the grid defining the field

        Returns:
            :class:`DataFieldBase`: The instance created from the stored state
        """
        if "class" in attributes:
            class_name = attributes.pop("class")
            assert class_name == cls.__name__

        return cls(attributes.pop("grid"), data=data, **attributes)

    def copy(
        self,
        *,
        label: str | None = None,
        dtype: DTypeLike | None = None,
    ) -> Self:
        """Return a copy of the field.

        This method creates a new instance of the field with the same grid and data.
        Optionally, a new label and/or data type can be specified for the copy.

        Args:
            label (str, optional):
                Name of the copied field. If omitted, the label of the original field is
                used.
            dtype (numpy dtype, optional):
                Data type of the copied field. If omitted, the data type of the original
                field is used.

        Returns:
            :class:`DataFieldBase`: A copy of the current field instance.
        """
        if label is None:
            label = self.label
        if dtype is None:
            dtype = self.dtype

        return self.__class__(
            self.grid,
            data=np.array(self._data_full, dtype=dtype, copy=True),
            label=label,
            dtype=dtype,
            with_ghost_cells=True,
        )

    @property
    def data_shape(self) -> tuple[int, ...]:  # type: ignore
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
            if key == "grid":
                results[key] = GridBase.from_state(value)
            else:
                results[key] = json.loads(value)
        return results

    def _write_to_image(self, filename: str, **kwargs) -> None:
        pass

    @cached_method()
    def make_interpolator(
        self,
        *,
        fill: Number | None = None,
        with_ghost_cells: bool = False,
        backend: str | BackendBase = "default",
    ) -> Callable[[FloatingArray, NumericArray], NumberOrArray]:
        pass

    @fill_in_docstring
    def interpolate(
        self,
        point: FloatingArray,
        *,
        bc: BoundariesData | None = None,
        fill: Number | None = None,
    ) -> NumericArray:
        pass

    @fill_in_docstring
    def interpolate_to_grid(
        self,
        grid: GridBase,
        *,
        bc: BoundariesData | None = None,
        fill: Number | None = None,
        label: str | None = None,
    ) -> Self:
        pass

    def insert(self, point: FloatingArray, amount: ArrayLike) -> None:
        pass

    @fill_in_docstring
    def get_boundary_values(
        self, axis: int, upper: bool, bc: BoundariesData | None
    ) -> NumberOrArray:
        pass

    @fill_in_docstring
    def set_ghost_cells(self, bc: BoundariesData, *, args=None, **kwargs) -> None:
        r"""Set the boundary values on virtual points for all boundaries.

        Args:
            bc (str or list or tuple or dict):
                The boundary conditions applied to the field.
                {ARG_BOUNDARIES}
            args:
                Additional arguments that might be supported by special boundary
                conditions.
            **kwargs:
                Some boundary conditions might provide additional control via keyword
                arguments, e.g., `set_corners` to control whether corner cells are set
                using interpolation.
        """
        bcs = self.grid.get_boundary_conditions(bc, rank=self.rank)
        bcs.set_ghost_cells(self._data_full, args=args, **kwargs)

    @property
    def integral(self) -> NumericArray:
        pass

    @abstractmethod
    def to_scalar(
        self, scalar: str = "auto", *, label: str | None = None
    ) -> ScalarField:
        """Return scalar variant of the field."""

    @property
    def average(self) -> NumberOrArray:
        pass

    @property
    def fluctuations(self) -> NumberOrArray:
        pass

    @property
    def magnitude(self) -> float:
        pass

    @fill_in_docstring
    def apply_operator(
        self,
        operator: str,
        bc: BoundariesData | None,
        out: DataFieldBase | None = None,
        *,
        label: str | None = None,
        backend: str | BackendBase = "default",
        args: dict[str, Any] | None = None,
        **kwargs,
    ) -> DataFieldBase:
        r"""Apply a (differential) operator and return result as a field.

        Args:
            operator (str):
                An identifier determining the operator. Note that not all grids support
                the same operators.
            bc:
                Boundary conditions applied to the field before applying the operator.
                {ARG_BOUNDARIES_OPTIONAL}
            out (:class:`DataFieldBase`, optional):
                Optional field to which the  result is written.
            label (str, optional):
                Name of the returned field
            backend (str):
                Backend (e.g., `numba` or `numpy`) for constructing the operator
            args (dict):
                Additional arguments for the boundary conditions
            **kwargs:
                Additional arguments affecting how the operator behaves.

        Returns:
            :class:`DataFieldBase`: Field data after applying the operator. This field
            is identical to `out` if this argument was specified.
        """
        from ..backends import get_backend

        backend_impl = get_backend(backend)
        operator_info = backend_impl.get_operator_info(self.grid, operator)
        out_cls = self.get_class_by_rank(operator_info.rank_out)

        if bc is not None:
            self.set_ghost_cells(bc, args=args)

        if out is None:
            out = out_cls(self.grid, data="empty", label=label, dtype=self.dtype)
        elif not isinstance(out, out_cls):
            msg = f"`out` must be a {out_cls.__name__}"
            raise RankError(msg)
        else:
            self.grid.assert_grid_compatible(out.grid)
            if label is not None:
                out.label = label

        op = self.grid.make_operator_no_bc(
            operator_info, backend=backend_impl, **kwargs
        )
        backend_impl._apply_operator(op, self._data_full, out=out.data)

        return out

    def make_dot_operator(
        self, backend: str | BackendBase = "default", *, conjugate: bool = True
    ) -> BinaryOperatorImplType:
        """Return operator calculating the dot product between two fields.

        This supports both products between two vectors as well as products
        between a vector and a tensor.

        Args:
            backend (str):
                Backend (e.g., `numba` or `numpy`) for constructing the operator
            conjugate (bool):
                Whether to use the complex conjugate for the second operand

        Returns:
            function that takes two instance of :class:`~numpy.ndarray`, which contain
            the discretized data of the two operands. An optional third argument can
            specify the output array to which the result is written.
        """
        from ..backends import get_backend

        return get_backend(backend).make_inner_prod_operator(self, conjugate=conjugate)

    def smooth(
        self,
        sigma: float = 1,
        *,
        out: Self | None = None,
        label: str | None = None,
    ) -> Self:
        pass

    def get_line_data(
        self, scalar: str = "auto", extract: str = "auto"
    ) -> dict[str, Any]:
        pass

    def get_image_data(
        self, scalar: str = "auto", transpose: bool = False, **kwargs
    ) -> dict[str, Any]:
        scalar_data = self.to_scalar(scalar).data

        if self.is_complex:
            self._logger.warning("Only the absolute value of complex data is shown")
            scalar_data = abs(scalar_data)

        data = self.grid.get_image_data(scalar_data, **kwargs)
        data["title"] = self.label

        if transpose:
            data["x"], data["y"] = data["y"], data["x"]
            data["data"] = data["data"].T
            data["label_x"], data["label_y"] = data["label_y"], data["label_x"]
            data["extent"] = data["extent"][2:] + data["extent"][:2]

        return data

    def get_vector_data(self, transpose: bool = False, **kwargs) -> dict[str, Any]:
        r"""Return data for a vector plot of the field.

        Args:
            transpose (bool):
                Determines whether the transpose of the data should be plotted.
            **kwargs: Additional parameters are forwarded to
                `grid.get_image_data`

        Returns:
            dict: Information useful for plotting an vector field
        """
        raise NotImplementedError

    def _plot_line(
        self,
        ax,
        scalar: str = "auto",
        extract: str = "auto",
        ylabel: str | None = None,
        ylim: tuple[float, float] | None = None,
        **kwargs,
    ) -> PlotReference:
        pass

    def _update_line_plot(self, reference: PlotReference) -> None:
        pass

    def _plot_image(
        self,
        ax,
        colorbar: bool = True,
        scalar: str = "auto",
        transpose: bool = False,
        **kwargs,
    ) -> PlotReference:
        pass

    def _update_image_plot(self, reference: PlotReference) -> None:
        pass

    def _plot_vector(
        self,
        ax,
        *,
        method: Literal["quiver", "streamplot"] = "quiver",
        max_points: int | None = 16,
        **kwargs,
    ) -> PlotReference:
        pass

    def _update_vector_plot(self, reference: PlotReference) -> None:
        pass

    def _update_plot(self, reference: PlotReference) -> None:
        pass

    @plot_on_axes(update_method="_update_plot")
    def plot(self, kind: str = "auto", **kwargs) -> PlotReference:
        pass

    def _get_napari_layer_data(
        self, scalar: str = "auto", args: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Returns data for plotting on a single napari layer.

        Args:
            scalar (str):
                Indicates how the scalar field is generated; see `to_scalar`
            args (dict):
                Additional arguments returned in the result, which affect how the layer
                is shown.

        Returns:
            dict: all the information necessary to plot this field
        """
        result = {} if args is None else args.copy()

        result.setdefault("scale", self.grid.discretization)
        result.setdefault("rgb", False)
        result["type"] = "image"
        result["data"] = self.to_scalar(scalar).data
        return result

    def _get_napari_data(self, **kwargs) -> dict[str, dict[str, Any]]:
        r"""Returns data for plotting this field using :mod:`napari`

        Args:
            **kwargs: all arguments are forwarded to `_get_napari_layer_data`

        Returns:
            dict: all the information necessary to plot this field
        """
        name = "Field" if self.label is None else self.label
        return {name: self._get_napari_layer_data(**kwargs)}


def _symmetrize_vmin_vmax(
    vmin: float | Literal["symmetric"] | None,
    vmax: float | Literal["symmetric"] | None,
    data: ArrayLike | None = None,
) -> tuple[float | None, float | None]:
    """Symmetrize the limits of a colormap around zero.

    This function adjusts the minimum and maximum values used for a colormap to ensure
    they are symmetric around zero when requested. This is useful for visualizing data
    where positive and negative values should be represented with equal visual weight.

    The special value "symmetric" for either `vmin` or `vmax` triggers symmetrization:
    - If `vmin == "symmetric"`, it is set to the negative of `vmax` (or the negative
      of the maximum absolute value in the data if `vmax` is not specified).
    - If `vmax == "symmetric"`, it is set to the negative of `vmin` (or the maximum
      absolute value in the data if `vmin` is not specified).

    Args:
        vmin (float, None, or "symmetric"):
            The minimum value for the colormap. If "symmetric", it is set to mirror
            `vmax` around zero. If `None`, no lower limit is enforced.
        vmax (float, None, or "symmetric"):
            The maximum value for the colormap. If "symmetric", it is set to mirror
            `vmin` around zero. If `None`, no upper limit is enforced.
        data (:class:`~numpy.ndarray`):
            The data array whose values are used to determine symmetric limits when
            needed.

    Returns:
        tuple of float or None: The adjusted `(vmin, vmax)` values for the colormap.
    """
    if vmin == "symmetric":
        if vmax == "symmetric" or vmax is None:
            vmax = np.abs(data).max()  # type: ignore
        vmin = -vmax if vmax >= 0 else None  # type: ignore

    elif vmax == "symmetric":
        if vmin is None:
            vmin = -np.abs(data).max()  # type: ignore
        vmax = -vmin if vmin <= 0 else None  # type: ignore

    return vmin, vmax  # type: ignore


from __future__ import annotations

import functools
import itertools
import json
import logging
import math
import warnings
from abc import ABCMeta, abstractmethod
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np

from ..tools.cache import cached_method, cached_property
from ..tools.docstrings import fill_in_docstring
from ..tools.misc import hybridmethod
from .coordinates import CoordinatesBase, DimensionError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from numpy.typing import ArrayLike, DTypeLike, NDArray

    from ..backends.base import BackendBase, OperatorInfo
    from ..tools.typing import (
        CellVolume,
        FloatingArray,
        FloatOrArray,
        Number,
        NumberOrArray,
        NumericArray,
        OperatorImplType,
        OperatorType,
        TNativeArray,
    )
    from ._mesh import GridMesh
    from .boundaries.axes import BoundariesBase, BoundariesData

_base_logger = logging.getLogger(__name__.rsplit(".", 1)[0])
""":class:`logging.Logger`: Base logger for grids."""

PI_4 = 4 * np.pi
PI_43 = 4 / 3 * np.pi
CoordsType = Literal["cartesian", "grid", "cell"]


def _check_shape(shape: int | Sequence[int]) -> tuple[int, ...]:
    pass


def discretize_interval(
    x_min: float, x_max: float, num: int
) -> tuple[FloatingArray, float]:
    r"""Construct a list of equidistantly placed intervals.

    The discretization is defined as

    .. math::
            x_i &= x_\mathrm{min} + \left(i + \frac12\right) \Delta x
            \quad \text{for} \quad i = 0, \ldots, N - 1
        \\
            \Delta x &= \frac{x_\mathrm{max} - x_\mathrm{min}}{N}

    where :math:`N` is the number of intervals given by `num`.

    Args:
        x_min (float): Minimal value of the axis
        x_max (float): Maximal value of the axis
        num (int): Number of intervals

    Returns:
        tuple: (midpoints, dx): the midpoints of the intervals and the used
        discretization `dx`.
    """
    dx = (x_max - x_min) / num
    return (np.arange(num) + 0.5) * dx + x_min, dx


class DomainError(ValueError):
    pass


class PeriodicityError(RuntimeError):
    pass


class GridBase(metaclass=ABCMeta):

    _subclasses: dict[str, type[GridBase]] = {}  # all classes inheriting from this
    _logger: logging.Logger  # logger instance to output information

    c: CoordinatesBase
    """:class:`~pde.grids.coordinates.CoordinatesBase`: Coordinates of the grid."""
    axes: list[str]
    """list: Names of all axes that are described by the grid"""
    axes_symmetric: list[str] = []
    """list: The names of the additional axes that the fields do not depend on,
    e.g. along which they are constant. """

    boundary_names: dict[str, tuple[int, bool]] = {}
    """dict: Names of boundaries to select them conveniently"""
    cell_volume_data: Sequence[FloatOrArray] | None
    """list: Information about the size of discretization cells"""
    coordinate_constraints: list[int] = []
    """list: axes that not described explicitly"""
    num_axes: int
    """int: Number of axes that are *not* assumed symmetrically"""

    _axes_symmetric: tuple[int, ...] = ()
    _axes_described: tuple[int, ...]
    _axes_bounds: tuple[tuple[float, float], ...]
    _axes_coords: tuple[FloatingArray, ...]
    _discretization: FloatingArray
    _periodic: list[bool]
    _shape: tuple[int, ...]

    operators: set[str]
    """ set: names of all operators defined for this grid """

    def __init__(self) -> None:
        """Initialize the grid."""
        self._mesh: GridMesh | None = None

        self._axes_described = tuple(
            i for i in range(self.dim) if i not in self._axes_symmetric
        )
        self.num_axes = len(self._axes_described)
        self.axes = [self.c.axes[i] for i in self._axes_described]
        self.axes_symmetric = [self.c.axes[i] for i in self._axes_symmetric]

    def __init_subclass__(cls, **kwargs) -> None:
        """Initialize class-level attributes of subclasses.

        Args:
            **kwargs: Additional keyword arguments passed to the parent class
        """
        super().__init_subclass__(**kwargs)

        cls._logger = _base_logger.getChild(cls.__qualname__)

        if cls is not GridBase:
            if cls.__name__ in cls._subclasses:
                warnings.warn(f"Redefining class {cls.__name__}", stacklevel=2)
            cls._subclasses[cls.__name__] = cls

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state.pop("_cache_methods", None)  # delete method cache if present
        return state

    @classmethod
    def from_state(cls, state: str | dict[str, Any]) -> GridBase:
        """Create a field from a stored `state`.

        Args:
            state (`str` or `dict`):
                The state from which the grid is reconstructed. If `state` is a
                string, it is decoded as JSON, which should yield a `dict`.

        Returns:
            :class:`GridBase`: Grid re-created from the state
        """
        if isinstance(state, str):
            state = dict(json.loads(state))

        class_name = state.pop("class")
        if class_name == cls.__name__:
            msg = f"Cannot reconstruct abstract class `{class_name}`"
            raise RuntimeError(msg)
        grid_cls = cls._subclasses[class_name]
        return grid_cls.from_state(state)

    @classmethod
    def from_bounds(
        cls,
        bounds: Sequence[tuple[float, float]],
        shape: Sequence[int],
        periodic: Sequence[bool],
    ) -> GridBase:
        raise NotImplementedError

    @property
    def dim(self) -> int:
        pass

    @property
    def periodic(self) -> list[bool]:
        pass

    @property
    def axes_bounds(self) -> tuple[tuple[float, float], ...]:
        pass

    @property
    def axes_coords(self) -> tuple[FloatingArray, ...]:
        pass

    def get_axis_index(self, key: int | str, allow_symmetric: bool = True) -> int:
        pass

    def _get_boundary_index(self, index: str | tuple[int, bool]) -> tuple[int, bool]:
        pass

    @property
    def discretization(self) -> FloatingArray:
        pass

    @property
    def shape(self) -> tuple[int, ...]:
        pass

    @property
    def num_cells(self) -> int:
        pass

    @property
    def _shape_full(self) -> tuple[int, ...]:
        pass

    @property
    def _idx_valid(self) -> tuple[slice, ...]:
        pass

    def _make_get_valid(self) -> Callable[[NumericArray], NumericArray]:
        pass

    @overload
    def _make_set_valid(
        self, *, rank: int = 0, backend: str | BackendBase = "default"
    ) -> Callable[[NumericArray, NumericArray], None]: ...

    @overload
    def _make_set_valid(
        self,
        bcs: BoundariesBase,
        *,
        rank: int = 0,
        backend: str | BackendBase = "default",
    ) -> Callable[[NumericArray, NumericArray, dict], None]: ...

    def _make_set_valid(
        self,
        bcs: BoundariesBase | None = None,
        *,
        rank: int = 0,
        backend: str | BackendBase = "default",
    ) -> Callable:
        pass

    @property
    @abstractmethod
    def state(self) -> dict[str, Any]:
        """dict: all information required for reconstructing the grid"""

    @property
    def state_serialized(self) -> str:
        pass

    def copy(self) -> GridBase:
        """Return a copy of the grid."""
        return self.__class__.from_state(self.state)

    __copy__ = copy

    def __deepcopy__(self, memo: dict[int, Any]) -> GridBase:
        """Create a deep copy of the grid.

        This function is for instance called when
        a grid instance appears in another object that is copied using `copy.deepcopy`

        Args:
            memo (dict): Dictionary of already copied objects
        """
        result = self.copy()
        memo[id(self)] = result
        return result

    def __repr__(self) -> str:
        """Return instance as string."""
        args = ", ".join(str(k) + "=" + str(v) for k, v in self.state.items())
        return f"{self.__class__.__name__}({args})"

    def __eq__(self, other) -> bool:
        if not isinstance(other, self.__class__):
            return NotImplemented
        return (
            self.shape == other.shape
            and self.axes_bounds == other.axes_bounds
            and self.periodic == other.periodic
        )

    def _cache_hash(self) -> int:
        pass

    def compatible_with(self, other: GridBase) -> bool:
        """Tests whether this grid is compatible with other grids.

        Grids are compatible when they cover the same area with the same discretization.
        The difference to equality is that compatible grids do not need to have the same
        periodicity in their boundaries.

        Args:
            other (:class:`~pde.grids.base.GridBase`):
                The other grid to test against

        Returns:
            bool: Whether the grid is compatible
        """
        return (
            self.__class__ == other.__class__
            and self.shape == other.shape
            and self.axes_bounds == other.axes_bounds
        )

    def assert_grid_compatible(self, other: GridBase) -> None:
        """Checks whether `other` is compatible with the current grid.

        Args:
            other (:class:`~pde.grids.base.GridBase`):
                The grid compared to this one

        Raises:
            ValueError: if grids are not compatible
        """
        if not self.compatible_with(other):
            msg = f"Grids {self} and {other} are incompatible"
            raise ValueError(msg)

    @property
    def numba_type(self) -> str:
        pass

    @cached_property()
    def coordinate_arrays(self) -> tuple[FloatingArray, ...]:
        pass

    @cached_property()
    def cell_coords(self) -> FloatingArray:
        pass

    @cached_property()
    def cell_volumes(self) -> FloatingArray:
        pass

    @cached_property()
    def uniform_cell_volumes(self) -> bool:
        pass

    def _difference_vector(
        self,
        p1: FloatingArray,
        p2: FloatingArray,
        *,
        coords: CoordsType,
        periodic: Sequence[bool],
        axes_bounds: tuple[tuple[float, float], ...] | None,
    ) -> FloatingArray:
        pass

    def difference_vector(
        self, p1: FloatingArray, p2: FloatingArray, *, coords: CoordsType = "grid"
    ) -> FloatingArray:
        pass

    def distance(
        self, p1: FloatingArray, p2: FloatingArray, *, coords: CoordsType = "grid"
    ) -> float:
        pass

    def _iter_boundaries(self) -> Iterator[tuple[int, bool]]:
        pass

    def _boundary_coordinates(
        self, axis: int, upper: bool, *, offset: float = 0
    ) -> FloatingArray:
        """Get coordinates of points on the boundary.

        Args:
            axis (int):
                The axis perpendicular to the boundary
            upper (bool):
                Whether the boundary is at the upper side of the axis
            offset (float):
                A distance by which the points will be moved away from the boundary.
                Positive values move the points into the interior of the domain

        Returns:
            :class:`~numpy.ndarray`: Coordinates of the boundary points. This array has
            one less dimension than the grid has axes.
        """
        if upper:
            c_bndry = np.array([self._axes_bounds[axis][1]]) - offset
        else:
            c_bndry = np.array([self._axes_bounds[axis][0]]) + offset

        coords = tuple(
            c_bndry if i == axis else self._axes_coords[i] for i in range(self.num_axes)
        )
        points = np.meshgrid(*coords, indexing="ij")

        shape_bndry = tuple(self.shape[i] for i in range(self.num_axes) if i != axis)
        shape = (*shape_bndry, self.num_axes)
        return np.stack(points, -1).reshape(shape)

    @property
    def volume(self) -> float:
        pass

    def point_to_cartesian(self, points: FloatingArray) -> FloatingArray:
        """Convert coordinates of a point in grid coordinates to Cartesian coordinates.

        Args:
            points (:class:`~numpy.ndarray`):
                The grid coordinates of the points

        Returns:
            :class:`~numpy.ndarray`: The Cartesian coordinates of the point
        """
        return self.c.pos_to_cart(self._coords_full(points))

    def point_from_cartesian(self, points: FloatingArray) -> FloatingArray:
        pass

    def _vector_to_cartesian(
        self, points: FloatingArray, components: ArrayLike
    ) -> NumericArray:
        """Convert the vectors at given points into a Cartesian basis.

        Args:
            points (:class:`~numpy.ndarray`):
                The coordinates of the point(s) where the vectors are specified. These
                need to be given in grid coordinates.
            components (:class:`~numpy.ndarray`):
                The components of the vectors at the given points

        Returns:
            The vectors specified at the same position but with components given in
            Cartesian coordinates
        """
        points = np.asanyarray(points)
        components = np.asanyarray(components)
        if points.shape[-1] != self.dim:
            msg = f"`points` must have {self.dim} coordinates"
            raise DimensionError(msg)
        shape = points.shape[:-1]  # shape of array describing the different points
        vec_shape = (self.dim, *shape)
        if components.shape != vec_shape:
            msg = f"`components` must have shape {vec_shape}"
            raise DimensionError(msg)

        rot_mat = self.c.basis_rotation(points)
        assert rot_mat.shape == (self.dim, self.dim) or rot_mat.shape == (
            self.dim,
            self.dim,
            *shape,
        )
        return np.einsum("j...,ji...->i...", components, rot_mat)  # type: ignore

    def normalize_point(
        self, point: FloatingArray, *, reflect: bool = False
    ) -> FloatingArray:
        pass

    def _coords_symmetric(self, points: FloatingArray) -> FloatingArray:
        pass

    def _coords_full(
        self, points: FloatingArray, *, value: Literal["min", "max"] | float = 0.0
    ) -> FloatingArray:
        """Specify point coordinates along symmetric axes on grids.

        Args:
            points (:class:`~numpy.ndarray`):
                The points specified with `num_axes` coordinates, not specifying
                coordinates along symmetry axes of the grid.
            value (str or float):
                Value of the points along symmetry axes. The special values `min` and
                `max` denote the minimal and maximal values along the respective
                coordinates.

        Returns:
            :class:`~numpy.ndarray`: The points with all `dim` coordinates
        """
        if self.num_axes == self.dim:
            return points
        if points.shape[-1] != self.num_axes:
            msg = f"Points need to be specified as {self.axes}"
            raise DimensionError(msg)
        res = np.empty((*points.shape[:-1], self.dim), dtype=points.dtype)
        j = 0
        for i in range(self.dim):
            if i in self._axes_described:
                res[..., i] = points[..., j]
                j += 1
            else:
                if value == "min":
                    res[..., i] = self.c.coordinate_limits[i][0]
                elif value == "max":
                    res[..., i] = self.c.coordinate_limits[i][1]
                else:
                    res[..., i] = value
        return res

    def transform(
        self, coordinates: FloatingArray, source: CoordsType, target: CoordsType
    ) -> FloatingArray:
        pass

    def contains_point(
        self,
        points: FloatingArray,
        *,
        coords: Literal["cartesian", "cell", "grid"] = "cartesian",
    ) -> NDArray[np.bool]:
        pass

    def iter_mirror_points(
        self, point: FloatingArray, with_self: bool = False, only_periodic: bool = True
    ) -> Iterator[FloatingArray]:
        pass

    @fill_in_docstring
    def get_boundary_conditions(
        self, bc: BoundariesData = "auto_periodic_neumann", rank: int = 0
    ) -> BoundariesBase:
        """Constructs boundary conditions from a flexible data format.

        Args:
            bc (str or list or tuple or dict):
                The boundary conditions applied to the field.
                {ARG_BOUNDARIES}
            rank (int):
                The tensorial rank of the value associated with the boundary conditions.

        Returns:
            :class:`~pde.grids.boundaries.axes.BoundariesBase`: The boundary conditions
            for all axes.

        Raises:
            ValueError:
                If the data given in `bc` cannot be read
            PeriodicityError:
                If the boundaries are not compatible with the periodic axes of the grid.
        """
        from .boundaries import BoundariesBase

        if self._mesh is None:
            bcs = BoundariesBase.from_data(bc, grid=self, rank=rank)

        else:
            bcs_base = BoundariesBase.from_data(bc, grid=self._mesh.basegrid, rank=rank)
            bcs = self._mesh.extract_boundary_conditions(bcs_base)

        return bcs

    def get_line_data(
        self, data: NumericArray, extract: str = "auto"
    ) -> dict[str, Any]:
        """Return a line cut through the grid.

        Args:
            data (:class:`~numpy.ndarray`):
                The values at the grid points
            extract (str):
                Determines which cut is done through the grid. Possible choices depend
                on the actual grid.

        Returns:
            dict: A dictionary with information about the line cut, which is convenient
            for plotting.
        """
        raise NotImplementedError

    def get_image_data(self, data: NumericArray) -> dict[str, Any]:
        """Return a 2d-image of the data.

        Args:
            data (:class:`~numpy.ndarray`):
                The values at the grid points

        Returns:
            dict: A dictionary with information about the data convenient for plotting.
        """
        raise NotImplementedError

    def get_vector_data(self, data: NumericArray, **kwargs) -> dict[str, Any]:
        r"""Return data to visualize vector field.

        Args:
            data (:class:`~numpy.ndarray`):
                The vectorial values at the grid points
            \**kwargs:
                Arguments forwarded to
                :meth:`~pde.grids.base.GridBase.get_image_data`.

        Returns:
            dict: A dictionary with information about the data convenient for plotting.
        """
        if self.dim != 2:
            msg = "Can only plot generic vector fields for dim=2"
            raise DimensionError(msg)
        if data.shape != (self.dim, *self.shape):
            msg = (
                f"Shape {data.shape} of the data array is not compatible with grid "
                f"shape {self.shape}"
            )
            raise ValueError(msg)

        img_coord0 = self.get_image_data(data[0], **kwargs)
        img_coord1 = self.get_image_data(data[1], **kwargs)

        points_cart = np.stack((img_coord0["xs"], img_coord0["ys"]), axis=-1)
        points = self.c._pos_from_cart(points_cart)

        img_data = img_coord0
        img_data["data_x"], img_data["data_y"] = self._vector_to_cartesian(
            points, [img_coord0["data"], img_coord1["data"]]
        )
        img_data.pop("data")
        return img_data

    def get_random_point(
        self,
        *,
        boundary_distance: float = 0,
        coords: CoordsType = "cartesian",
        rng: np.random.Generator | None = None,
    ) -> FloatingArray:
        """Return a random point within the grid.

        Args:
            boundary_distance (float):
                The minimal distance this point needs to have from all boundaries.
            coords (str):
                Determines the coordinate system in which the point is specified. Valid
                values are `cartesian`, `cell`, and `grid`;
                see :meth:`~pde.grids.base.GridBase.transform`.
            rng (:class:`~numpy.random.Generator`):
                Random number generator (default: :func:`~numpy.random.default_rng()`)

        Returns:
            :class:`~numpy.ndarray`: The coordinates of the random point
        """
        raise NotImplementedError

    @hybridmethod  # type: ignore
    @property
    def operators(cls) -> set[str]:
        pass

    @operators.instancemethod  # type: ignore
    @property
    def operators(self) -> set[str]:
        pass

    @cached_method()
    def make_operator_no_bc(
        self,
        operator: str | OperatorInfo,
        *,
        backend: str | BackendBase = "default",
        dtype: DTypeLike | None = None,
        **kwargs,
    ) -> OperatorImplType:
        """Return a compiled function applying an operator without boundary conditions.

        A function that takes the discretized full data as an input and an array of
        valid data points to which the result of applying the operator is written.

        Note:
            The resulting function does not check whether the ghost cells of the input
            array have been supplied with sensible values. It is the responsibility of
            the user to set the values of the ghost cells beforehand. Use this function
            only if you absolutely know what you're doing. In all other cases,
            :meth:`make_operator` is probably the better choice.

        Args:
            operator (str):
                Identifier for the operator. Some examples are 'laplace', 'gradient', or
                'divergence'. The registered operators for this grid can be obtained
                from the :attr:`~pde.grids.base.GridBase.operators` attribute.
            backend (str):
                The backend to use for making the operator
            dtype (numpy dtype):
                The data type of the field.
            **kwargs:
                Specifies extra arguments influencing how the operator is created.

        Returns:
            callable: the function that applies the operator. This function has the
            signature (arr: NumericArray, out: NumericArray), so they `out` array need
            to be supplied explicitly.
        """
        from ..backends import get_backend

        return get_backend(backend).make_operator_no_bc(
            self, operator=operator, dtype=dtype, **kwargs
        )

    @fill_in_docstring
    def make_operator(
        self,
        operator: str | OperatorInfo,
        bc: BoundariesData,
        *,
        backend: str | BackendBase[TNativeArray] = "default",
        dtype: DTypeLike | None = None,
        **kwargs,
    ) -> OperatorType:
        """Return a compiled function applying an operator with boundary conditions.

        Args:
            operator (str):
                Identifier for the operator. Some examples are 'laplace', 'gradient', or
                'divergence'. The registered operators for this grid can be obtained
                from the :attr:`~pde.grids.base.GridBase.operators` attribute.
            bc (str or list or tuple or dict):
                The boundary conditions applied to the field.
                {ARG_BOUNDARIES}
            backend (str):
                The backend to use for making the operator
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
        parameters, like time. Note that the `numba` backend requires a special calling
        convention to make it compatible with Numba. The following example shows how to
        pass the current time `t`:

        .. code-block:: python

            from pde.backends.numba.utils import numba_dict

            operator = grid.make_operator(
                "laplace", bc={"value_expression": "t"}, backend="numba"
            )
            operator(field.data, args=numba_dict(t=t))

        Returns:
            callable: the function that applies the operator. This function has the
            signature (arr: NumericArray, out: NumericArray = None, args=None).
        """
        from ..backends import get_backend

        backend_impl = get_backend(backend)
        operator_info = backend_impl.get_operator_info(self, operator)

        bcs = self.get_boundary_conditions(bc, rank=operator_info.rank_in)
        return backend_impl.make_operator(
            self, operator_info, bcs=bcs, dtype=dtype, **kwargs
        )

    def slice(self, indices: Sequence[int]) -> GridBase:
        """Return a subgrid of only the specified axes.

        Args:
            indices (list):
                Indices indicating the axes that are retained in the subgrid

        Returns:
            :class:`GridBase`: The subgrid
        """
        msg = f"Slicing is not implemented for class {self.__class__.__name__}"
        raise NotImplementedError(msg)

    def plot(self) -> None:
        pass

    @property
    def typical_discretization(self) -> float:
        pass

    def integrate(
        self, data: NumberOrArray, axes: int | Sequence[int] | None = None
    ) -> NumberOrArray:
        """Integrates the discretized data over the grid.

        Args:
            data (:class:`~numpy.ndarray`):
                The values at the support points of the grid that need to be
                integrated.
            axes (list of int, optional):
                The axes along which the integral is performed. If omitted, all
                axes are integrated over.

        Returns:
            :class:`~numpy.ndarray`: The values integrated over the entire grid
        """
        if self.cell_volume_data is None:
            if axes is None:
                cell_volumes = self.cell_volumes
            else:
                raise NotImplementedError
        else:
            if axes is None:
                volume_list = self.cell_volume_data
            else:
                if isinstance(axes, int):
                    axes = (axes,)
                else:
                    axes = tuple(axes)  # required for numpy.sum
                volume_list = [
                    cell_vol if ax in axes else 1
                    for ax, cell_vol in enumerate(self.cell_volume_data)
                ]
            cell_volumes = functools.reduce(np.outer, volume_list)

        if not isinstance(data, np.ndarray) or data.ndim < self.num_axes:
            data = np.broadcast_to(data, self.shape)

        elif data.ndim > self.num_axes:
            offset = data.ndim - self.num_axes
            if axes is None:
                axes = tuple(range(offset, data.ndim))
            else:
                axes = tuple(offset + i for i in axes)

        integral = (data * cell_volumes).sum(axis=axes)

        if self._mesh is None or len(self._mesh) == 1:
            return integral  # type: ignore

        from mpi4py.MPI import COMM_WORLD

        integral_full = np.empty_like(integral)
        COMM_WORLD.Allreduce(integral, integral_full)
        return integral_full  # type: ignore

    def make_normalize_point_compiled(
        self, reflect: bool = True
    ) -> Callable[[FloatingArray], None]:
        pass

    @cached_method()
    def make_cell_volume_compiled(self, flat_index: bool = False) -> CellVolume:
        pass

    @cached_method()
    def _make_interpolator_compiled(
        self,
        *,
        fill: Number | None = None,
        with_ghost_cells: bool = False,
        cell_coords: bool = False,
    ) -> Callable[[NumericArray, FloatingArray], NumericArray]:
        pass

    def make_inserter_compiled(
        self, *, with_ghost_cells: bool = False
    ) -> Callable[[NumericArray, FloatingArray, NumberOrArray], None]:
        pass

    def make_integrator(
        self, backend: str | BackendBase = "numpy"
    ) -> Callable[[NumericArray], NumberOrArray]:
        pass


def registered_grids() -> dict[str, type[GridBase]]:
    """Returns all grids available in the package.

    Returns:
        dict: a dictionary with the names of the grids and the associated class
    """
    return {
        name: cls
        for name, cls in GridBase._subclasses.items()
        if not (
            name.endswith("Base") or (hasattr(cls, "deprecated") and cls.deprecated)
        )
    }


def registered_operators() -> dict[str, list[str]]:
    """Returns all operators that are currently defined.

    Returns:
        dict: a dictionary with the names of the operators defined for each grid class
    """
    return {name: sorted(cls.operators) for name, cls in registered_grids().items()}


__all__ = [
    "DimensionError",
    "DomainError",
    "GridBase",
    "PeriodicityError",
    "registered_grids",
    "registered_operators",
]

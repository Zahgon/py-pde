
from __future__ import annotations

import numbers
from typing import TYPE_CHECKING, Literal

import numpy as np

from ..grids import CartesianGrid, UnitGrid
from ..grids.base import DimensionError, DomainError, GridBase
from ..tools.docstrings import fill_in_docstring
from .datafield_base import DataFieldBase

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from numpy.typing import DTypeLike

    from ..grids.boundaries.axes import BoundariesData
    from ..tools.typing import Number, NumberOrArray
    from .vectorial import VectorField


class ScalarField(DataFieldBase):

    rank = 0

    @classmethod
    @fill_in_docstring
    def from_expression(
        cls,
        grid: GridBase,
        expression: str,
        *,
        user_funcs: dict[str, Callable] | None = None,
        consts: dict[str, NumberOrArray] | None = None,
        label: str | None = None,
        dtype: DTypeLike | None = None,
    ) -> ScalarField:
        """Create a scalar field on a grid from a given expression.

        Warning:
            {WARNING_EXEC}

        Args:
            grid (:class:`~pde.grids.base.GridBase`):
                Grid defining the space on which this field is defined
            expression (str):
                Mathematical expression for the scalar value as a function of the
                position on the grid. The expression may contain standard mathematical
                functions and it may depend on the axes labels of the grid.
                More information can be found in the
                :ref:`expression documentation <documentation-expressions>`.
            user_funcs (dict, optional):
                A dictionary with user defined functions that can be used in the
                expression
            consts (dict, optional):
                A dictionary with user defined constants that can be used in the
                expression. The values of these constants should either be numbers or
                :class:`~numpy.ndarray`.
            label (str, optional):
                Name of the field
            dtype (numpy dtype):
                The data type of the field. If omitted, it will be determined from
                `data` automatically.
        """
        from ..tools.expressions import ScalarExpression

        if "cartesian" in str(expression):
            if consts is None:
                consts = {}
            if "cartesian" not in consts:
                coords_cart = grid.point_to_cartesian(grid.cell_coords)
                consts["cartesian"] = np.moveaxis(coords_cart, -1, 0)
            assert "cartesian" in consts

        expr = ScalarExpression(
            expression=expression,
            signature=grid.axes,
            user_funcs=user_funcs,
            consts=consts,
            repl=grid.c._axes_alt_repl,
            allow_indexed=True,
        )
        points = [grid.cell_coords[..., i] for i in range(grid.num_axes)]

        try:
            data = expr(*points)
        except ValueError:
            data = np.empty(grid.shape)
            for cells in np.ndindex(*grid.shape):
                data[cells] = expr(*grid.cell_coords[cells])

        return cls(grid=grid, data=data, label=label, dtype=dtype)

    @classmethod
    def from_image(
        cls,
        path: Path | str,
        bounds: Sequence[tuple[float, float]] | None = None,
        periodic: bool | Sequence[bool] = False,
        *,
        label: str | None = None,
    ) -> ScalarField:
        pass

    @DataFieldBase._data_flat.setter  # type: ignore
    def _data_flat(self, value):
        pass

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        """Support unary numpy ufuncs, like np.sin, but also np.multiply."""
        if method == "__call__":

            arrs = []
            for arg in inputs:
                if isinstance(arg, numbers.Number):
                    arrs.append(arg)
                elif isinstance(arg, np.ndarray):
                    if arg.shape != self.data.shape:
                        msg = (
                            "Data shapes incompatible"
                            f" ({arg.shape} != {self.data.shape}"
                        )
                        raise RuntimeError(msg)
                    arrs.append(arg)
                elif isinstance(arg, self.__class__):
                    self.assert_field_compatible(arg)
                    arrs.append(arg.data)
                else:
                    return NotImplemented

            if "out" in kwargs:
                out = kwargs.pop("out")[0]
                self.assert_field_compatible(out)
                kwargs["out"] = (out.data,)
                ufunc(*arrs, **kwargs)
                return out
            return self.__class__(self.grid, data=ufunc(*arrs, **kwargs))
        return NotImplemented

    @fill_in_docstring
    def laplace(
        self,
        bc: BoundariesData | None,
        out: ScalarField | None = None,
        **kwargs,
    ) -> ScalarField:
        pass

    @fill_in_docstring
    def gradient_squared(
        self,
        bc: BoundariesData | None,
        out: ScalarField | None = None,
        **kwargs,
    ) -> ScalarField:
        pass

    @fill_in_docstring
    def gradient(
        self,
        bc: BoundariesData | None,
        out: VectorField | None = None,
        **kwargs,
    ) -> VectorField:
        """Apply gradient operator and return result as a field.

        Args:
            bc:
                The boundary conditions applied to the field.
                {ARG_BOUNDARIES_OPTIONAL}
            out (VectorField, optional):
                Optional vector field to which the result is written.
            **kwargs:
                Additional keyword arguments (e.g., label)

        Returns:
            :class:`~pde.fields.vectorial.VectorField`: result of applying the operator
        """
        return self.apply_operator("gradient", bc=bc, out=out, **kwargs)  # type: ignore

    def project(
        self,
        axes: str | Sequence[str],
        *,
        method: Literal[
            "integral", "average", "mean", "maximum", "max", "minimum", "min"
        ] = "integral",
        label: str | None = None,
    ) -> ScalarField:
        pass

    def slice(
        self,
        position: dict[str, float],
        *,
        method: Literal["nearest"] = "nearest",
        label: str | None = None,
    ) -> ScalarField:
        """Slice data at a given position.

        Note:
            This method should not be used to evaluate fields right at the boundary
            since it does not respect boundary conditions. Use
            :meth:`~ScalarField.get_boundary_field` to obtain the values directly on the
            boundary.

        Args:
            position (dict):
                Determines the location of the slice using a dictionary supplying
                coordinate values for a subset of axes. Axes not mentioned in the
                dictionary are retained and form the slice. For instance, in a 2d
                Cartesian grid, `position = {'x': 1}` slices along the y-direction at
                x=1. Additionally, the special positions 'low', 'mid', and 'high' are
                supported to reference relative positions along the axis.
            method (str):
                The method used for slicing. Currently, we only support `nearest`, which
                takes data from cells defined on the grid.
            label (str, optional):
                The label of the returned field

        Returns:
            :class:`~pde.fields.scalar.ScalarField`: The sliced data is a scalar field
            defined on a subgrid of the original grid.
        """
        grid = self.grid

        ax_remove, pos_values = [], np.zeros(grid.num_axes)
        for ax, pos in position.items():
            try:
                i = grid.axes.index(ax)
            except ValueError:
                msg = (
                    f"The axes {ax} is not contained in "
                    f"{self.grid} with axes {self.grid.axes}"
                )
                raise ValueError(msg) from None
            ax_remove.append(i)

            if isinstance(pos, str):
                if pos in {"min", "low", "lower"}:
                    pos_values[i] = grid.axes_coords[i][0]
                elif pos in {"max", "high", "upper"}:
                    pos_values[i] = grid.axes_coords[i][-1]
                elif pos in {"mid", "middle", "center"}:
                    pos_values[i] = np.mean(grid.axes_bounds[i])
                else:
                    msg = f"Unknown position `{pos}`"
                    raise ValueError(msg)
            else:
                pos_values[i] = float(pos)

        ax_all = range(grid.num_axes)
        ax_retain = tuple(sorted(set(ax_all) - set(ax_remove)))
        sliced_grid = grid.slice(ax_retain)

        if method == "nearest":
            idx: list[int | slice] = []
            for i in range(grid.num_axes):
                if i in ax_remove:
                    pos = pos_values[i]
                    axis_bounds = grid.axes_bounds[i]
                    if pos < axis_bounds[0] or pos > axis_bounds[1]:
                        msg = f"Position {grid.axes[i]} = {pos} is outside the domain"
                        raise DomainError(msg)
                    idx.append(int(np.argmin((grid.axes_coords[i] - pos) ** 2)))
                else:
                    idx.append(slice(None))
            subdata = self.data[tuple(idx)]

        else:
            msg = f"Unknown slicing method `{method}`"
            raise ValueError(msg)

        return self.__class__(grid=sliced_grid, data=subdata, label=label)

    def to_scalar(
        self, scalar: str | Callable = "auto", *, label: str | None = None
    ) -> ScalarField:
        """Return a modified scalar field by applying method `scalar`

        Args:
            scalar (str or callable):
                Determines the method used for obtaining the scalar. If this is a
                callable, it is simply applied to self.data and a new scalar field with
                this data is returned. Alternatively, pre-defined methods can be
                selected using strings. Here, `abs` and `norm` denote the norm of each
                entry of the field, while `norm_squared` returns the squared norm. The
                default `auto` is to return a (unchanged) copy of a real field and the
                norm of a complex field.
            label (str, optional):
                Name of the returned field

        Returns:
            :class:`~pde.fields.scalar.ScalarField`: Scalar field after applying the
            operation
        """
        if callable(scalar):
            data = scalar(self.data)
        elif scalar == "auto":
            if np.iscomplexobj(self.data):
                data = np.abs(self.data)
            else:
                data = self.data
        elif scalar == "abs" or scalar == "norm":
            data = np.abs(self.data)
        elif scalar == "norm_squared":
            data = self.data * self.data.conj()
        else:
            msg = f"Unknown method `{scalar}` for `to_scalar`"
            raise ValueError(msg)

        return ScalarField(grid=self.grid, data=data, label=label)

    @fill_in_docstring
    def interpolate_to_grid(
        self: ScalarField,
        grid: GridBase,
        *,
        bc: BoundariesData | None = None,
        fill: Number | None = None,
        label: str | None = None,
    ) -> ScalarField:
        pass

    @fill_in_docstring
    def get_boundary_field(
        self,
        index: str | tuple[int, bool],
        bc: BoundariesData | None = None,
        *,
        label: str | None = None,
    ) -> ScalarField:
        pass

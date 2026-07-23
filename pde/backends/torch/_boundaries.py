
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor

from ...grids.boundaries.local import (
    BCBase,
    ConstBC1stOrderBase,
    ConstBC2ndOrderBase,
    CurvatureBC,
    DirichletBC,
    ExpressionBC,
    MixedBC,
    NeumannBC,
    _PeriodicBC,
)
from .utils import TorchOperatorBase

if TYPE_CHECKING:
    from ...grids.boundaries.axes import BoundariesList, BoundariesSetter

_logger = logging.getLogger(__name__)
""":class:`logging.Logger`: Logger instance."""


class TorchConstBC1stOrderBoundary(TorchOperatorBase):

    const: Tensor
    factor: Tensor

    def __init__(self, bc: ConstBC1stOrderBase, *, dtype: np.dtype):
        super().__init__(dtype=dtype)
        self.bc = bc
        if bc.value_is_linked:
            raise NotImplementedError

        self.i_write = -1 if self.bc.upper else 0
        self.get_virtual_point_data_1storder()

    def get_virtual_point_data_1storder(self):
        pass

    def forward(self, data_full: Tensor, args=None) -> Tensor:
        pass


class TorchConstBC2ndOrderBoundary(TorchOperatorBase):

    const: Tensor
    factor: Tensor

    def __init__(self, bc: ConstBC2ndOrderBase, *, dtype: np.dtype):
        super().__init__(dtype=dtype)
        self.bc = bc
        if bc.value_is_linked:
            raise NotImplementedError

        self.i_write = -1 if self.bc.upper else 0
        self.get_virtual_point_data_2ndorder()

    def get_virtual_point_data_2ndorder(self):
        pass

    def forward(self, data_full: Tensor, args=None) -> Tensor:
        pass


class TorchExpressionBCBoundary(TorchOperatorBase):

    def __init__(self, bc: ExpressionBC, *, dtype: np.dtype):
        super().__init__(dtype=dtype)
        self.bc = bc

        self.i_write = -1 if bc.upper else 0
        self.i_read = bc._get_value_cell_index(with_ghost_cells=True)

        bc_coords_np = np.moveaxis(
            bc.grid._boundary_coordinates(axis=bc.axis, upper=bc.upper), -1, 0
        )
        self._bc_coords_np = [
            np.asarray(bc_coords_np[i]) for i in range(bc.grid.num_axes)
        ]

        for i, coords in enumerate(bc_coords_np):
            self.register_array(f"c{i}", np.asarray(coords, dtype=dtype))

        self.dx = dtype.type(bc.grid.discretization[bc.axis])
        self.warn_t_missing = (not bc._is_func) and bc._func_expression.depends_on("t")

        if bc._is_func:
            self.func = bc._make_function()
        else:
            self.func = bc._func_expression.get_function(
                backend="torch", single_arg=False
            )

    def forward(self, data_full: Tensor, args=None) -> Tensor:
        pass


def make_local_ghost_cell_setter(bc: BCBase, *, dtype: np.dtype) -> torch.nn.Module:
    pass


class TorchGhostCellSetter(torch.nn.Module):

    def __init__(self, bcs: BoundariesList, *, dtype: np.dtype):
        """
        Args:
            bcs (:class:`~pde.grids.boundaries.axes.BoundariesList`):
                The boundary conditions applied to the field.
            dtype:
                The dtype of the data
        """
        super().__init__()
        self.ghost_cell_setters = torch.nn.ModuleList(
            [
                make_local_ghost_cell_setter(bc_local, dtype=dtype)
                for bc_axis in bcs
                for bc_local in bc_axis
            ]
        )

    def forward(self, data_full: Tensor, args=None) -> Tensor:
        pass


class TorchBoundariesSetter(torch.nn.Module):

    def __init__(self, bcs: BoundariesSetter, *, dtype: np.dtype):
        """
        Args:
            bcs (:class:`~pde.grids.boundaries.axes.BoundariesSetter`):
                The boundary conditions applied to the field.
        """
        super().__init__()
        self.set_ghost_cells = bcs._setter

    def forward(self, data_full: Tensor, args=None) -> Tensor:
        pass

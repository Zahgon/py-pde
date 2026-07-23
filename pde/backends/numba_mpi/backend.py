
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numba.extending import register_jitable

from ...grids.boundaries.local import _MPIBC, BCBase
from ..numba.backend import NumbaBackend

if TYPE_CHECKING:
    from collections.abc import Callable

    from ...grids.base import GridBase
    from ...grids.boundaries.axis import BoundaryAxisBase
    from ...tools.typing import GhostCellSetter, NumberOrArray, NumericArray


class NumbaMPIBackend(NumbaBackend):

    config_inheritance = ["numba"]  # inherit config of "numba" module
    supports_mpi = True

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
        if not isinstance(bc, _MPIBC):
            return super()._make_local_ghost_cell_setter(bc)

        from ...tools.mpi import mpi_recv

        cell = bc._neighbor_id
        flag = bc._mpi_flag
        num_axes = bc.grid.num_axes
        axis = bc.axis
        idx = -1 if bc.upper else 0  # index for writing data

        if num_axes == 1:

            def ghost_cell_setter(data_full: NumericArray, args=None) -> None:
                if data_full.ndim == 1:
                    buffer = np.empty((), dtype=data_full.dtype)
                    mpi_recv(buffer, cell, flag)
                    data_full[..., idx] = buffer
                else:
                    mpi_recv(data_full[..., idx], cell, flag)

        elif num_axes == 2:
            if axis == 0:

                def ghost_cell_setter(data_full: NumericArray, args=None) -> None:
                    mpi_recv(data_full[..., idx, 1:-1], cell, flag)

            else:

                def ghost_cell_setter(data_full: NumericArray, args=None) -> None:
                    mpi_recv(data_full[..., 1:-1, idx], cell, flag)

        elif num_axes == 3:
            if axis == 0:

                def ghost_cell_setter(data_full: NumericArray, args=None) -> None:
                    mpi_recv(data_full[..., idx, 1:-1, 1:-1], cell, flag)

            elif axis == 1:

                def ghost_cell_setter(data_full: NumericArray, args=None) -> None:
                    mpi_recv(data_full[..., 1:-1, idx, 1:-1], cell, flag)

            else:

                def ghost_cell_setter(data_full: NumericArray, args=None) -> None:
                    mpi_recv(data_full[..., 1:-1, 1:-1, idx], cell, flag)

        else:
            raise NotImplementedError

        return register_jitable(ghost_cell_setter)  # type: ignore

    def _make_local_ghost_cell_sender(self, bc: BCBase) -> GhostCellSetter:
        """Return function that sends data to set ghost cells for other boundaries.

        Args:
            bc (:class:`~pde.grids.boundaries.local.BCBase`):
                Defines the boundary conditions for a particular side, for which the
                sender should be defined.
        """
        if not isinstance(bc, _MPIBC):

            @register_jitable
            def noop(data_full: NumericArray, args=None) -> None:
                """No-operation as the default case."""

            return noop  # type: ignore

        from ...tools.mpi import mpi_send

        cell = bc._neighbor_id
        flag = bc._mpi_flag
        num_axes = bc.grid.num_axes
        axis = bc.axis
        idx = -2 if bc.upper else 1  # index for reading data

        if num_axes == 1:

            def ghost_cell_sender(data_full: NumericArray, args=None) -> None:
                pass

        elif num_axes == 2:
            if axis == 0:

                def ghost_cell_sender(data_full: NumericArray, args=None) -> None:
                    pass

            else:

                def ghost_cell_sender(data_full: NumericArray, args=None) -> None:
                    pass

        elif num_axes == 3:
            if axis == 0:

                def ghost_cell_sender(data_full: NumericArray, args=None) -> None:
                    pass

            elif axis == 1:

                def ghost_cell_sender(data_full: NumericArray, args=None) -> None:
                    pass

            else:

                def ghost_cell_sender(data_full: NumericArray, args=None) -> None:
                    pass

        else:
            raise NotImplementedError

        return register_jitable(ghost_cell_sender)  # type: ignore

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
        ghost_cell_sender_low = self._make_local_ghost_cell_sender(bc_axis.low)
        ghost_cell_sender_high = self._make_local_ghost_cell_sender(bc_axis.high)
        ghost_cell_setter_low = self._make_local_ghost_cell_setter(bc_axis.low)
        ghost_cell_setter_high = self._make_local_ghost_cell_setter(bc_axis.high)

        @register_jitable
        def ghost_cell_setter(data_full: NumericArray, args=None) -> None:
            """Helper function setting the conditions on all axes."""
            ghost_cell_sender_low(data_full, args=args)
            ghost_cell_sender_high(data_full, args=args)
            ghost_cell_setter_high(data_full, args=args)
            ghost_cell_setter_low(data_full, args=args)

        return ghost_cell_setter  # type: ignore

    def make_integrator(  # type: ignore
        self, grid: GridBase
    ) -> Callable[[NumericArray], NumberOrArray]:
        pass

    def make_mpi_synchronizer(
        self, operator: int | str = "MAX"
    ) -> Callable[[float], float]:
        pass

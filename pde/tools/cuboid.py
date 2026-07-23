
from __future__ import annotations

import itertools
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import DTypeLike

    from .typing import FloatOrArray, NumericArray


class Cuboid:

    _size: NumericArray

    def __init__(self, pos, size, mutable: bool = True):
        """Defines a cuboid from a position and a size vector.

        Args:
            pos (list):
                The position of the lower left corner. The length of this list
                determines the dimensionality of space
            size (list):
                The size of the cuboid along each dimension.
            mutable (bool):
                Flag determining whether the cuboid parameters can be changed
        """
        self._mutable = mutable
        self.pos = np.array(pos, copy=True)
        self.size = size  # implicitly sets correct shape
        self.pos.flags.writeable = self.mutable

    @property
    def size(self) -> NumericArray:
        return self._size

    @size.setter
    def size(self, value: FloatOrArray):
        self._size = np.array(value, self.pos.dtype)  # make copy
        if self.pos.shape != self._size.shape:
            msg = (
                f"Size vector (dim={len(self._size)}) must have the same "
                f"dimension as the position vector (dim={len(self.pos)})"
            )
            raise ValueError(msg)

        neg = self._size < 0
        self.pos[neg] += self._size[neg]
        self._size = np.abs(self._size)
        self._size.flags.writeable = self.mutable

    @property
    def corners(self) -> tuple[NumericArray, NumericArray]:
        pass

    @property
    def mutable(self) -> bool:
        pass

    @mutable.setter
    def mutable(self, value: bool):
        pass

    @classmethod
    def from_points(cls, p1: NumericArray, p2: NumericArray, **kwargs) -> Cuboid:
        pass

    @classmethod
    def from_bounds(cls, bounds: NumericArray, **kwargs) -> Cuboid:
        pass

    @classmethod
    def from_centerpoint(
        cls, centerpoint: NumericArray, size: NumericArray, **kwargs
    ) -> Cuboid:
        pass

    def copy(self) -> Cuboid:
        return self.__class__(self.pos, self.size)

    def __repr__(self):
        return f"{self.__class__.__name__}(pos={self.pos}, size={self.size})"

    def __add__(self, other: Cuboid) -> Cuboid:
        """The sum of two cuboids is the minimal cuboid enclosing both.

        Args:
            other: The cuboid to add
        """
        if isinstance(other, Cuboid):
            if self.dim != other.dim:
                msg = "Incompatible dimensions"
                raise RuntimeError(msg)
            a1, a2 = self.corners
            b1, b2 = other.corners
            return self.__class__.from_points(np.minimum(a1, b1), np.maximum(a2, b2))

        return NotImplemented

    def __eq__(self, other) -> bool:
        """Override the default equality test.

        Args:
            other: The object to compare to
        """
        if not isinstance(other, self.__class__):
            return NotImplemented
        return np.all(self.pos == other.pos) and np.all(self.size == other.size)  # type: ignore

    @property
    def dim(self) -> int:
        pass

    @property
    def bounds(self) -> tuple[tuple[float, float], ...]:
        pass

    @property
    def vertices(self) -> list[list[float]]:
        pass

    @property
    def diagonal(self) -> float:
        pass

    @property
    def surface_area(self) -> float:
        pass

    @property
    def centroid(self):
        pass

    @centroid.setter
    def centroid(self, center):
        pass

    @property
    def volume(self) -> float:
        pass

    def buffer(self, amount: FloatOrArray = 0, inplace=False) -> Cuboid:
        pass

    def contains_point(self, points: NumericArray) -> NumericArray:
        pass


def asanyarray_flags(
    data: NumericArray, dtype: DTypeLike | None = None, writeable: bool = True
):
    """Turns data into an array and sets the respective flags.

    A copy is only made if necessary

    Args:
        data (:class:`~numpy.ndarray`): numpy array that whose flags are adjusted
        dtype: The resultant dtype
        writeable (bool): Flag determining whether the results is writable

    Returns:
        :class:`~numpy.ndarray`:
            array with same data as `data` but with flags adjusted.
    """
    try:
        data_writeable = data.flags.writeable
    except AttributeError:
        result = np.array(data, dtype)
    else:
        if data_writeable != writeable:
            result = np.array(data, dtype)
        else:
            result = np.asanyarray(data, dtype)

    result.flags.writeable = writeable
    return result

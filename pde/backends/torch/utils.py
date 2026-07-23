
from collections.abc import Callable

import numpy as np
import torch
from numpy.typing import DTypeLike

from .typing import NUMPY_TO_TORCH_DTYPE


class TorchOperatorBase(torch.nn.Module):

    def __init__(self, *, dtype: DTypeLike):
        """Initialize the torch operator.

        Args:
            dtype:
                The data type of the field using the numpy convention
        """
        super().__init__()
        self.dtype = np.dtype(dtype)

    def register_array(self, name: str, arr: np.ndarray | torch.Tensor) -> None:
        pass


class TorchGaussianNoise(TorchOperatorBase):

    def __init__(self, data_shape, *, dtype, generator: torch.Generator | None = None):
        """
        Args:
            data_shape (tuple of ints):
                Shape of the output array
            dtype:
                Torch dtype of the returned data
            generator (:class:`torch.Generator` or None):
                Torch random number generator, which also allows setting the device on
                which the data is stored.
        """
        super().__init__(dtype=dtype)
        self.data_shape = data_shape
        self.generator = generator
        self.torch_dtype = NUMPY_TO_TORCH_DTYPE[self.dtype]

    def forward(self):
        pass


def torch_heaviside(x1: torch.Tensor, x2: torch.Tensor | None = None) -> torch.Tensor:
    pass


def torch_hypot(x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
    pass


SPECIAL_FUNCTIONS_TORCH: dict[str, Callable] = {
    "Heaviside": torch_heaviside,
    "hypot": torch_hypot,
}

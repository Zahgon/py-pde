
from __future__ import annotations

import errno
import functools
import importlib
import importlib.util
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, overload

import numpy as np

if TYPE_CHECKING:
    import types
    from collections.abc import Callable

    from numpy.typing import DTypeLike

    from .typing import ArrayLike, Number, NumericArray, TFunc, TNativeArray


_MODULE_AVAILABILITY_CACHE: dict[str, bool] = {}


def module_available(
    module_name: str, *, cache: bool = True, strict: bool = False
) -> bool:
    """Check whether a python module is available.

    Args:
        module_name (str):
            The name of the module to search
        cache (bool):
            Flag determining whether an internal cache is used to speed up the check
        strict (bool):
            If True, we actually try to import the full package

    Returns:
        `True` if the module can be imported and `False` otherwise
    """
    if cache and module_name in _MODULE_AVAILABILITY_CACHE:
        return _MODULE_AVAILABILITY_CACHE[module_name]  # use cached entry

    is_available = importlib.util.find_spec(module_name) is not None

    if is_available and strict:
        try:
            __import__(module_name)
        except ImportError:
            is_available = False
        else:
            is_available = True

    if cache:
        _MODULE_AVAILABILITY_CACHE[module_name] = is_available
    return is_available


def ensure_directory_exists(folder: str | Path):
    """Creates a folder if it not already exists.

    Args:
        folder (str): path of the new folder
    """
    try:
        Path(folder).mkdir(parents=True)
    except OSError as err:
        if err.errno != errno.EEXIST:
            raise


class _FlexibleDecorator(Protocol):

    @overload
    def __call__(self, function: TFunc) -> TFunc: ...

    @overload
    def __call__(self, *args, **kwargs) -> Callable[[TFunc], TFunc]: ...

    def __call__(self, *args, **kwargs) -> Callable: ...


def decorator_arguments(decorator: Callable) -> _FlexibleDecorator:
    pass


def import_class(identifier: str):
    pass


class classproperty(property):

    def __new__(cls, fget=None, doc=None):
        if fget is None:
            def wrapper(func):
                pass

            return wrapper

        return super().__new__(cls)

    def __init__(self, fget, doc=None):
        fget = self._wrap_fget(fget)

        super().__init__(fget=fget, doc=doc)

        if doc is not None:
            self.__doc__ = doc

    def __get__(self, obj, objtype):
        return self.fget.__wrapped__(objtype)

    def getter(self, fget):
        pass

    def setter(self, fset):
        msg = "classproperty is read-only"
        raise NotImplementedError(msg)

    def deleter(self, fdel):
        pass

    @staticmethod
    def _wrap_fget(orig_fget):
        pass


class hybridmethod:

    def __init__(self, fclass, finstance=None, doc=None):
        self.fclass = fclass
        self.finstance = finstance
        self.__doc__ = doc or fclass.__doc__
        self.__isabstractmethod__ = bool(getattr(fclass, "__isabstractmethod__", False))
        if finstance:
            self.__func__ = finstance

    def classmethod(self, fclass):
        pass

    def instancemethod(self, finstance):
        pass

    def __get__(self, instance, cls):
        if instance is None or self.finstance is None:
            return self.fclass.__get__(cls, None)
        return self.finstance.__get__(instance, cls)


def estimate_computation_speed(func: TFunc, *args, **kwargs) -> float:
    pass


def hdf_write_attributes(
    hdf_path,
    attributes: dict[str, Any] | None = None,
    raise_serialization_error: bool = False,
) -> None:
    """Write (JSON-serialized) attributes to a hdf file.

    Args:
        hdf_path:
            Path to a group or dataset in an open HDF file
        attributes (dict):
            Dictionary with values written as attributes
        raise_serialization_error (bool):
            Flag indicating whether serialization errors are raised or silently
            ignored
    """
    if attributes is None:
        return

    for key, value in attributes.items():
        try:
            value_serialized = json.dumps(value)
        except TypeError:
            if raise_serialization_error:
                raise
        else:
            hdf_path.attrs[key] = value_serialized


def number(value: Number | str) -> Number:
    """Convert a value into a float or complex number.

    Args:
        value (Number or str):
            The value which needs to be converted

    Result:
        Number: A complex number or a float if the imaginary part vanishes
    """
    if isinstance(value, str):
        value = value.replace(" ", "")
    result = complex(value)
    return result.real if result.imag == 0 else result


def get_common_dtype(*args):
    r"""Returns a dtype in which all arguments can be represented.

    Args:
        *args: All items (arrays, scalars, etc) to be checked

    Returns: numpy.cdouble if any entry is complex, otherwise np.double
    """
    for arg in args:
        if np.iscomplexobj(arg):
            return np.cdouble
    return np.double


def number_array(
    data: ArrayLike, dtype: DTypeLike | None = None, copy: bool | None = None
) -> NumericArray:
    pass


def get_array_namespace(arr: TNativeArray) -> types.ModuleType:
    """Get the namespace associated with an array.

    This function should be used to write general functions that can work with many
    backends, such as :mod:`jax`. We define this as a function, so we can overload this
    function for the `numba` backend, which does not yet support __array_namespace__.

    Args:
        arr (:class:`~numpy.ndarray` or another array type):
            The array whose namespace will be returned

    Returns:
        A python module defining typical functions that can be applied to arrays. In
        many cases this will be :mod:`numpy`.
    """
    if arr.__class__.__name__ == "Tensor":
        import torch

        return torch
    return arr.__array_namespace__()  # type: ignore

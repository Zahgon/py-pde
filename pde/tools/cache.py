
from __future__ import annotations

import collections
import functools
import logging
import numbers
from hashlib import sha1
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from scipy import sparse
from typing_extensions import Self

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from .typing import TFunc


def objects_equal(a, b) -> bool:
    pass


def _hash_iter(it: Iterable) -> int:
    pass


def hash_mutable(obj) -> int:
    pass


def hash_readable(obj) -> str:
    pass


SerializerMethod = Literal[
    "hash", "hash_mutable", "hash_readable", "json", "pickle", "yaml"
]


def make_serializer(method: SerializerMethod) -> Callable:
    pass


def make_unserializer(method: SerializerMethod) -> Callable:
    pass


class DictFiniteCapacity(collections.OrderedDict):

    default_capacity: int = 100

    def __init__(self, *args, **kwargs):
        self.capacity = kwargs.pop("capacity", self.default_capacity)
        super().__init__(*args, **kwargs)

    def check_length(self):
        """Ensures that the dictionary does not grow beyond its capacity."""
        while len(self) > self.capacity:
            self.popitem(last=False)

    def __eq__(self, other):
        return super().__eq__(other) and self.capacity == other.capacity

    def __ne__(self, other):
        return super().__ne__(other) or self.capacity != other.capacity

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        self.check_length()

    def update(self, values):
        super().update(values)
        self.check_length()


class SerializedDict(collections.abc.MutableMapping):

    def __init__(
        self,
        key_serialization: SerializerMethod = "pickle",
        value_serialization: SerializerMethod = "pickle",
        storage_dict: dict | None = None,
    ):
        """Provides a dictionary whose keys and values are serialized.

        Args:
            key_serialization (str):
                Determines the serialization method for keys
            value_serialization (str):
                Determines the serialization method for values
            storage_dict (dict):
                Can be used to chose a different dictionary for the underlying
                storage mechanism (e.g., PersistentDict())
        """
        if storage_dict is None:
            self._data = {}
        else:
            self._data = storage_dict

        self.serialize_key = make_serializer(key_serialization)
        self.unserialize_key = make_unserializer(key_serialization)
        self.serialize_value = make_serializer(value_serialization)
        self.unserialize_value = make_unserializer(value_serialization)

    def __len__(self):
        return len(self._data)

    def __getitem__(self, key):
        key_s = self.serialize_key(key)
        value = self._data[key_s]
        return self.unserialize_value(value)

    def __setitem__(self, key, value):
        key_s = self.serialize_key(key)
        value_s = self.serialize_value(value)
        self._data[key_s] = value_s

    def __delitem__(self, key):
        key_s = self.serialize_key(key)
        del self._data[key_s]

    def __contains__(self, key):
        key_s = self.serialize_key(key)
        return key_s in self._data

    def __iter__(self):
        for key_s in self._data.__iter__():
            yield self.unserialize_key(key_s)


class _class_cache:

    def __init__(
        self,
        factory: Callable | None = None,
        extra_args: Iterable[str] | None = None,
        ignore_args: Iterable[str] | str | None = None,
        hash_function: SerializerMethod = "hash_mutable",
        doc: str | None = None,
        name: str | None = None,
    ):
        r"""Decorator that caches calls in a dictionary attached to the instances. This
        can be used with most classes.

        Example:
            An example for using the class is::

                class Foo:
                    @cached_property()
                    def property(self):
                        return "Cached property"

                    @cached_method()
                    def method(self):
                        return "Cached method"


                foo = Foo()
                foo.property
                foo.method()

        The cache can be cleared by setting :code:`foo.\_cache\_methods = {}` if the
        cache factory is a simple dict, i.e, if :code:`factory == None`. Alternatively,
        each cached method has a :func:`clear_cache_of_obj` method, which clears the
        cache of this particular method. In the example above we could thus call
        :code:`foo.bar.clear\_cache\_of\_obj(foo)` to clear the cache.

        Note that the object instance has to be passed as a parameter, since the method
        :func:`bar` is defined on the class, not the instance, i.e., we could also call
        :code:`Foo.bar.clear\_cache\_of\_obj(foo)`. To clear the cache from within a
        method, one can thus call :code:`self.method_name.clear\_cache\_of\_obj(self)`,
        where `method\_name` is the name of the method whose cache is cleared

        Example:
            An advanced example is::

                class Foo:
                    def get_cache(self, name):
                        # `name` is the name of the method to cache
                        return DictFiniteCapacity()

                    @cached_method(factory="get_cache")
                    def foo(self):
                        return "Cached"

        Args:
            factory (callable):
                Function/class creating an empty cache. `dict` by default. This can be
                used with user-supplied storage backends by. The cache factory should
                return a dict-like object that handles the cache for the given method.
            extra_args (list):
                List of attributes of the class that are included in the cache key. They
                are then treated as if they are supplied as arguments to the method.
                This is important to include when the result of a method depends not
                only on method arguments but also on instance attributes.
            ignore_args (list):
                List of keyword arguments that are not included in the cache key. These
                should be arguments that do not influence the result of a method, e.g.,
                because they only affect how intermediate results are displayed.
            hash_function (str):
                An identifier determining what hash function is used on the arguments
            doc (str):
                Optional string giving the docstring of the decorated method
            name (str):
                Optional string giving the name of the decorated method
        """
        self.extra_args = extra_args
        self.hash_function = hash_function
        self.name = name

        if ignore_args is not None:
            if isinstance(ignore_args, str):
                ignore_args = [ignore_args]
            self.ignore_args: Iterable[str] | None = set(ignore_args)
        else:
            self.ignore_args = None

        if callable(factory):
            class_name = self.__class__.__name__
            msg = (
                f"Missing function call. Call this decorator as {class_name}() instead "
                f"of {class_name}"
            )
            raise TypeError(msg)

        self.factory = factory

    def _get_clear_cache_method(self) -> Callable[[Any], None]:
        pass

    def _get_wrapped_function(self, func: TFunc) -> TFunc:
        pass


class cached_property(_class_cache):

    def __call__(self, method) -> Self:
        """Apply the cache decorator to the property.

        Args:
            method: The method to decorate
        """
        self._cache_name = self.name
        self.clear_cache_of_obj = self._get_clear_cache_method()
        self.func = self._get_wrapped_function(method)

        self.__doc__ = self.func.__doc__
        self.__name__ = self.func.__name__
        self.__module__ = self.func.__module__
        return self

    def __get__(self, obj, owner):
        """Call the method to obtain the result for this property.

        Args:
            obj: The instance
            owner: The owner class
        """
        return self.func(obj)


class cached_method(_class_cache):

    def __call__(self, method: TFunc) -> TFunc:
        """Apply the cache decorator to the method.

        Args:
            method: The method to decorate
        """

        wrapper = self._get_wrapped_function(method)

        wrapper._cache_name = self.name  # type: ignore
        wrapper.clear_cache_of_obj = self._get_clear_cache_method()  # type: ignore

        return wrapper

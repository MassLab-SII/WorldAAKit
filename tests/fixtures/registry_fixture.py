"""Strict, read-only plugin discovery shared by pytest and unittest in each worker."""
from functools import cache


@cache
def builtin_registry():
    from worldaakit.registry import Registry

    return Registry.discover(strict=True)

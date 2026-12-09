"""Models: each entry module declares what its models consume and produce and runs them.

An entry (``pi05.py``) may declare several model ids; a complex one keeps its private code,
vendored sources and files in ``_backends/<entry>/``, and entries share base classes and API
helpers through ``_shared/``. Only top-level public modules are scanned. Models never import
or name benchmarks.
"""

"""Benchmarks: each entry module owns its evaluation protocol, harness, data and scoring.

An entry (``libero.py``) may declare several benchmark ids or profiles; a complex one
keeps its official code, clients, patches and data in ``_backends/<name>/``, and entries share
helpers through ``_shared/``. Only top-level public modules are scanned. Benchmarks never import
or name models.
"""

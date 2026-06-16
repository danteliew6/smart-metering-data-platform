"""Spark job wrappers for the medallion Silver/Gold layers.

These modules import PySpark lazily inside functions so the analytics package
(and its unit tests) stay import-safe on machines without Spark installed.
"""

"""Medallion analytics for the smart-metering data platform.

``analytics.core`` holds pure-Python (numpy/pandas) analytical functions that
are unit-testable on a laptop with no Spark dependency. ``analytics.jobs``
holds thin Spark wrappers that read Silver per partition into pandas and call
the core functions to write the Gold tables defined in ``docs/CONTRACT.md`` §4.
"""

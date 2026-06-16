"""Pure-Python data/transform logic, independent of the view layer.

These functions take and return plain :class:`pandas.DataFrame` objects so they
are deterministic and unit-testable without Dash or Databricks. The Dash
callbacks call these; the mock backend uses them to derive Gold tables from a
synthetic interval frame.
"""

"""
Entry-point for ``python -m cost_model``.

Python executes this file when the *package* is run as a script, i.e.::

    python -m cost_model [OPTIONS]

For ``python -m cost_model.estimator`` Python instead executes estimator.py
directly as ``__main__`` (this file is NOT involved in that case).  Both
routes call the same ``_cli()`` function and produce identical output.
"""

from cost_model.estimator import _cli

_cli()

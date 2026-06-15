"""
Entry-point for ``python -m cost_model`` and ``python -m cost_model.estimator``.

Running ``python -m cost_model.estimator`` invokes this file because Python
sets __name__ == '__main__' for the *package* __main__.py when using the
package-level invocation.  The estimator module itself does NOT have a
top-level ``if __name__ == '__main__'`` guard to avoid the double-import
warning from runpy.
"""

from cost_model.estimator import _cli

_cli()

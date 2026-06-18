# Databricks notebook source

# MAGIC %md
# MAGIC # Gold: batch-score the EV/PV classifier -> gold_ev_pv_predictions
# MAGIC
# MAGIC **Wheel-free import mechanism.** This notebook is deployed by Databricks Asset
# MAGIC Bundles (DABs), which syncs the whole repo to the bundle *files root* in the
# MAGIC workspace (`.../files/`). This notebook lands at `<files_root>/notebooks/<name>`
# MAGIC and the `analytics` package at `<files_root>/analytics`. The bootstrap cell below
# MAGIC derives `<files_root>` dynamically from this notebook's own location (no hardcoded
# MAGIC workspace path) and prepends it to `sys.path`, so `from analytics.jobs.gold_ev_pv_predictions import main`
# MAGIC resolves directly from the synced source — the single source of truth — without
# MAGIC building or attaching the project wheel.
# MAGIC
# MAGIC Parameters arrive as job `base_parameters` → notebook widgets, are read with
# MAGIC `dbutils.widgets.get`, reassembled into the module's CLI `argv`, and handed to its
# MAGIC existing `main()` so the real logic stays in `analytics/` and any exception
# MAGIC surfaces in this cell's output.
# MAGIC
# MAGIC This task runs on **serverless** compute. numpy/pandas are already on the
# MAGIC serverless image; the extra deps (scikit-learn>=1.3 + mlflow>=2.11) are installed with a
# MAGIC `%pip install` cell up top (serverless honors `%pip`), then
# MAGIC `dbutils.library.restartPython()` — so the sys.path bootstrap below runs in
# MAGIC the restarted interpreter and survives the restart.

# COMMAND ----------

# MAGIC %pip install scikit-learn>=1.3 mlflow>=2.11

# COMMAND ----------

# The %pip install above mutates the Python env; restart so the new packages
# are importable. On serverless this must precede the sys.path bootstrap.
dbutils.library.restartPython()

# COMMAND ----------

import os
import sys


def _bundle_files_root() -> str:
    """Return the bundle files root (parent of notebooks/) as a /Workspace path.

    Derived dynamically from this notebook's own workspace path so nothing is
    hardcoded: DABs syncs this notebook to <files_root>/notebooks/<name> and the
    analytics package to <files_root>/analytics, so the files root is two levels
    up from the notebook. Workspace objects are mounted under /Workspace for
    filesystem-style imports.
    """
    try:
        ctx = dbutils.notebook.entry_point.getDbutils().notebook().getContext()  # noqa: F821
        nb_path = ctx.notebookPath().get()  # e.g. /Users/.../files/notebooks/<name>
        root = os.path.dirname(os.path.dirname(nb_path))
        if not root.startswith("/Workspace"):
            root = "/Workspace" + root
        return root
    except Exception:
        # Fallback: under Workspace Files a notebook's CWD is its own directory.
        return os.path.dirname(os.getcwd())


_files_root = _bundle_files_root()
if _files_root not in sys.path:
    sys.path.insert(0, _files_root)
print(f"analytics import root: {_files_root}")

# COMMAND ----------

from analytics.jobs.gold_ev_pv_predictions import main

dbutils.widgets.text("silver_table", "")

_param_map = [
    ("--silver-table", "silver_table"),
]
argv: list[str] = []
for _flag, _name in _param_map:
    _value = dbutils.widgets.get(_name)
    if _value != "":
        argv += [_flag, _value]

print(f"calling main with argv={argv}")
_exit_code = main(argv)
print(f"main() returned exit code {_exit_code}")

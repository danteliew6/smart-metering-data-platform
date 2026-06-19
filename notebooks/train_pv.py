# Databricks notebook source

# MAGIC %md
# MAGIC # ML: train + register the supervised PV-only classifier
# MAGIC
# MAGIC The PV half of EV/PV detection, split into its own sized pipeline for
# MAGIC per-use_case cost attribution (use_case `pv_detection`). It reuses the same
# MAGIC feature builder (now defaulting to the 48h / 576-read lookback) and the same
# MAGIC free ground-truth label the combined EV/PV trainer uses; only the model is
# MAGIC PV-specific. The combined `ev_pv_classifier` path is untouched.
# MAGIC
# MAGIC **Wheel-free import mechanism.** This notebook is deployed by Databricks Asset
# MAGIC Bundles (DABs), which syncs the whole repo to the bundle *files root* in the
# MAGIC workspace (`.../files/`). This notebook lands at `<files_root>/notebooks/<name>`
# MAGIC and the `analytics` package at `<files_root>/analytics`. The bootstrap cell below
# MAGIC derives `<files_root>` dynamically from this notebook's own location (no hardcoded
# MAGIC workspace path) and prepends it to `sys.path`, so `from analytics.ml.train_pv import main`
# MAGIC resolves directly from the synced source — the single source of truth — without
# MAGIC building or attaching the project wheel.
# MAGIC
# MAGIC Parameters arrive as job `base_parameters` → notebook widgets, are read with
# MAGIC `dbutils.widgets.get`, reassembled into the module's CLI `argv`, and handed to its
# MAGIC existing `main()` so the real logic stays in `analytics/` and any exception
# MAGIC surfaces in this cell's output.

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

from analytics.ml.train_pv import main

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

# Databricks notebook source

# MAGIC %md
# MAGIC # Daily Health Monitoring — Transformer Overload (rolling 24h + persistence)
# MAGIC
# MAGIC Daily BATCH job that reads the per-(transformer, interval) transformer aggregate
# MAGIC (`gold_transformer_load` by default; `--source-table` can point it at the streaming
# MAGIC `gold_transformer_agg_live`) and, over a ROLLING 24-hour window per transformer,
# MAGIC records loading and flags the transformers that are **persistently** overloaded
# MAGIC (overloaded for at least `--persist-fraction` of the window, default 0.5), using
# MAGIC configurable thresholds. It writes one row per transformer to a new Gold table
# MAGIC `gold_transformer_health`. The rolling reduction is a DISTRIBUTED Spark `groupBy` —
# MAGIC the driver never collects the aggregate set. See
# MAGIC `analytics/jobs/health_transformer_overload.py` for the design.
# MAGIC
# MAGIC **Wheel-free import mechanism.** This notebook is deployed by Databricks Asset
# MAGIC Bundles (DABs), which syncs the whole repo to the bundle *files root* in the
# MAGIC workspace (`.../files/`). This notebook lands at `<files_root>/notebooks/<name>`
# MAGIC and the `analytics` package at `<files_root>/analytics`. The bootstrap cell below
# MAGIC derives `<files_root>` dynamically from this notebook's own location (no hardcoded
# MAGIC workspace path) and prepends it to `sys.path`, so
# MAGIC `from analytics.jobs.health_transformer_overload import main` resolves directly from
# MAGIC the synced source — the single source of truth — without building or attaching the
# MAGIC project wheel.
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

from analytics.jobs.health_transformer_overload import main

dbutils.widgets.text("source_table", "")
dbutils.widgets.text("health_table", "")
dbutils.widgets.text("window_hours", "")
dbutils.widgets.text("persist_fraction", "")
dbutils.widgets.text("interval_minutes", "")
dbutils.widgets.text("overload_fraction", "")
dbutils.widgets.text("window_end", "")

_param_map = [
    ("--source-table", "source_table"),
    ("--health-table", "health_table"),
    ("--window-hours", "window_hours"),
    ("--persist-fraction", "persist_fraction"),
    ("--interval-minutes", "interval_minutes"),
    ("--overload-fraction", "overload_fraction"),
    ("--window-end", "window_end"),
]
argv: list[str] = []
for _flag, _name in _param_map:
    _value = dbutils.widgets.get(_name)
    if _value != "":
        argv += [_flag, _value]

print(f"calling main with argv={argv}")
_exit_code = main(argv)
print(f"main() returned exit code {_exit_code}")

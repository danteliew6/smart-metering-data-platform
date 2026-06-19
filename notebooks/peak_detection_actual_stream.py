# Databricks notebook source

# MAGIC %md
# MAGIC # Continuous ACTUAL Peak Detection stream (gold_transformer_agg_live -> gold_peak_actual)
# MAGIC
# MAGIC Always-on Structured Streaming job that watches the LIVE transformer aggregate
# MAGIC (`gold_transformer_agg_live`, produced by the Wave-1 `transformer_agg_stream` job)
# MAGIC and tracks the running intraday MAX load per transformer for the CURRENT day as
# MAGIC new 5-minute reads arrive — the *actual* (realised) peak. It keep-MAX MERGE-upserts
# MAGIC one record per `(transformer_id, day)` into a new Gold table `gold_peak_actual`,
# MAGIC and optionally rolls the peak up to the feeder level in `gold_peak_actual_feeder`.
# MAGIC See `analytics/jobs/peak_detection_actual_stream.py` for the design.
# MAGIC
# MAGIC **Wheel-free import mechanism.** This notebook is deployed by Databricks Asset
# MAGIC Bundles (DABs), which syncs the whole repo to the bundle *files root* in the
# MAGIC workspace (`.../files/`). This notebook lands at `<files_root>/notebooks/<name>`
# MAGIC and the `analytics` package at `<files_root>/analytics`. The bootstrap cell below
# MAGIC derives `<files_root>` dynamically from this notebook's own location (no hardcoded
# MAGIC workspace path) and prepends it to `sys.path`, so
# MAGIC `from analytics.jobs.peak_detection_actual_stream import main` resolves directly
# MAGIC from the synced source — the single source of truth — without building or
# MAGIC attaching the project wheel.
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

from analytics.jobs.peak_detection_actual_stream import main

dbutils.widgets.text("source_table", "")
dbutils.widgets.text("peak_table", "")
dbutils.widgets.text("feeder_peak_table", "")
dbutils.widgets.text("checkpoint_path", "")
dbutils.widgets.text("trigger", "5 minutes")
dbutils.widgets.text("metric", "")
dbutils.widgets.text("feeder_rollup", "")

_param_map = [
    ("--source-table", "source_table"),
    ("--peak-table", "peak_table"),
    ("--feeder-peak-table", "feeder_peak_table"),
    ("--checkpoint-path", "checkpoint_path"),
    ("--trigger", "trigger"),
    ("--metric", "metric"),
    ("--feeder-rollup", "feeder_rollup"),
]
argv: list[str] = []
for _flag, _name in _param_map:
    _value = dbutils.widgets.get(_name)
    if _value != "":
        argv += [_flag, _value]

print(f"calling main with argv={argv}")
_exit_code = main(argv)
print(f"main() returned exit code {_exit_code}")

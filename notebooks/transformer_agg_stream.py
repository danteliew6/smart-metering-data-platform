# Databricks notebook source

# MAGIC %md
# MAGIC # Continuous Transformer Aggregation stream (silver_interval -> gold_transformer_agg_live)
# MAGIC
# MAGIC Always-on Structured Streaming roll-up of per-meter Silver intervals to a
# MAGIC per-(transformer, 5-minute) Gold table, updated continuously as new reads arrive.
# MAGIC The streaming counterpart of the one-shot batch `gold_transformer_load` job; it
# MAGIC reuses `analytics.core.transformer.aggregate_transformers` read-only inside a
# MAGIC `foreachBatch` MERGE-upsert (see `analytics/jobs/transformer_agg_stream.py`).
# MAGIC
# MAGIC **Wheel-free import mechanism.** This notebook is deployed by Databricks Asset
# MAGIC Bundles (DABs), which syncs the whole repo to the bundle *files root* in the
# MAGIC workspace (`.../files/`). This notebook lands at `<files_root>/notebooks/<name>`
# MAGIC and the `analytics` package at `<files_root>/analytics`. The bootstrap cell below
# MAGIC derives `<files_root>` dynamically from this notebook's own location (no hardcoded
# MAGIC workspace path) and prepends it to `sys.path`, so
# MAGIC `from analytics.jobs.transformer_agg_stream import main` resolves directly from
# MAGIC the synced source — the single source of truth — without building or attaching
# MAGIC the project wheel.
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

from analytics.jobs.transformer_agg_stream import main

dbutils.widgets.text("silver_table", "")
dbutils.widgets.text("gold_table", "")
dbutils.widgets.text("checkpoint_path", "")
dbutils.widgets.text("trigger", "5 minutes")
dbutils.widgets.text("overload_fraction", "")
dbutils.widgets.text("imbalance_threshold", "")

_param_map = [
    ("--silver-table", "silver_table"),
    ("--gold-table", "gold_table"),
    ("--checkpoint-path", "checkpoint_path"),
    ("--trigger", "trigger"),
    ("--overload-fraction", "overload_fraction"),
    ("--imbalance-threshold", "imbalance_threshold"),
]
argv: list[str] = []
for _flag, _name in _param_map:
    _value = dbutils.widgets.get(_name)
    if _value != "":
        argv += [_flag, _value]

print(f"calling main with argv={argv}")
_exit_code = main(argv)
print(f"main() returned exit code {_exit_code}")

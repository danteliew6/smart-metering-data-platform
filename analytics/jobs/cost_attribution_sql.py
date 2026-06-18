"""Canonical cost-attribution SQL fragments (single source of truth).

Cost attribution prices ``system.billing.usage`` per *use_case*. On CLASSIC
compute each task's cluster carries ``custom_tags`` ({project, layer, use_case,
component}), so ``custom_tags['use_case']`` is the attribution key. On SERVERLESS
compute there is **no cluster**, so cluster custom_tags do not exist; the only
tags on a serverless usage row come from the **job-level** ``tags`` (verified to
propagate into ``system.billing.usage.custom_tags`` for serverless jobs).

That creates one hard limit, confirmed against this workspace's
``system.billing.usage``:

* serverless *job* usage rows expose ``job_id`` / ``job_run_id`` / ``job_name``
  and job-level ``custom_tags`` -- but **no** per-task identity
  (``usage_metadata.notebook_path``, ``run_name`` and any task key are NULL for
  all job usage, classic and serverless alike).

So a **single-task** serverless job can be fully attributed per use_case by
putting the use_case on its job-level ``tags`` (see ``cost_snapshot``); a
**multi-task** serverless job (``medallion_analytics``, whose seven tasks span
several use_cases) cannot carry a per-task use_case tag and exposes no per-task
key, so its serverless DBUs can only be attributed at *job* granularity. We
surface that honestly as the ``_medallion_serverless_batch`` bucket rather than
faking a per-use_case split (see PR body / cost_attribution/README.md).

This module builds the shared SQL so the three ad-hoc ``cost_attribution/*.sql``
queries and the daily ``analytics.jobs.cost_snapshot`` snapshot all attribute
identically. Whenever the map below changes, regenerate the .sql files with
``python -m cost_attribution._generate_sql`` (a test asserts they are in sync).
"""

from __future__ import annotations

PROJECT_TAG = "smart-metering"

# Far-future sentinel closing an open-ended price window (price_end_time NULL).
PRICE_WINDOW_SENTINEL = "2999-01-01"

# Canonical per-task notebook -> (use_case, layer), mirroring the classic
# cluster custom_tags. Keys are the notebooks/ basenames each task runs. This is
# the per-task serverless attribution key for usage_metadata.notebook_path.
#
# NOTE: in this workspace notebook_path is currently NULL for *all* job usage
# (classic + serverless), so this CASE is presently DORMANT for jobs and only
# the cluster-tag (classic) / job-tag (serverless single-task) paths fire. It is
# kept because it is the correct per-task key and auto-activates the moment
# Databricks populates notebook_path for serverless job tasks -- no SQL change
# needed then.
NOTEBOOK_ATTRIBUTION: dict[str, tuple[str, str]] = {
    "silver_interval": ("_silver_etl", "silver"),
    "gold_neutral_integrity": ("neutral_integrity", "gold"),
    "gold_transformer_load": ("transformer_aggregation", "gold"),
    "gold_ev_pv_detection": ("ev_pv_detection", "gold"),
    "gold_grid_topology": ("grid_topology_mapping", "gold"),
    "train_ev_pv": ("ev_pv_detection", "ml"),
    "score_ev_pv": ("ev_pv_detection", "ml"),
    "cost_snapshot": ("_cost_ops", "serving"),
    "silver_stream": ("streaming_silver", "silver"),
}

# Coarse per-job fallback for multi-task serverless jobs that expose no per-task
# identity. Keyed on a stable job_name substring from the bundle. (use_case,
# layer) -- underscore-prefixed use_case marks it internal/coarse (excludable),
# matching the existing tag convention.
JOB_NAME_FALLBACK: list[tuple[str, str, str]] = [
    ("smart-metering medallion analytics", "_medallion_serverless_batch", "_mixed"),
]

_NB_COL = "u.usage_metadata.notebook_path"
_JOBNAME_COL = "u.usage_metadata.job_name"


def _ours_case(which: int) -> str:
    """Build the OURS-specific CASE for use_case (which=0) or layer (which=1).

    Matches our per-task notebooks first (notebook_path), then the coarse
    per-job fallback (job_name). Returns NULL for anything that is not ours, so
    it doubles as the isolation predicate for serverless rows whose project tag
    did not propagate.
    """
    lines = ["    CASE"]
    for nb, pair in NOTEBOOK_ATTRIBUTION.items():
        lines.append(f"      WHEN {_NB_COL} LIKE '%/notebooks/{nb}' THEN '{pair[which]}'")
    for needle, use_case, layer in JOB_NAME_FALLBACK:
        value = use_case if which == 0 else layer
        lines.append(f"      WHEN {_JOBNAME_COL} LIKE '%{needle}%' THEN '{value}'")
    lines.append("    END")
    return "\n".join(lines)


BILLING_USAGE = "system.billing.usage"
BILLING_LIST_PRICES = "system.billing.list_prices"


def attributed_cte(
    *,
    project: str = PROJECT_TAG,
    date_predicate: str,
    usage_table: str = BILLING_USAGE,
    list_prices_table: str = BILLING_LIST_PRICES,
) -> str:
    """Return the shared ``attributed`` + ``priced`` CTEs.

    ``date_predicate`` is the (already-built, trusted) SQL filtering
    ``a.usage_date`` (e.g. ``a.usage_date BETWEEN :start AND :end`` or
    ``a.usage_date = DATE '2026-06-15'``). The result of the ``priced`` CTE has
    columns: ``usage_date, sku_name, usage_unit, usage_quantity, use_case,
    layer, cost_usd`` -- use_case/layer may be NULL (caller COALESCEs to
    ``'(untagged)'``).

    Attribution precedence for use_case (and layer):
      1. ``custom_tags['use_case']`` -- classic cluster tag, or serverless
         single-task job tag (the genuine per-use_case signal);
      2. our per-task notebook map (notebook_path) -- dormant today, forward-safe;
      3. our coarse per-job fallback (job_name) -- multi-task serverless bucket.

    Isolation: a row is ours iff it carries our ``project`` tag OR matches our
    identity CASE (``ours_use_case IS NOT NULL``); the latter never triggers on
    another project's generic ``use_case`` tag.
    """
    return (
        "WITH attributed AS (\n"
        "  SELECT\n"
        "    u.usage_date,\n"
        "    u.sku_name,\n"
        "    u.usage_unit,\n"
        "    u.usage_quantity,\n"
        "    u.usage_end_time,\n"
        "    u.custom_tags['project'] AS project,\n"
        "    u.custom_tags['use_case'] AS tag_use_case,\n"
        "    u.custom_tags['layer'] AS tag_layer,\n"
        f"{_ours_case(0)} AS ours_use_case,\n"
        f"{_ours_case(1)} AS ours_layer\n"
        f"  FROM {usage_table} u\n"
        "),\n"
        "priced AS (\n"
        "  SELECT\n"
        "    a.usage_date,\n"
        "    a.sku_name,\n"
        "    a.usage_unit,\n"
        "    a.usage_quantity,\n"
        "    COALESCE(a.tag_use_case, a.ours_use_case) AS use_case,\n"
        "    COALESCE(a.tag_layer, a.ours_layer) AS layer,\n"
        "    a.usage_quantity * lp.pricing.default AS cost_usd\n"
        "  FROM attributed a\n"
        f"  LEFT JOIN {list_prices_table} lp\n"
        "    ON a.sku_name = lp.sku_name\n"
        "   AND a.usage_unit = lp.usage_unit\n"
        "   AND a.usage_end_time >= lp.price_start_time\n"
        "   AND a.usage_end_time < COALESCE(lp.price_end_time, "
        f"TIMESTAMP '{PRICE_WINDOW_SENTINEL}')\n"
        f"  WHERE (a.project = '{project}' OR a.ours_use_case IS NOT NULL)\n"
        f"    AND {date_predicate}\n"
        ")"
    )

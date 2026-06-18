"""Canonical cost-attribution SQL fragment (single source of truth).

Cost attribution prices ``system.billing.usage`` per *use_case*. Every
smart-metering workload's usage carries ``custom_tags`` ({project, layer,
use_case, component}), and ``custom_tags['use_case']`` is the attribution key for
**both** compute paths in this PR:

* CLASSIC compute (the 7 medallion notebook tasks, the streaming upsert, and
  bronze/generator) -- each task's task-scoped cluster carries the four tags, so
  ``custom_tags`` is populated by the cluster;
* SERVERLESS compute (only ``cost_snapshot``, a single-task job) -- serverless
  has no cluster, but its job-level ``tags`` propagate into
  ``system.billing.usage.custom_tags`` (verified against this workspace), and
  because the job is single-use_case its job tags carry the full taxonomy.

So both reduce to the same ``custom_tags`` lookup -- there is no separate
serverless code path to union in. (An earlier revision attributed serverless
medallion tasks via ``usage_metadata.notebook_path`` / a job_name bucket; that
was dropped when the medallion tasks moved back to classic compute, which gives
full per-use_case fidelity through the cluster tags.)

This module builds the shared SQL so the three ad-hoc ``cost_attribution/*.sql``
queries and the daily ``analytics.jobs.cost_snapshot`` snapshot all attribute
identically. Whenever it changes, regenerate the .sql files with
``python -m cost_attribution._generate_sql`` (a test asserts they are in sync).
"""

from __future__ import annotations

PROJECT_TAG = "smart-metering"

# Far-future sentinel closing an open-ended price window (price_end_time NULL).
PRICE_WINDOW_SENTINEL = "2999-01-01"

BILLING_USAGE = "system.billing.usage"
BILLING_LIST_PRICES = "system.billing.list_prices"


def attributed_cte(
    *,
    project: str = PROJECT_TAG,
    date_predicate: str,
    usage_table: str = BILLING_USAGE,
    list_prices_table: str = BILLING_LIST_PRICES,
) -> str:
    """Return the shared ``priced`` CTE pricing one window of tagged usage.

    ``date_predicate`` is the (already-built, trusted) SQL filtering
    ``u.usage_date`` (e.g. ``u.usage_date BETWEEN :start AND :end`` or
    ``u.usage_date = DATE '2026-06-15'``). The result of the ``priced`` CTE has
    columns: ``usage_date, use_case, layer, sku_name, usage_unit, usage_quantity,
    cost_usd`` -- use_case/layer may be NULL (caller COALESCEs to ``'(untagged)'``).

    Attribution key is ``custom_tags['use_case']`` (cluster tag on classic, job
    tag on the serverless single-task cost_snapshot). Isolation is the constant
    ``custom_tags['project']`` filter every query shares.
    """
    return (
        "WITH priced AS (\n"
        "  SELECT\n"
        "    u.usage_date,\n"
        "    u.custom_tags['use_case'] AS use_case,\n"
        "    u.custom_tags['layer'] AS layer,\n"
        "    u.sku_name,\n"
        "    u.usage_unit,\n"
        "    u.usage_quantity,\n"
        "    u.usage_quantity * lp.pricing.default AS cost_usd\n"
        f"  FROM {usage_table} u\n"
        f"  LEFT JOIN {list_prices_table} lp\n"
        "    ON u.sku_name = lp.sku_name\n"
        "   AND u.usage_unit = lp.usage_unit\n"
        "   AND u.usage_end_time >= lp.price_start_time\n"
        "   AND u.usage_end_time < COALESCE(lp.price_end_time, "
        f"TIMESTAMP '{PRICE_WINDOW_SENTINEL}')\n"
        f"  WHERE u.custom_tags['project'] = '{project}'\n"
        f"    AND {date_predicate}\n"
        ")"
    )

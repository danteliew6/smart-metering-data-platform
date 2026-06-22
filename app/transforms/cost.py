"""Measured-cost transforms for the cost page.

The cost feature relies SOLELY on real, measured Databricks spend: the
``gold_cost_attribution_daily`` snapshot the ``cost_snapshot`` job logs from
``system.billing`` (read by the app via
:meth:`app.data.base.DataBackend.cost_attribution_daily`). There is no synthetic
/ heuristic model here — the prior heuristic estimator (``cost_model``) was
removed.

The model is:

  * ONE end-to-end pipeline run is measured as one snapshot day — the
    ``e2e_pipeline`` job runs once and the ``cost_snapshot`` job logs the
    resulting tagged spend for that ``usage_date``. So the latest snapshot day's
    total *is* the measured cost of one run.
  * The monthly figure is a straight extrapolation: ``per-run cost ×
    runs-per-month``, where ``runs-per-month`` comes from the ``e2e_pipeline``
    job's schedule (its Quartz cron in ``resources/e2e_pipeline.yml``), and is
    overridable from the UI when the schedule can't be read or differs.
  * Both the per-run total and the monthly figure are broken down per
    ``use_case`` and, within each use_case, per ``sku_name``.

Everything here is pure (no SQL / no backend), so the cost page and the tests
share it.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

# ── Runs-per-month basis ─────────────────────────────────────────────────────
# A calendar month averages 365.25 / 12 days; used to convert a per-day /
# per-hour cron cadence into a monthly run count.
_DAYS_PER_MONTH = 365.25 / 12  # ≈ 30.44

# Fallback cadence when the e2e_pipeline schedule can't be read and the user
# gives no override: assume one run per day (the bundle's configured daily
# cron). Surfaced in the UI as an editable, clearly-labeled input.
DEFAULT_RUNS_PER_MONTH = round(_DAYS_PER_MONTH, 1)  # 30.4

# The e2e_pipeline bundle resource — the source of truth for the run cadence.
# parents[2] == repo root (app/transforms/cost.py -> transforms -> app -> root).
_E2E_PIPELINE_RESOURCE = (
    Path(__file__).resolve().parents[2] / "resources" / "e2e_pipeline.yml"
)


def read_e2e_schedule_cron(resource_path: Path | None = None) -> str | None:
    """Extract the e2e_pipeline job's Quartz cron from its bundle resource.

    Reads ``resources/e2e_pipeline.yml`` and returns its
    ``quartz_cron_expression``, or ``None`` if the file or key is absent. Plain
    regex (no YAML dependency) and tolerant of the resource being excluded from
    the app's uploaded source — the deployed app then falls back to the user
    input cadence.
    """
    path = resource_path or _E2E_PIPELINE_RESOURCE
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None
    match = re.search(r"""quartz_cron_expression:\s*["']?([0-9*?/,\- ]+?)["']?\s*(?:#.*)?$""", text, re.MULTILINE)
    return match.group(1).strip() if match else None


def runs_per_month_from_cron(quartz_cron: str | None) -> float | None:
    """Best-effort monthly run count from a Quartz cron expression.

    Quartz fields are ``sec min hour day-of-month month day-of-week``. Handles
    the fixed cadences this platform uses — daily (``0 0 4 * * ?``), every-N-hours
    (``0 0 0/6 * * ?``), and weekly (a single fixed day-of-week) — and returns
    ``None`` for anything else so the caller falls back to a user-supplied
    cadence rather than guessing.
    """
    if not quartz_cron:
        return None
    fields = quartz_cron.split()
    if len(fields) not in (6, 7):  # Quartz allows an optional 7th (year) field.
        return None
    _sec, _minute, hour, dom, _month, dow = fields[:6]

    weekly = dow not in ("*", "?") and "," not in dow and "/" not in dow and "-" not in dow
    daily_domain = dom in ("*", "?")

    # Hour field cadence: "0/N" => every N hours; "*" => hourly; a single int =>
    # once per day at that hour.
    if hour.startswith("0/") or hour.startswith("*/"):
        try:
            step = int(hour.split("/")[1])
        except (ValueError, IndexError):
            return None
        if step <= 0:
            return None
        per_day = 24 / step
    elif hour == "*":
        per_day = 24.0
    elif hour.isdigit():
        per_day = 1.0
    else:
        return None  # ranges/lists of hours — not a cadence we model.

    if weekly:
        return per_day * (_DAYS_PER_MONTH / 7.0)
    if daily_domain:
        return per_day * _DAYS_PER_MONTH
    return None


def default_runs_per_month() -> tuple[float, str]:
    """Runs/month derived from the e2e_pipeline schedule, plus a basis string.

    Returns ``(runs_per_month, basis)`` where ``basis`` is a human-readable
    explanation suitable for the UI. Falls back to :data:`DEFAULT_RUNS_PER_MONTH`
    when the schedule can't be read or isn't a recognised fixed cadence.
    """
    cron = read_e2e_schedule_cron()
    if cron:
        rpm = runs_per_month_from_cron(cron)
        if rpm is not None:
            return round(rpm, 1), f"e2e_pipeline schedule (Quartz cron '{cron}')"
        return DEFAULT_RUNS_PER_MONTH, (
            f"e2e_pipeline cron '{cron}' is not a fixed cadence — assuming daily; "
            "adjust runs/month if needed"
        )
    return DEFAULT_RUNS_PER_MONTH, (
        "e2e_pipeline schedule not found — assuming a daily run; "
        "adjust runs/month if needed"
    )


# ── Measured per-run rollups (one snapshot day == one e2e run) ───────────────
# These reshape the MEASURED snapshot the app reads via
# DataBackend.cost_attribution_daily(). The latest snapshot day is the cost of
# one end-to-end run. The three rollups mirror the ad-hoc cost-attribution
# outputs (cost_attribution/query.py): total, by_use_case, by_use_case_x_sku.


def measured_total(snapshot: pd.DataFrame) -> float:
    """Total MEASURED cost (USD) of one run — all rows of the snapshot day."""
    if snapshot.empty:
        return 0.0
    return float(snapshot["cost_usd"].sum())


def measured_total_dbu(snapshot: pd.DataFrame) -> float:
    """Total MEASURED DBU quantity across all rows of the snapshot day."""
    if snapshot.empty:
        return 0.0
    return float(snapshot["dbu_quantity"].sum())


def measured_by_use_case(snapshot: pd.DataFrame) -> pd.DataFrame:
    """MEASURED per-run cost + DBU rolled up per ``use_case`` (desc by cost)."""
    cols = ["use_case", "cost_usd", "dbu_quantity"]
    if snapshot.empty:
        return pd.DataFrame(columns=cols)
    out = (
        snapshot.groupby("use_case", as_index=False)
        .agg(cost_usd=("cost_usd", "sum"), dbu_quantity=("dbu_quantity", "sum"))
        .sort_values("cost_usd", ascending=False)
        .reset_index(drop=True)
    )
    return out[cols]


def measured_by_use_case_x_sku(snapshot: pd.DataFrame) -> pd.DataFrame:
    """MEASURED per-run cost + DBU per ``(use_case, sku_name, usage_unit)``.

    Sorted by use_case then descending cost within the use_case — the
    finest-grained rollup, the SKUs involved in each use case.
    """
    cols = ["use_case", "sku_name", "usage_unit", "cost_usd", "dbu_quantity"]
    if snapshot.empty:
        return pd.DataFrame(columns=cols)
    out = (
        snapshot.groupby(["use_case", "sku_name", "usage_unit"], as_index=False)
        .agg(cost_usd=("cost_usd", "sum"), dbu_quantity=("dbu_quantity", "sum"))
        .sort_values(["use_case", "cost_usd"], ascending=[True, False])
        .reset_index(drop=True)
    )
    return out[cols]


# ── Monthly extrapolation (per-run × runs-per-month) ─────────────────────────


def extrapolate_monthly(per_run_usd: float, runs_per_month: float) -> float:
    """Monthly cost = per-run cost × runs-per-month."""
    return float(per_run_usd) * float(runs_per_month)


def monthly_by_use_case(snapshot: pd.DataFrame, runs_per_month: float) -> pd.DataFrame:
    """Per-use_case breakdown with per-run and extrapolated monthly cost.

    Columns: ``use_case``, ``dbu_quantity`` (per run), ``cost_usd_per_run``,
    ``cost_usd_per_month``.
    """
    base = measured_by_use_case(snapshot).rename(columns={"cost_usd": "cost_usd_per_run"})
    base["cost_usd_per_month"] = base["cost_usd_per_run"] * float(runs_per_month)
    return base[["use_case", "dbu_quantity", "cost_usd_per_run", "cost_usd_per_month"]]


def monthly_by_use_case_x_sku(
    snapshot: pd.DataFrame, runs_per_month: float
) -> pd.DataFrame:
    """Per-(use_case, sku) breakdown with per-run and extrapolated monthly cost.

    Columns: ``use_case``, ``sku_name``, ``usage_unit``, ``dbu_quantity`` (per
    run), ``cost_usd_per_run``, ``cost_usd_per_month``.
    """
    base = measured_by_use_case_x_sku(snapshot).rename(
        columns={"cost_usd": "cost_usd_per_run"}
    )
    base["cost_usd_per_month"] = base["cost_usd_per_run"] * float(runs_per_month)
    return base[
        [
            "use_case",
            "sku_name",
            "usage_unit",
            "dbu_quantity",
            "cost_usd_per_run",
            "cost_usd_per_month",
        ]
    ]

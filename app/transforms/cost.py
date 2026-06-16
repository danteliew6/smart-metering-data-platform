"""Adapter from the ``cost_model`` package (PR #2) into app-friendly frames.

Imports the real cost-model API and reshapes its :class:`CostEstimate` into
tidy DataFrames the cost page renders: the per-layer baseline, the 9 use-case
incremental lines, and the headline grand totals with the 25k→1M extrapolation.
No cost maths lives here — it all comes from ``cost_model.estimate_costs``.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from cost_model import CostEstimate, estimate_costs


@dataclass(frozen=True)
class CostTotals:
    """Headline totals for the cost-page KPI strip."""

    prototype_meters: int
    target_meters: int
    extrapolation_factor: int
    baseline_usd_proto: float
    baseline_usd_target: float
    use_cases_usd_proto: float
    use_cases_usd_target: float
    grand_total_usd_proto: float
    grand_total_usd_target: float


def get_estimate() -> CostEstimate:
    """Run the cost model with contract defaults (25k → 1M meters)."""
    return estimate_costs()


def baseline_frame(est: CostEstimate) -> pd.DataFrame:
    """Per-layer baseline USD/month at both scales."""
    p, t = est.prototype, est.target
    rows = [
        ("Storage", p.storage_usd_per_month, t.storage_usd_per_month),
        ("Ingest (streaming)", p.ingest_usd_per_month, t.ingest_usd_per_month),
        ("Silver (DLT)", p.silver_usd_per_month, t.silver_usd_per_month),
        ("Gold infra (Jobs)", p.gold_usd_per_month, t.gold_usd_per_month),
        ("SQL serving", p.sql_usd_per_month, t.sql_usd_per_month),
    ]
    return pd.DataFrame(rows, columns=["component", "usd_per_month_25k", "usd_per_month_1m"])


def use_case_frame(est: CostEstimate) -> pd.DataFrame:
    """The 9 use-case incremental USD/month lines at both scales."""
    rows = []
    for i, (up, ut) in enumerate(
        zip(est.use_cases_prototype, est.use_cases_target, strict=True), start=1
    ):
        rows.append(
            {
                "n": i,
                "use_case": up.label,
                "incremental_usd_25k": up.incremental_usd_per_month,
                "incremental_usd_1m": ut.incremental_usd_per_month,
            }
        )
    return pd.DataFrame(rows)


def totals(est: CostEstimate) -> CostTotals:
    """Compute the grand totals + extrapolation factor."""
    p, t = est.prototype, est.target
    uc_p = sum(uc.incremental_usd_per_month for uc in est.use_cases_prototype)
    uc_t = sum(uc.incremental_usd_per_month for uc in est.use_cases_target)
    factor = t.meter_count // p.meter_count if p.meter_count else 0
    return CostTotals(
        prototype_meters=p.meter_count,
        target_meters=t.meter_count,
        extrapolation_factor=factor,
        baseline_usd_proto=p.total_usd_per_month,
        baseline_usd_target=t.total_usd_per_month,
        use_cases_usd_proto=uc_p,
        use_cases_usd_target=uc_t,
        grand_total_usd_proto=p.total_usd_per_month + uc_p,
        grand_total_usd_target=t.total_usd_per_month + uc_t,
    )


def volume_frame(est: CostEstimate) -> pd.DataFrame:
    """Row/storage volume metrics for the cost-page context table."""
    p, t = est.prototype, est.target
    rows = [
        ("Meters", p.meter_count, t.meter_count),
        ("Rows / day", p.rows_per_day, t.rows_per_day),
        ("Rows / month", p.rows_per_month, t.rows_per_month),
        (
            "Total storage (GB)",
            round(p.total_storage_gb, 1),
            round(t.total_storage_gb, 1),
        ),
        (
            "Total DBU / day",
            round(p.total_dbu_per_day, 1),
            round(t.total_dbu_per_day, 1),
        ),
    ]
    return pd.DataFrame(rows, columns=["metric", "value_25k", "value_1m"])


# ── Measured cost (gold_cost_attribution_daily snapshot) rollups ─────────────
# These reshape the MEASURED prior-day snapshot the app reads via
# DataBackend.cost_attribution_daily(). They are pure (no SQL / no backend), so
# the cost page and the tests share them. The three rollups mirror the three
# ad-hoc cost-attribution outputs (cost_attribution/query.py): total,
# by_use_case, by_use_case_x_sku.


def measured_total(snapshot: pd.DataFrame) -> float:
    """Total MEASURED cost (USD) across all rows of the snapshot."""
    if snapshot.empty:
        return 0.0
    return float(snapshot["cost_usd"].sum())


def measured_by_use_case(snapshot: pd.DataFrame) -> pd.DataFrame:
    """MEASURED cost + DBU rolled up per ``use_case`` (descending by cost)."""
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
    """MEASURED cost + DBU per ``(use_case, sku_name, usage_unit)``.

    Sorted by use_case then descending cost within the use_case — the
    finest-grained of the three rollups.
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


def measured_vs_modeled(snapshot: pd.DataFrame, est: CostEstimate) -> pd.DataFrame:
    """Join MEASURED per-use_case snapshot cost to the MODELED estimate.

    The snapshot's ``use_case`` tags share the cost_model keys for the four built
    use-cases (``neutral_integrity``, ``transformer_aggregation``,
    ``ev_pv_detection``, ``grid_topology_mapping`` — see
    ``resources/medallion_analytics.yml``), so those rows line up directly. The
    snapshot also carries platform/overhead tags (``_silver_etl``,
    ``realtime_ingestion`` …) that have no modeled per-use-case line; those are
    kept with a NaN ``modeled_usd_per_month`` so the page can show them as
    measured-only. Returns one row per use_case present in EITHER source.

    Columns: ``use_case``, ``label``, ``measured_usd`` (prior-day, from the
    snapshot), ``modeled_usd_per_month`` (the 25k-scale incremental estimate).
    """
    measured = measured_by_use_case(snapshot)[["use_case", "cost_usd"]].rename(
        columns={"cost_usd": "measured_usd"}
    )
    modeled = pd.DataFrame(
        {
            "use_case": [uc.key for uc in est.use_cases_prototype],
            "label": [uc.label for uc in est.use_cases_prototype],
            "modeled_usd_per_month": [
                uc.incremental_usd_per_month for uc in est.use_cases_prototype
            ],
        }
    )
    joined = measured.merge(modeled, on="use_case", how="outer")
    # Measured-only tags (platform overhead) have no modeled label — fall back to
    # the raw use_case key so the row is still legible.
    joined["label"] = joined["label"].fillna(joined["use_case"])
    joined = joined.sort_values("measured_usd", ascending=False, na_position="last")
    return joined[["use_case", "label", "measured_usd", "modeled_usd_per_month"]].reset_index(
        drop=True
    )

"""
estimator.py — Parameterised Databricks run-rate cost model.

Scale model (CONTRACT §2):
  - Prototype scale  : ~25,000 meters (default)
  - Conceptual target: ~1,000,000 meters (linear extrapolation)
  - Interval         : 15 minutes ⇒ 96 reads / meter / day

Medallion layers (CONTRACT §4):
  Bronze → Silver → Gold (use-case-agnostic aggregation layer)

Network-analytics use-cases (CONTRACT §5) — all 9:
  Built: 1-Neutral Integrity, 2-Transformer Aggregation, 3-EV/PV Detection,
         4-Grid Topology Mapping
  Model-only: 5-Outage Detection, 6-Voltage/VAR Optimisation, 7-Energy Theft,
              8-Asset Health, 9-Load Forecasting

The Gold layer in the baseline represents the infrastructure cost of
materialising the Gold schema (Delta writes, compaction, vacuuming) with
NO specific analytics logic included.  All 9 use-cases are then additive
increments on top of this neutral baseline, with no double-counting.

Usage::

    from cost_model.estimator import estimate_costs
    result = estimate_costs()
    print(result)          # human-readable table

    python -m cost_model             # CLI table (recommended)
    python -m cost_model.estimator   # CLI table (also works)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

# ---------------------------------------------------------------------------
# Constants / defaults
# ---------------------------------------------------------------------------

_DAYS_PER_MONTH: int = 30
_READS_PER_METER_PER_DAY: int = 96  # 15-min intervals  (CONTRACT §2)
_BYTES_PER_GB: int = 1_073_741_824  # 2^30

_PROTOTYPE_METERS: int = 25_000
_TARGET_METERS: int = 1_000_000

_PRICING_FILE: Path = Path(__file__).parent / "pricing.yaml"


def _load_pricing() -> dict[str, Any]:
    """Load pricing.yaml from the package directory."""
    with _PRICING_FILE.open() as fh:
        result: dict[str, Any] = yaml.safe_load(fh)
        return result


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class ScaleCost:
    """Cost breakdown for a single meter-count scenario."""

    meter_count: int

    # Volume
    rows_per_day: int = 0
    rows_per_month: int = 0

    # Storage (GB, end-of-retention on-disk)
    bronze_gb: float = 0.0
    silver_gb: float = 0.0
    gold_gb: float = 0.0
    total_storage_gb: float = 0.0

    # DBU per day (per layer)
    ingest_dbu_per_day: float = 0.0
    silver_dbu_per_day: float = 0.0
    gold_dbu_per_day: float = 0.0
    sql_dbu_per_day: float = 0.0
    total_dbu_per_day: float = 0.0

    # USD per month
    storage_usd_per_month: float = 0.0
    ingest_usd_per_month: float = 0.0
    silver_usd_per_month: float = 0.0
    gold_usd_per_month: float = 0.0
    sql_usd_per_month: float = 0.0
    total_usd_per_month: float = 0.0


@dataclass
class UseCaseCost:
    """Incremental cost of enabling one use-case (marginal, on top of baseline)."""

    key: str
    label: str
    incremental_dbu_per_day: float = 0.0
    incremental_storage_gb_per_month: float = 0.0
    incremental_usd_per_month: float = 0.0


@dataclass
class CostEstimate:
    """Full result returned by ``estimate_costs()``."""

    prototype: ScaleCost
    target: ScaleCost
    use_cases_prototype: list[UseCaseCost] = field(default_factory=list)
    use_cases_target: list[UseCaseCost] = field(default_factory=list)

    def __str__(self) -> str:  # noqa: D105
        return _format_table(self)


# ---------------------------------------------------------------------------
# Core maths
# ---------------------------------------------------------------------------


def _rows_per_day(meter_count: int, reads_per_meter_per_day: int) -> int:
    """Total interval rows ingested per day across all meters."""
    return meter_count * reads_per_meter_per_day


def _storage_gb(
    rows_per_day: int,
    retention_days: int,
    bytes_per_row_raw: float,
    compression_ratio: float,
) -> float:
    """
    On-disk storage in GB after compression, for a table with *retention_days*
    of history.

    Formula::

        GB = (rows_per_day × retention_days × bytes_per_row_raw
              × compression_ratio) / 2^30
    """
    raw_bytes = rows_per_day * retention_days * bytes_per_row_raw * compression_ratio
    return raw_bytes / _BYTES_PER_GB


def _dbu_per_day(rows_per_day: int, dbu_per_million_rows: float) -> float:
    """DBUs consumed per day for a given processing rate."""
    return (rows_per_day / 1_000_000) * dbu_per_million_rows


def _usd_per_month(dbu_per_day: float, dbu_rate_usd: float) -> float:
    """Monthly cost for a continuous DBU consumption."""
    return dbu_per_day * _DAYS_PER_MONTH * dbu_rate_usd


# ---------------------------------------------------------------------------
# ScaleCost builder
# ---------------------------------------------------------------------------


def _compute_scale(
    meter_count: int,
    reads_per_meter_per_day: int,
    # Storage params
    bronze_retention_days: int,
    silver_retention_days: int,
    gold_retention_days: int,
    bronze_bytes_per_row_raw: float,
    bronze_compression: float,
    silver_compression: float,
    gold_compression: float,
    # DBU rates
    ingest_dbu_per_million: float,
    silver_dbu_per_million: float,
    gold_dbu_per_million: float,
    sql_dbu_per_million_scanned: float,
    # USD rates
    streaming_jobs_usd: float,
    dlt_advanced_usd: float,
    jobs_general_usd: float,
    sql_serverless_usd: float,
    gb_per_month_usd: float,
) -> ScaleCost:
    sc = ScaleCost(meter_count=meter_count)

    # ── Volume ────────────────────────────────────────────────────────────────
    sc.rows_per_day = _rows_per_day(meter_count, reads_per_meter_per_day)
    sc.rows_per_month = sc.rows_per_day * _DAYS_PER_MONTH

    # ── Storage ───────────────────────────────────────────────────────────────
    # Bronze: raw JSON bytes
    sc.bronze_gb = _storage_gb(
        sc.rows_per_day,
        bronze_retention_days,
        bronze_bytes_per_row_raw,
        bronze_compression,
    )
    # Silver: typed columnar; bytes-per-row derived from raw × silver_compression
    # (Silver row ≈ same row count as Bronze; different byte width after typing)
    sc.silver_gb = _storage_gb(
        sc.rows_per_day,
        silver_retention_days,
        bronze_bytes_per_row_raw,
        silver_compression,
    )
    # Gold: aggregated/smaller — use gold_compression as the combined factor
    sc.gold_gb = _storage_gb(
        sc.rows_per_day,
        gold_retention_days,
        bronze_bytes_per_row_raw,
        gold_compression,
    )
    sc.total_storage_gb = sc.bronze_gb + sc.silver_gb + sc.gold_gb

    # ── DBU per day ───────────────────────────────────────────────────────────
    sc.ingest_dbu_per_day = _dbu_per_day(sc.rows_per_day, ingest_dbu_per_million)
    sc.silver_dbu_per_day = _dbu_per_day(sc.rows_per_day, silver_dbu_per_million)
    sc.gold_dbu_per_day = _dbu_per_day(sc.rows_per_day, gold_dbu_per_million)
    # SQL serving: assume full Silver table scanned daily (dashboards, app)
    sc.sql_dbu_per_day = _dbu_per_day(sc.rows_per_day, sql_dbu_per_million_scanned)
    sc.total_dbu_per_day = (
        sc.ingest_dbu_per_day
        + sc.silver_dbu_per_day
        + sc.gold_dbu_per_day
        + sc.sql_dbu_per_day
    )

    # ── USD per month ─────────────────────────────────────────────────────────
    sc.storage_usd_per_month = sc.total_storage_gb * gb_per_month_usd
    sc.ingest_usd_per_month = _usd_per_month(sc.ingest_dbu_per_day, streaming_jobs_usd)
    sc.silver_usd_per_month = _usd_per_month(sc.silver_dbu_per_day, dlt_advanced_usd)
    sc.gold_usd_per_month = _usd_per_month(sc.gold_dbu_per_day, jobs_general_usd)
    sc.sql_usd_per_month = _usd_per_month(sc.sql_dbu_per_day, sql_serverless_usd)
    sc.total_usd_per_month = (
        sc.storage_usd_per_month
        + sc.ingest_usd_per_month
        + sc.silver_usd_per_month
        + sc.gold_usd_per_month
        + sc.sql_usd_per_month
    )

    return sc


# ---------------------------------------------------------------------------
# Use-case incremental cost builder
# ---------------------------------------------------------------------------


def _compute_use_cases(
    scale: ScaleCost,
    use_case_overheads: dict[str, Any],
    gold_dbu_per_day: float,
    jobs_general_usd: float,
    gb_per_month_usd: float,
    rows_per_million_month: float,
) -> list[UseCaseCost]:
    results: list[UseCaseCost] = []
    for key, cfg in use_case_overheads.items():
        fraction: float = float(cfg["compute_fraction_of_gold"])
        extra_storage_rate: float = float(
            cfg["extra_storage_gb_per_million_rows_per_month"]
        )

        inc_dbu_per_day = gold_dbu_per_day * fraction
        inc_storage_gb = extra_storage_rate * rows_per_million_month

        # Incremental monthly cost
        inc_compute_usd = _usd_per_month(inc_dbu_per_day, jobs_general_usd)
        inc_storage_usd = inc_storage_gb * gb_per_month_usd
        inc_total_usd = inc_compute_usd + inc_storage_usd

        results.append(
            UseCaseCost(
                key=key,
                label=str(cfg["label"]),
                incremental_dbu_per_day=inc_dbu_per_day,
                incremental_storage_gb_per_month=inc_storage_gb,
                incremental_usd_per_month=inc_total_usd,
            )
        )
    return results


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def estimate_costs(
    *,
    prototype_meters: int = _PROTOTYPE_METERS,
    target_meters: int = _TARGET_METERS,
    reads_per_meter_per_day: int = _READS_PER_METER_PER_DAY,
    bronze_retention_days: int = 90,
    silver_retention_days: int = 365,
    gold_retention_days: int = 730,
    pricing_path: Path | None = None,
) -> CostEstimate:
    """
    Compute per-day / per-month rows, storage GB, DBU, and USD at both
    prototype scale (*prototype_meters*) and conceptual target scale
    (*target_meters*), plus incremental costs for all 9 use-cases.

    Parameters
    ----------
    prototype_meters:
        Live-simulation meter count (default 25 000, CONTRACT §2).
    target_meters:
        Extrapolation target meter count (default 1 000 000, CONTRACT §2).
    reads_per_meter_per_day:
        15-minute interval ⇒ 96 reads/meter/day (CONTRACT §2).
    bronze_retention_days:
        How many days of Bronze raw data to retain on disk.
    silver_retention_days:
        Retention for Silver typed data.
    gold_retention_days:
        Retention for Gold aggregated outputs.
    pricing_path:
        Override path to pricing.yaml (default: package-bundled file).

    Returns
    -------
    CostEstimate
        Structured result with ``prototype``, ``target``, and two lists of
        ``UseCaseCost`` objects.  ``str(result)`` produces a formatted table.
    """
    if pricing_path is None:
        p: dict[str, Any] = _load_pricing()
    else:
        raw: dict[str, Any] = yaml.safe_load(pricing_path.read_text())
        p = raw

    storage_cfg = p["storage"]
    dbu_rates = p["dbu_rates"]
    compute_cfg = p["compute"]
    sf = p["storage_factors"]
    uc_overheads = p["use_case_overheads"]

    # Shared params
    kw: dict[str, Any] = dict(
        reads_per_meter_per_day=reads_per_meter_per_day,
        bronze_retention_days=bronze_retention_days,
        silver_retention_days=silver_retention_days,
        gold_retention_days=gold_retention_days,
        bronze_bytes_per_row_raw=float(sf["bronze_bytes_per_row_raw"]),
        bronze_compression=float(sf["bronze_compression_ratio"]),
        silver_compression=float(sf["silver_compression_ratio"]),
        gold_compression=float(sf["gold_compression_ratio"]),
        ingest_dbu_per_million=float(compute_cfg["ingest_dbu_per_million_rows"]),
        silver_dbu_per_million=float(compute_cfg["silver_dbu_per_million_rows"]),
        gold_dbu_per_million=float(compute_cfg["gold_dbu_per_million_rows"]),
        sql_dbu_per_million_scanned=float(
            compute_cfg["sql_dbu_per_million_rows_scanned"]
        ),
        streaming_jobs_usd=float(dbu_rates["streaming_jobs_usd"]),
        dlt_advanced_usd=float(dbu_rates["dlt_advanced_usd"]),
        jobs_general_usd=float(dbu_rates["jobs_general_usd"]),
        sql_serverless_usd=float(dbu_rates["sql_serverless_usd"]),
        gb_per_month_usd=float(storage_cfg["gb_per_month_usd"]),
    )

    proto = _compute_scale(meter_count=prototype_meters, **kw)
    target = _compute_scale(meter_count=target_meters, **kw)

    # Use-case incremental costs at each scale
    proto_uc = _compute_use_cases(
        scale=proto,
        use_case_overheads=uc_overheads,
        gold_dbu_per_day=proto.gold_dbu_per_day,
        jobs_general_usd=float(dbu_rates["jobs_general_usd"]),
        gb_per_month_usd=float(storage_cfg["gb_per_month_usd"]),
        rows_per_million_month=proto.rows_per_month / 1_000_000,
    )
    target_uc = _compute_use_cases(
        scale=target,
        use_case_overheads=uc_overheads,
        gold_dbu_per_day=target.gold_dbu_per_day,
        jobs_general_usd=float(dbu_rates["jobs_general_usd"]),
        gb_per_month_usd=float(storage_cfg["gb_per_month_usd"]),
        rows_per_million_month=target.rows_per_month / 1_000_000,
    )

    return CostEstimate(
        prototype=proto,
        target=target,
        use_cases_prototype=proto_uc,
        use_cases_target=target_uc,
    )


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------


def _fmt(value: float, decimals: int = 2, width: int = 14) -> str:
    """Right-align a float with thousands separator."""
    formatted = f"{value:,.{decimals}f}"
    return formatted.rjust(width)


def _format_table(est: CostEstimate) -> str:
    """Render a clean cost table string from a CostEstimate."""
    p = est.prototype
    t = est.target

    sep = "─" * 90

    lines: list[str] = [
        "",
        "Smart Metering Data Platform — Run-Rate Cost Estimate",
        "(All pricing assumptions externalized in cost_model/pricing.yaml — TUNABLE)",
        sep,
        "",
        "  ┌─ BASELINE PIPELINE (Bronze ▸ Silver ▸ Gold + SQL Serving) ─────────────────┐",
        "",
        f"  {'Metric':<38} {'25k Meters':>14} {'1M Meters':>14}",
        f"  {'──────':<38} {'──────────':>14} {'─────────':>14}",
        f"  {'Rows / day':<38} {_fmt(p.rows_per_day, 0)} {_fmt(t.rows_per_day, 0)}",
        f"  {'Rows / month':<38} {_fmt(p.rows_per_month, 0)} {_fmt(t.rows_per_month, 0)}",
        "",
        f"  {'Bronze storage (GB, on-disk)':<38} {_fmt(p.bronze_gb)} {_fmt(t.bronze_gb)}",
        f"  {'Silver storage (GB, on-disk)':<38} {_fmt(p.silver_gb)} {_fmt(t.silver_gb)}",
        f"  {'Gold storage (GB, on-disk)':<38} {_fmt(p.gold_gb)} {_fmt(t.gold_gb)}",
        f"  {'Total storage (GB)':<38} {_fmt(p.total_storage_gb)} {_fmt(t.total_storage_gb)}",
        "",
        f"  {'Ingest DBU / day (streaming)':<38} {_fmt(p.ingest_dbu_per_day)} {_fmt(t.ingest_dbu_per_day)}",
        f"  {'Silver DBU / day (DLT)':<38} {_fmt(p.silver_dbu_per_day)} {_fmt(t.silver_dbu_per_day)}",
        f"  {'Gold infra DBU / day (Jobs)':<38} {_fmt(p.gold_dbu_per_day)} {_fmt(t.gold_dbu_per_day)}",
        f"  {'SQL serving DBU / day':<38} {_fmt(p.sql_dbu_per_day)} {_fmt(t.sql_dbu_per_day)}",
        f"  {'Total DBU / day':<38} {_fmt(p.total_dbu_per_day)} {_fmt(t.total_dbu_per_day)}",
        "",
        f"  {'Storage USD / month':<38} {_fmt(p.storage_usd_per_month)} {_fmt(t.storage_usd_per_month)}",
        f"  {'Ingest USD / month':<38} {_fmt(p.ingest_usd_per_month)} {_fmt(t.ingest_usd_per_month)}",
        f"  {'Silver (DLT) USD / month':<38} {_fmt(p.silver_usd_per_month)} {_fmt(t.silver_usd_per_month)}",
        f"  {'Gold infra (Jobs) USD / month':<38} {_fmt(p.gold_usd_per_month)} {_fmt(t.gold_usd_per_month)}",
        f"  {'SQL serving USD / month':<38} {_fmt(p.sql_usd_per_month)} {_fmt(t.sql_usd_per_month)}",
        f"  {'TOTAL baseline USD / month':<38} {_fmt(p.total_usd_per_month)} {_fmt(t.total_usd_per_month)}",
        "",
        "  └─────────────────────────────────────────────────────────────────────────────┘",
        "",
        sep,
        "",
        "  ┌─ INCREMENTAL COST PER USE-CASE (marginal, on top of baseline) ─────────────┐",
        "",
        f"  {'#':<3} {'Use-Case':<44} {'Δ USD/mo (25k)':>14} {'Δ USD/mo (1M)':>14}",
        f"  {'─':<3} {'────────':<44} {'──────────────':>14} {'─────────────':>14}",
    ]

    for i, (uc_p, uc_t) in enumerate(
        zip(est.use_cases_prototype, est.use_cases_target, strict=True), start=1
    ):
        label = uc_p.label
        # Truncate long labels for table readability
        if len(label) > 44:
            label = label[:41] + "..."
        lines.append(
            f"  {i:<3} {label:<44} "
            f"{_fmt(uc_p.incremental_usd_per_month)} "
            f"{_fmt(uc_t.incremental_usd_per_month)}"
        )

    total_uc_p = sum(uc.incremental_usd_per_month for uc in est.use_cases_prototype)
    total_uc_t = sum(uc.incremental_usd_per_month for uc in est.use_cases_target)
    grand_p = p.total_usd_per_month + total_uc_p
    grand_t = t.total_usd_per_month + total_uc_t

    scale_factor = t.meter_count // p.meter_count
    lines += [
        f"  {'─':<3} {'────────':<44} {'──────────────':>14} {'─────────────':>14}",
        f"  {'':3} {'All 9 use-cases (incremental total)':<44} "
        f"{_fmt(total_uc_p)} {_fmt(total_uc_t)}",
        "",
        "  └─────────────────────────────────────────────────────────────────────────────┘",
        "",
        sep,
        "",
        f"  {'GRAND TOTAL (baseline + all 9 use-cases)':<38} {_fmt(grand_p)} {_fmt(grand_t)}",
        "",
        f"  Extrapolation factor ({t.meter_count:,} / {p.meter_count:,}):  {scale_factor:,}×",
        "",
        "  * All figures use assumptions in cost_model/pricing.yaml.",
        "  * Update DBU rates and compression ratios to match your Databricks contract.",
        "",
    ]

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------


def _cli() -> None:
    """Print the cost table to stdout.  Invoked via ``python -m cost_model.estimator``."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Smart Metering Data Platform — run-rate cost estimator"
    )
    parser.add_argument(
        "--prototype-meters",
        type=int,
        default=_PROTOTYPE_METERS,
        metavar="N",
        help=f"Prototype (live-sim) meter count (default: {_PROTOTYPE_METERS:,})",
    )
    parser.add_argument(
        "--target-meters",
        type=int,
        default=_TARGET_METERS,
        metavar="N",
        help=f"Extrapolation target meter count (default: {_TARGET_METERS:,})",
    )
    parser.add_argument(
        "--reads-per-day",
        type=int,
        default=_READS_PER_METER_PER_DAY,
        metavar="N",
        help=f"Reads per meter per day (default: {_READS_PER_METER_PER_DAY})",
    )
    parser.add_argument(
        "--bronze-retention",
        type=int,
        default=90,
        metavar="DAYS",
        help="Bronze retention in days (default: 90)",
    )
    parser.add_argument(
        "--silver-retention",
        type=int,
        default=365,
        metavar="DAYS",
        help="Silver retention in days (default: 365)",
    )
    parser.add_argument(
        "--gold-retention",
        type=int,
        default=730,
        metavar="DAYS",
        help="Gold retention in days (default: 730)",
    )
    parser.add_argument(
        "--pricing",
        type=Path,
        default=None,
        metavar="PATH",
        help="Path to a custom pricing.yaml (default: bundled file)",
    )
    args = parser.parse_args()

    result = estimate_costs(
        prototype_meters=args.prototype_meters,
        target_meters=args.target_meters,
        reads_per_meter_per_day=args.reads_per_day,
        bronze_retention_days=args.bronze_retention,
        silver_retention_days=args.silver_retention,
        gold_retention_days=args.gold_retention,
        pricing_path=args.pricing,
    )
    print(result)


# Expose ``target_meters`` / ``prototype_meters`` as module-level constants
# so tests can reference them without importing private names.
PROTOTYPE_METERS: int = _PROTOTYPE_METERS
TARGET_METERS: int = _TARGET_METERS
READS_PER_METER_PER_DAY: int = _READS_PER_METER_PER_DAY

if __name__ == "__main__":
    # Supports ``python -m cost_model.estimator`` directly.
    # ``python -m cost_model`` routes through cost_model/__main__.py instead,
    # but both entry-points call the same _cli() function.
    _cli()

"""Gold job: gold_neutral_integrity (CONTRACT.md §5 use-case 1).

Thin wrapper: pull silver_interval into pandas and run the per-meter V~I
regression detector from :mod:`analytics.core.neutral_integrity`. Per-meter
work is embarrassingly parallel, but the detector reduces each meter to a
single diagnostics row so the Gold output is small; we pull the needed columns
into the driver and run the core once. For very large fleets, swap the
``toPandas`` for an ``applyInPandas`` grouped by ``meter_id`` -- the core
function is already per-meter and unchanged.
"""

from __future__ import annotations

import argparse

from analytics.core.neutral_integrity import (
    DEFAULT_FAULT_THRESHOLD,
    detect_neutral_integrity,
)
from analytics.jobs._common import (
    GOLD_NEUTRAL_INTEGRITY,
    SILVER_INTERVAL,
    get_or_create_spark,
    overwrite_table,
)


def run(
    silver_table: str = SILVER_INTERVAL,
    *,
    threshold: float = DEFAULT_FAULT_THRESHOLD,
) -> None:
    spark = get_or_create_spark("gold_neutral_integrity")
    pdf = spark.table(silver_table).select("meter_id", "voltage_v_avg", "current_a_avg").toPandas()
    gold = detect_neutral_integrity(pdf, threshold=threshold)
    overwrite_table(spark.createDataFrame(gold), GOLD_NEUTRAL_INTEGRITY)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--silver-table", default=SILVER_INTERVAL)
    parser.add_argument("--threshold", type=float, default=DEFAULT_FAULT_THRESHOLD)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run(silver_table=args.silver_table, threshold=args.threshold)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

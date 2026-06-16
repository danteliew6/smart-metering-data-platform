"""Gold job: gold_ev_pv_detection (CONTRACT.md §5 use-case 3).

Thin wrapper: pull each meter's signed active-power and export-energy series
into pandas and run :func:`analytics.core.ev_pv.detect_ev_pv`, which classifies
every meter as PV-exporting and/or EV-charging with confidences.
"""

from __future__ import annotations

import argparse

from analytics.core.ev_pv import detect_ev_pv
from analytics.jobs._common import (
    GOLD_EV_PV_DETECTION,
    SILVER_INTERVAL,
    get_or_create_spark,
    overwrite_table,
)

_NEEDED_COLUMNS = ("meter_id", "device_type", "active_power_w", "energy_export_wh")


def run(silver_table: str = SILVER_INTERVAL) -> None:
    spark = get_or_create_spark("gold_ev_pv_detection")
    pdf = spark.table(silver_table).select(*_NEEDED_COLUMNS).toPandas()
    gold = detect_ev_pv(pdf)
    overwrite_table(spark.createDataFrame(gold), GOLD_EV_PV_DETECTION)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--silver-table", default=SILVER_INTERVAL)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run(silver_table=args.silver_table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

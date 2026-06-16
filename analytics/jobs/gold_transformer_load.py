"""Gold job: gold_transformer_load (CONTRACT.md §5 use-case 2).

Thin wrapper: pull the per-interval Silver columns needed for the topology
roll-up into pandas and run :func:`analytics.core.transformer.aggregate_transformers`,
which sums load per (transformer_id, event_ts) and flags overload + phase
imbalance. ``current_phase`` is needed for the imbalance computation, so it is
selected through to pandas.
"""

from __future__ import annotations

import argparse

from analytics.core.transformer import (
    DEFAULT_IMBALANCE_THRESHOLD,
    DEFAULT_OVERLOAD_FRACTION,
    aggregate_transformers,
)
from analytics.jobs._common import (
    GOLD_TRANSFORMER_LOAD,
    SILVER_INTERVAL,
    get_or_create_spark,
    overwrite_table,
)

_NEEDED_COLUMNS = (
    "transformer_id",
    "feeder_id",
    "substation_id",
    "region_id",
    "event_ts",
    "meter_id",
    "active_power_w",
    "apparent_power_va",
    "current_phase",
)


def run(
    silver_table: str = SILVER_INTERVAL,
    *,
    overload_fraction: float = DEFAULT_OVERLOAD_FRACTION,
    imbalance_threshold: float = DEFAULT_IMBALANCE_THRESHOLD,
) -> None:
    spark = get_or_create_spark("gold_transformer_load")
    pdf = spark.table(silver_table).select(*_NEEDED_COLUMNS).toPandas()
    gold = aggregate_transformers(
        pdf,
        overload_fraction=overload_fraction,
        imbalance_threshold=imbalance_threshold,
    )
    overwrite_table(spark.createDataFrame(gold), GOLD_TRANSFORMER_LOAD)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--silver-table", default=SILVER_INTERVAL)
    parser.add_argument("--overload-fraction", type=float, default=DEFAULT_OVERLOAD_FRACTION)
    parser.add_argument("--imbalance-threshold", type=float, default=DEFAULT_IMBALANCE_THRESHOLD)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run(
        silver_table=args.silver_table,
        overload_fraction=args.overload_fraction,
        imbalance_threshold=args.imbalance_threshold,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

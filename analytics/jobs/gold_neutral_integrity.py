"""Gold job: gold_neutral_integrity (CONTRACT.md §5 use-case 1).

Distributed per-meter V~I regression over the Silver interval window. The legacy
Gold table has no explicit time-window column, so its semantics are one score per
meter across the full Silver retention window (28 days at 8B-row scale). The job
keeps each meter's bounded 28-day slice on executors via ``applyInPandas`` and
never collects the fleet to the driver.
"""

from __future__ import annotations

import argparse

# Entry-file import-safety: this is a spark_python_task ENTRY file. The job's
# pre-execution validation imports this module before the project wheel
# (analytics.*) is on the path, so any module-top `from analytics...` import
# fails validation (INVALID_RUN_CONFIGURATION). All analytics / pyspark imports
# are therefore done lazily inside the functions that use them (mirroring
# src/ingest_bronze.py); table FQNs are inlined here (mirroring
# analytics.jobs._common, the source of truth).
_SILVER_INTERVAL = "dante_classic_stable_catalog.smart_metering.silver_interval"
_GOLD_NEUTRAL_INTEGRITY = "dante_classic_stable_catalog.smart_metering.gold_neutral_integrity"


def run(
    silver_table: str = _SILVER_INTERVAL,
    *,
    threshold: float | None = None,
) -> None:
    from analytics.core.neutral_integrity import (
        DEFAULT_FAULT_THRESHOLD,
        score_meter,
    )
    from analytics.jobs._common import get_or_create_spark, overwrite_table

    if threshold is None:
        threshold = DEFAULT_FAULT_THRESHOLD
    spark = get_or_create_spark("gold_neutral_integrity")
    silver = spark.table(silver_table).select("meter_id", "voltage_v_avg", "current_a_avg")

    def _score_one(pdf):  # type: ignore[no-untyped-def]
        import pandas as pd
        from dataclasses import asdict

        if pdf.empty:
            return pd.DataFrame(columns=list(_NEUTRAL_SCORE_COLUMNS))
        result = score_meter(
            str(pdf["meter_id"].iloc[0]),
            pdf["voltage_v_avg"],
            pdf["current_a_avg"],
            threshold=threshold,
        )
        return pd.DataFrame([asdict(result)])[list(_NEUTRAL_SCORE_COLUMNS)]

    gold = silver.groupBy("meter_id").applyInPandas(_score_one, schema=_neutral_score_schema())
    overwrite_table(gold, _GOLD_NEUTRAL_INTEGRITY)


def _neutral_score_schema():  # type: ignore[no-untyped-def]
    from pyspark.sql.types import (
        BooleanType,
        DoubleType,
        LongType,
        StringType,
        StructField,
        StructType,
    )

    return StructType(
        [
            StructField("meter_id", StringType()),
            StructField("n_points", LongType()),
            StructField("slope", DoubleType()),
            StructField("intercept", DoubleType()),
            StructField("r_squared", DoubleType()),
            StructField("residual_cv", DoubleType()),
            StructField("fault_score", DoubleType()),
            StructField("is_suspect", BooleanType()),
        ]
    )


_NEUTRAL_SCORE_COLUMNS = (
    "meter_id",
    "n_points",
    "slope",
    "intercept",
    "r_squared",
    "residual_cv",
    "fault_score",
    "is_suspect",
)


def build_arg_parser() -> argparse.ArgumentParser:
    from analytics.core.neutral_integrity import DEFAULT_FAULT_THRESHOLD

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--silver-table", default=_SILVER_INTERVAL)
    parser.add_argument("--threshold", type=float, default=DEFAULT_FAULT_THRESHOLD)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run(silver_table=args.silver_table, threshold=args.threshold)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

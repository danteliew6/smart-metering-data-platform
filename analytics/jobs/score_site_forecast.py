"""Gold job: gold_site_forecast -- distributed 5-minute site-usage forecasting.

Forecasts the next 24h of consumption at 5-MINUTE resolution (288 steps) for
every meter and writes them to the ``gold_site_forecast`` Delta table. This is
the heaviest ML use case, so it is built to SCALE to 1M meters: the per-meter
seasonal forecaster (:mod:`analytics.ml.forecast_site`) runs **distributed** via
``groupBy(meter_id).applyInPandas`` -- each executor task gets ONE meter's
recent history as a small pandas frame and returns its 288-step forecast. The
driver NEVER collects the fleet (no ``toPandas`` / ``collect`` of the meter set),
deliberately learning from the gold_grid_topology driver-OOM: the only driver-side
collect is a single scalar aggregate (the latest ``event_ts``) used as the
forecast anchor.

Output schema (column order is the gold contract):

    meter_id STRING, forecast_ts TIMESTAMP, horizon_step INT,
    predicted_kwh DOUBLE, predicted_w DOUBLE,
    model_version STRING, generated_at TIMESTAMP

``model_version`` and ``generated_at`` are stamped in Spark; everything else is
produced by the pure per-meter forecaster.
"""

from __future__ import annotations

import argparse

# Entry-file import-safety: this notebook-task ENTRY module is imported by the
# job's pre-execution validation before the project wheel (analytics.*) is on the
# path, so any module-top `import pandas` / `from analytics...` import fails
# validation (INVALID_RUN_CONFIGURATION). All pandas / analytics / pyspark imports
# are therefore done lazily inside the functions that use them (mirroring
# analytics.jobs.gold_grid_topology); table FQNs are inlined here (mirroring
# analytics.jobs._common, the source of truth).
_SILVER_INTERVAL = "dante_classic_stable_catalog.smart_metering.silver_interval"
_GOLD_SITE_FORECAST = "dante_classic_stable_catalog.smart_metering.gold_site_forecast"

# Default lookback window (days of history the seasonal profile averages over);
# mirrors analytics.ml.forecast_site.LOOKBACK_DAYS (the source of truth).
_DEFAULT_LOOKBACK_DAYS = 7

# Gold table column order (the app-facing contract): the per-meter forecaster's
# FORECAST_COLUMNS plus the two Spark-stamped metadata columns.
GOLD_OUTPUT_COLUMNS: tuple[str, ...] = (
    "meter_id",
    "forecast_ts",
    "horizon_step",
    "predicted_kwh",
    "predicted_w",
    "model_version",
    "generated_at",
)


def _forecast_spark_schema():  # type: ignore[no-untyped-def]
    """Schema the per-meter ``applyInPandas`` forecaster returns.

    Matches :data:`analytics.ml.forecast_site.FORECAST_COLUMNS` exactly (the
    model_version / generated_at columns are added afterwards in Spark).
    ``applyInPandas`` requires the output schema up front.
    """
    from pyspark.sql.types import (
        DoubleType,
        IntegerType,
        StringType,
        StructField,
        StructType,
        TimestampType,
    )

    return StructType(
        [
            StructField("meter_id", StringType()),
            StructField("forecast_ts", TimestampType()),
            StructField("horizon_step", IntegerType()),
            StructField("predicted_w", DoubleType()),
            StructField("predicted_kwh", DoubleType()),
        ]
    )


def _gold_spark_schema():  # type: ignore[no-untyped-def]
    """Full gold-table schema (:data:`GOLD_OUTPUT_COLUMNS`), used for empty writes."""
    from pyspark.sql.types import (
        DoubleType,
        IntegerType,
        StringType,
        StructField,
        StructType,
        TimestampType,
    )

    return StructType(
        [
            StructField("meter_id", StringType()),
            StructField("forecast_ts", TimestampType()),
            StructField("horizon_step", IntegerType()),
            StructField("predicted_kwh", DoubleType()),
            StructField("predicted_w", DoubleType()),
            StructField("model_version", StringType()),
            StructField("generated_at", TimestampType()),
        ]
    )


def run(
    silver_table: str = _SILVER_INTERVAL,
    *,
    lookback_days: int = _DEFAULT_LOOKBACK_DAYS,
    use_weather: bool = True,
) -> None:
    """Forecast every meter's next 24h at 5-min resolution -> gold_site_forecast.

    The forecast anchor is the latest observed ``event_ts`` (a single scalar
    aggregate, NOT a fleet collect) floored to a 5-minute boundary; history is
    restricted to the last ``lookback_days`` so each per-meter frame stays small.
    """
    import pandas as pd
    from pyspark.sql import functions as F

    from analytics.jobs._common import get_or_create_spark, overwrite_table
    from analytics.ml.forecast_site import MODEL_VERSION, NEEDED_COLUMNS, forecast_meters

    spark = get_or_create_spark("score_site_forecast")
    silver = spark.table(silver_table).select(*NEEDED_COLUMNS)

    # Forecast anchor: latest observed event_ts (scalar agg -- the ONLY driver
    # collect). Floor to a 5-minute boundary so the 288-step horizon lands on the
    # native interval grid. If Silver is empty, write an empty gold table.
    max_row = silver.agg(F.max("event_ts").alias("max_ts")).first()
    max_ts = max_row["max_ts"] if max_row is not None else None
    if max_ts is None:
        empty = spark.createDataFrame([], schema=_gold_spark_schema())
        overwrite_table(empty, _GOLD_SITE_FORECAST)
        return

    anchor = pd.Timestamp(max_ts).floor("5min")
    anchor_iso = anchor.isoformat()
    cutoff = anchor - pd.Timedelta(days=lookback_days)

    history = silver.where(F.col("event_ts") >= F.lit(cutoff.to_pydatetime()))

    def _forecast_one(pdf):  # type: ignore[no-untyped-def]
        # Runs on an executor; one meter per call. Reuse the tested per-meter
        # fan-out helper (a single-group groupby here) so the offline tests and
        # the distributed path share one code path and one output schema.
        return forecast_meters(pdf, anchor_ts=anchor_iso, use_weather=use_weather)

    gold = history.groupBy("meter_id").applyInPandas(_forecast_one, schema=_forecast_spark_schema())
    gold = gold.withColumn("model_version", F.lit(MODEL_VERSION)).withColumn(
        "generated_at", F.current_timestamp()
    )
    gold = gold.select(*GOLD_OUTPUT_COLUMNS)
    overwrite_table(gold, _GOLD_SITE_FORECAST)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--silver-table", default=_SILVER_INTERVAL)
    parser.add_argument("--lookback-days", type=int, default=_DEFAULT_LOOKBACK_DAYS)
    # Weather is a SYNTHETIC optional feature (no real source); on by default.
    parser.add_argument("--no-weather", dest="use_weather", action="store_false")
    parser.set_defaults(use_weather=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run(
        silver_table=args.silver_table,
        lookback_days=args.lookback_days,
        use_weather=args.use_weather,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

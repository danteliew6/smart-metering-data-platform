"""Gold job: gold_transformer_forecast_agg -- transformer-level forecast roll-up.

Daily BATCH job that aggregates the per-meter SITE forecasts
(``gold_site_forecast``, produced by ``analytics.jobs.score_site_forecast``) up to
the TRANSFORMER level, **keeping the native 5-minute / 288-step horizon**. For
every (transformer_id, forecast_ts) it sums the meters' predicted load so the
output is a transformer-grain forecast curve over the next 24h.

Built to SCALE to 1M meters x 288 steps (~288M forecast rows): the aggregation is
**Spark-native** -- ``join`` the forecasts to a small meter->transformer dim, then
``groupBy(transformer_id, forecast_ts, horizon_step).agg(sum ...)``. The driver
NEVER collects the forecast set (no ``toPandas`` / ``collect`` of the fleet),
deliberately learning from the gold_grid_topology driver-OOM. The pure aggregation
contract is mirrored by the Spark-free :func:`aggregate_forecasts` reference
(unit-tested without a SparkSession), exactly as ``silver_stream`` /
``transformer_agg_stream`` keep a Spark-free reference for their merge logic.

Meter->transformer mapping: derived from ``silver_interval``, which carries
``transformer_id`` per ``meter_id`` (the topology keys). We take the DISTINCT
(meter_id, transformer_id) pairs as a dimension table and inner-join the forecasts
to it; meters with no Silver topology row are dropped (cannot be attributed to a
transformer). ``gold_grid_topology`` is an equivalent mapping source, but Silver is
the upstream of record and needs no extra dependency.

Output schema (column order is the gold contract):

    transformer_id STRING, forecast_ts TIMESTAMP, horizon_step INT,
    predicted_w DOUBLE, predicted_kwh DOUBLE, meter_count LONG,
    generated_at TIMESTAMP

``generated_at`` is stamped in Spark; ``meter_count`` is the number of distinct
meters contributing to each transformer's (forecast_ts) bucket.
"""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # import only for type-checkers, never at module runtime
    import pandas as pd

# Entry-file import-safety: this notebook-task ENTRY module is imported by the
# job's pre-execution validation before the project wheel (analytics.*) is on the
# path, so any module-top `import pandas` / `from analytics...` import fails
# validation (INVALID_RUN_CONFIGURATION). All pandas / analytics / pyspark imports
# are therefore done lazily inside the functions that use them (mirroring
# analytics.jobs.score_site_forecast); table FQNs are inlined here (values mirror
# analytics.jobs._common, which stays the source of truth).
_SILVER_INTERVAL = "dante_classic_stable_catalog.smart_metering.silver_interval"
_GOLD_SITE_FORECAST = "dante_classic_stable_catalog.smart_metering.gold_site_forecast"
_GOLD_TRANSFORMER_FORECAST_AGG = (
    "dante_classic_stable_catalog.smart_metering.gold_transformer_forecast_agg"
)

# Aggregation grain. One output row per (transformer_id, forecast_ts, horizon_step).
# forecast_ts <-> horizon_step is 1:1 for a fixed anchor (all meters share the same
# 288-step 5-min grid), so grouping on both is equivalent to grouping on forecast_ts
# alone but carries horizon_step through cleanly -- the 288-step horizon is preserved.
GROUP_KEYS: tuple[str, ...] = ("transformer_id", "forecast_ts", "horizon_step")

# The summed measure columns (predicted transformer load at each step).
SUM_COLUMNS: tuple[str, ...] = ("predicted_w", "predicted_kwh")

# Forecast columns the roll-up reads from gold_site_forecast (the join key + grain
# + the summed measures). model_version / generated_at from the site forecast are
# intentionally NOT carried (this job stamps its own generated_at).
_FORECAST_COLUMNS: tuple[str, ...] = (
    "meter_id",
    "forecast_ts",
    "horizon_step",
    "predicted_w",
    "predicted_kwh",
)

# The aggregation payload (everything except the Spark-stamped generated_at). This
# is exactly what the Spark-free :func:`aggregate_forecasts` reference returns.
AGG_COLUMNS: tuple[str, ...] = (
    "transformer_id",
    "forecast_ts",
    "horizon_step",
    "predicted_w",
    "predicted_kwh",
    "meter_count",
)

# Full gold-table column order (the app-facing contract): the aggregation payload
# plus the Spark-stamped metadata column.
GOLD_OUTPUT_COLUMNS: tuple[str, ...] = (*AGG_COLUMNS, "generated_at")


def aggregate_forecasts(site_forecast: pd.DataFrame, meter_dim: pd.DataFrame) -> pd.DataFrame:
    """Spark-free reference for the transformer-level forecast roll-up.

    Mirrors the Spark aggregation in :func:`run` exactly: inner-join the per-meter
    ``site_forecast`` to the ``meter_dim`` (distinct meter_id -> transformer_id)
    and sum the predicted load per (transformer_id, forecast_ts, horizon_step),
    counting the distinct meters that contributed. Meters absent from ``meter_dim``
    are dropped (no transformer to attribute them to).

    Returns the :data:`AGG_COLUMNS` payload (the ``generated_at`` metadata column
    is stamped in Spark, not here). Lets the per-(transformer, forecast_ts) sum and
    288-step horizon-preservation contract be unit-tested without a SparkSession,
    exactly as ``transformer_agg_stream.aggregate_microbatch`` is.
    """
    import pandas as pd

    if site_forecast.empty:
        return pd.DataFrame(columns=list(AGG_COLUMNS))

    dim = meter_dim[["meter_id", "transformer_id"]].drop_duplicates()
    joined = site_forecast.merge(dim, on="meter_id", how="inner")
    grouped = (
        joined.groupby(list(GROUP_KEYS), as_index=False)
        .agg(
            predicted_w=("predicted_w", "sum"),
            predicted_kwh=("predicted_kwh", "sum"),
            meter_count=("meter_id", "nunique"),
        )
        .sort_values(list(GROUP_KEYS))
        .reset_index(drop=True)
    )
    return grouped[list(AGG_COLUMNS)]


def _gold_spark_schema():  # type: ignore[no-untyped-def]
    """Full gold-table schema (:data:`GOLD_OUTPUT_COLUMNS`), used for empty writes."""
    from pyspark.sql.types import (
        DoubleType,
        IntegerType,
        LongType,
        StringType,
        StructField,
        StructType,
        TimestampType,
    )

    return StructType(
        [
            StructField("transformer_id", StringType()),
            StructField("forecast_ts", TimestampType()),
            StructField("horizon_step", IntegerType()),
            StructField("predicted_w", DoubleType()),
            StructField("predicted_kwh", DoubleType()),
            StructField("meter_count", LongType()),
            StructField("generated_at", TimestampType()),
        ]
    )


def run(
    site_forecast_table: str = _GOLD_SITE_FORECAST,
    silver_table: str = _SILVER_INTERVAL,
) -> None:
    """Roll the per-meter site forecasts up to transformer grain -> gold table.

    Spark-native end to end: reads ``gold_site_forecast``, joins to the distinct
    meter->transformer dim from ``silver_interval``, groups by
    (transformer_id, forecast_ts, horizon_step) and sums the predicted load. The
    full forecast set is NEVER collected to the driver -- the join and aggregation
    run distributed across the cluster. If the forecast table is empty, an empty
    gold table is written so re-runs stay idempotent.
    """
    from pyspark.sql import functions as F

    from analytics.jobs._common import get_or_create_spark, overwrite_table

    spark = get_or_create_spark("transformer_forecast_agg")

    forecasts = spark.table(site_forecast_table).select(*_FORECAST_COLUMNS)

    # Small dimension: one row per meter (its transformer). Much smaller than the
    # 288-rows-per-meter forecast set, so the join is a distributed shuffle join --
    # we deliberately do NOT force a driver-side broadcast of a fleet-scale (1M-row)
    # dim (that is the OOM trap we avoid); AQE can still pick a broadcast if it is
    # actually small enough.
    meter_dim = spark.table(silver_table).select("meter_id", "transformer_id").distinct()

    if forecasts.head(1) == []:
        empty = spark.createDataFrame([], schema=_gold_spark_schema())
        overwrite_table(empty, _GOLD_TRANSFORMER_FORECAST_AGG)
        return

    joined = forecasts.join(meter_dim, on="meter_id", how="inner")
    agg = joined.groupBy(*GROUP_KEYS).agg(
        F.sum("predicted_w").alias("predicted_w"),
        F.sum("predicted_kwh").alias("predicted_kwh"),
        F.countDistinct("meter_id").alias("meter_count"),
    )
    agg = agg.withColumn("generated_at", F.current_timestamp())
    agg = agg.select(*GOLD_OUTPUT_COLUMNS)
    overwrite_table(agg, _GOLD_TRANSFORMER_FORECAST_AGG)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site-forecast-table", default=_GOLD_SITE_FORECAST)
    parser.add_argument("--silver-table", default=_SILVER_INTERVAL)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run(
        site_forecast_table=args.site_forecast_table,
        silver_table=args.silver_table,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

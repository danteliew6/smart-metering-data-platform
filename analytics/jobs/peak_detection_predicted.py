"""Daily PREDICTED Peak Detection: gold_transformer_forecast_agg -> gold_peak_predicted.

Daily BATCH job that analyses the TRANSFORMER forecast aggregate over its next-24h
horizon and, for every transformer, finds the **predicted** peak: the single
forecast step at which ``predicted_w`` is maximal, together with the
``forecast_ts`` / ``horizon_step`` it occurs at and the matching ``predicted_kwh``.
It optionally rolls the predicted peak up to the FEEDER network level.

Input (``gold_transformer_forecast_agg``, produced by the just-merged
``analytics.jobs.transformer_forecast_agg`` job) is the transformer-grain forecast
curve over the next 24h on the native 5-minute / 288-step horizon:

    transformer_id STRING, forecast_ts TIMESTAMP, horizon_step INT,
    predicted_w DOUBLE, predicted_kwh DOUBLE, meter_count LONG,
    generated_at TIMESTAMP

Output (``gold_peak_predicted``, NEW Gold table -- the app-facing contract, column
order is the contract):

    transformer_id STRING, peak_forecast_ts TIMESTAMP, peak_horizon_step INT,
    predicted_peak_w DOUBLE, predicted_peak_kwh DOUBLE, generated_at TIMESTAMP

One row per transformer (its single predicted peak over the horizon). ``generated_at``
is stamped by THIS job in Spark (NOT carried from the upstream forecast's
``generated_at``).

Built to SCALE to 1M transformers x 288 steps: the per-transformer peak is found
with a **Spark window** (``row_number`` over ``partitionBy(transformer_id)`` ordered
by ``predicted_w`` desc, ``horizon_step`` asc), so the reduction runs distributed
across the cluster and the driver NEVER collects the forecast set (no ``toPandas`` /
``collect`` of the fleet) -- deliberately learning from the gold_grid_topology
driver-OOM, exactly as the upstream ``transformer_forecast_agg`` does. The pure
peak-selection contract is mirrored by the Spark-free :func:`compute_transformer_peaks`
reference (unit-tested without a SparkSession), exactly as ``transformer_forecast_agg``
keeps :func:`aggregate_forecasts` and ``peak_detection_actual_stream`` keeps
:func:`compute_transformer_peaks` for their reduction logic.

Optional feeder rollup (``enable_feeder_rollup``, default on): writes a second table
``gold_peak_predicted_feeder`` holding the **coincident** predicted feeder peak --
for each feeder, the forecast step at which the SUM of its transformers' predicted
load is maximal. Unlike the streaming ACTUAL feeder rollup
(``peak_detection_actual_stream``, which is deliberately NON-coincident because a
feeder's transformers for one interval can land in different micro-batches), this
daily batch sees every transformer's full 288-step curve at once, so the coincident
feeder peak (the genuine network-level predicted stress) IS computable: group the
joined forecasts by (feeder, forecast_ts) summing across transformers, then take the
max-sum step per feeder -- all distributed. The transformer->feeder mapping is the
DISTINCT (transformer_id, feeder_id, substation_id, region_id) dim derived from
``silver_interval`` (the same topology source ``transformer_forecast_agg`` uses);
transformers with no Silver topology row are dropped from the rollup.

PySpark / pandas / analytics are imported lazily inside the functions so this
module stays import-safe as a notebook/spark ENTRY file on a node without the
project wheel on ``sys.path`` (mirrors ``transformer_forecast_agg`` /
``peak_detection_actual_stream``); table FQNs are inlined here (values mirror
``analytics.jobs._common``, which stays the source of truth).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # import only for type-checkers, never at module runtime
    import pandas as pd

# Entry-file import-safety: this notebook-task ENTRY module is imported by the
# job's pre-execution validation before the project wheel (analytics.*) is on the
# path, so any module-top `import pandas` / `from analytics...` import fails
# validation (INVALID_RUN_CONFIGURATION). All pandas / analytics / pyspark imports
# are therefore done lazily inside the functions that use them (mirroring
# transformer_forecast_agg.py / peak_detection_actual_stream.py); table FQNs are
# inlined here (values mirror analytics.jobs._common, the source of truth) so the
# dataclass defaults below need no analytics import at class time.
_SILVER_INTERVAL = "dante_classic_stable_catalog.smart_metering.silver_interval"
_GOLD_TRANSFORMER_FORECAST_AGG = (
    "dante_classic_stable_catalog.smart_metering.gold_transformer_forecast_agg"
)
_GOLD_PEAK_PREDICTED = "dante_classic_stable_catalog.smart_metering.gold_peak_predicted"
_GOLD_PEAK_PREDICTED_FEEDER = (
    "dante_classic_stable_catalog.smart_metering.gold_peak_predicted_feeder"
)

# Natural key of a gold_peak_predicted row: one predicted-peak record per transformer
# (its single peak over the next-24h horizon).
PEAK_KEYS: tuple[str, ...] = ("transformer_id",)
# Topology keys carried for the feeder-level rollup -- a feeder belongs to one
# substation/region, so including them in the coincident group key carries them
# through cleanly without an extra join-back.
FEEDER_KEYS: tuple[str, ...] = ("region_id", "substation_id", "feeder_id")

# The forecast measure the peak is taken over: instantaneous predicted power (W) is
# the load/overload view and is the column whose MAX defines the peak step.
PEAK_METRIC = "predicted_w"

# Forecast-aggregate columns the peak finder reads from gold_transformer_forecast_agg
# (the grain keys + the two predicted measures). The upstream generated_at /
# meter_count are intentionally NOT carried -- this job stamps its own generated_at.
_FORECAST_COLUMNS: tuple[str, ...] = (
    "transformer_id",
    "forecast_ts",
    "horizon_step",
    "predicted_w",
    "predicted_kwh",
)

# Topology dim columns (one row per transformer) used only by the feeder rollup.
_DIM_COLUMNS: tuple[str, ...] = ("transformer_id", "feeder_id", "substation_id", "region_id")

# Output schema of gold_peak_predicted (one row per transformer). Column order is
# the gold contract.
PEAK_PREDICTED_COLUMNS: tuple[str, ...] = (
    "transformer_id",
    "peak_forecast_ts",
    "peak_horizon_step",
    "predicted_peak_w",
    "predicted_peak_kwh",
    "generated_at",
)

# Output schema of the optional gold_peak_predicted_feeder rollup (one row per
# feeder): the coincident predicted feeder peak, the step it occurs at, and the
# number of transformers that contributed to that feeder's curve.
PEAK_PREDICTED_FEEDER_COLUMNS: tuple[str, ...] = (
    "feeder_id",
    "substation_id",
    "region_id",
    "peak_forecast_ts",
    "peak_horizon_step",
    "predicted_peak_w",
    "predicted_peak_kwh",
    "transformer_count",
    "generated_at",
)


@dataclass(frozen=True)
class PeakDetectionPredictedConfig:
    forecast_agg_table: str = _GOLD_TRANSFORMER_FORECAST_AGG
    silver_table: str = _SILVER_INTERVAL
    peak_table: str = _GOLD_PEAK_PREDICTED
    feeder_peak_table: str = _GOLD_PEAK_PREDICTED_FEEDER
    # Whether to also build the coincident feeder-level rollup (needs the
    # transformer->feeder dim from silver_interval).
    enable_feeder_rollup: bool = True


def _peak_per_group(
    df: pd.DataFrame,
    *,
    value_col: str,
    group_keys: list[str],
) -> pd.DataFrame:
    """Reduce ``df`` to the single max-``value_col`` row per ``group_keys``.

    Ties on ``value_col`` are broken on the EARLIEST ``horizon_step`` (the first
    forecast step the peak load is reached), mirroring the Spark
    ``row_number`` window in :func:`run` (``orderBy(value desc, horizon_step asc)``).
    Shared by the transformer-level and feeder-level peak builders.
    """
    # Max value per group, earliest horizon_step on ties: sort groups together,
    # value descending puts the peak first, horizon_step ascending breaks ties to
    # the earliest step; keep the first row of each group.
    ordered = df.sort_values(
        [*group_keys, value_col, "horizon_step"],
        ascending=[True] * len(group_keys) + [False, True],
    )
    return ordered.drop_duplicates(subset=group_keys, keep="first").reset_index(drop=True)


def compute_transformer_peaks(
    forecast_agg: pd.DataFrame,
    *,
    now: str | None = None,
) -> pd.DataFrame:
    """Spark-free reference for the per-transformer predicted-peak reduction.

    Mirrors the Spark window in :func:`run` exactly: for each ``transformer_id`` in
    ``forecast_agg`` selects the forecast step with the maximum ``predicted_w``
    (ties broken to the earliest ``horizon_step``) and emits it as the predicted
    peak -- ``predicted_peak_w`` / ``predicted_peak_kwh`` are that step's measures,
    ``peak_forecast_ts`` / ``peak_horizon_step`` locate it on the horizon.

    Returns the :data:`PEAK_PREDICTED_COLUMNS` payload. ``generated_at`` is stamped
    here from ``now`` (the processing-time instant) so the reduction + peak-locating
    contract is unit-testable without a SparkSession, exactly as
    ``transformer_forecast_agg.aggregate_forecasts`` is; in Spark ``run`` stamps it
    with ``current_timestamp()``.
    """
    import pandas as pd

    if forecast_agg.empty:
        return pd.DataFrame(columns=list(PEAK_PREDICTED_COLUMNS))

    peaks = _peak_per_group(forecast_agg, value_col=PEAK_METRIC, group_keys=list(PEAK_KEYS))
    out = pd.DataFrame(
        {
            "transformer_id": peaks["transformer_id"].to_numpy(),
            "peak_forecast_ts": peaks["forecast_ts"].to_numpy(),
            "peak_horizon_step": peaks["horizon_step"].to_numpy(),
            "predicted_peak_w": peaks["predicted_w"].astype(float).to_numpy(),
            "predicted_peak_kwh": peaks["predicted_kwh"].astype(float).to_numpy(),
        }
    )
    out["generated_at"] = now
    return out[list(PEAK_PREDICTED_COLUMNS)].reset_index(drop=True)


def compute_feeder_peaks(
    forecast_agg: pd.DataFrame,
    transformer_dim: pd.DataFrame,
    *,
    now: str | None = None,
) -> pd.DataFrame:
    """Spark-free reference for the COINCIDENT feeder-level predicted-peak rollup.

    Inner-joins the transformer-grain ``forecast_agg`` to the distinct
    ``transformer_dim`` (transformer_id -> feeder/substation/region), sums the
    predicted load across transformers per (feeder, forecast_ts, horizon_step), then
    selects the max-sum step per feeder (ties broken to the earliest
    ``horizon_step``). This is the COINCIDENT predicted feeder peak: the network
    instant at which the feeder's aggregate forecast load is greatest -- computable
    here precisely because the daily batch sees every transformer's full curve at
    once (contrast the non-coincident streaming ACTUAL rollup; see the module
    docstring). Transformers absent from ``transformer_dim`` are dropped.

    Returns the :data:`PEAK_PREDICTED_FEEDER_COLUMNS` payload, including
    ``transformer_count`` (distinct transformers contributing to the feeder curve).
    """
    import pandas as pd

    if forecast_agg.empty or transformer_dim.empty:
        return pd.DataFrame(columns=list(PEAK_PREDICTED_FEEDER_COLUMNS))

    dim = transformer_dim[list(_DIM_COLUMNS)].drop_duplicates()
    joined = forecast_agg.merge(dim, on="transformer_id", how="inner")
    if joined.empty:
        return pd.DataFrame(columns=list(PEAK_PREDICTED_FEEDER_COLUMNS))

    # Coincident feeder curve: sum across transformers at each forecast step.
    curve = joined.groupby([*FEEDER_KEYS, "forecast_ts", "horizon_step"], as_index=False).agg(
        predicted_w=("predicted_w", "sum"),
        predicted_kwh=("predicted_kwh", "sum"),
        transformer_count=("transformer_id", "nunique"),
    )

    peaks = _peak_per_group(curve, value_col=PEAK_METRIC, group_keys=list(FEEDER_KEYS))
    out = pd.DataFrame(
        {
            "feeder_id": peaks["feeder_id"].to_numpy(),
            "substation_id": peaks["substation_id"].to_numpy(),
            "region_id": peaks["region_id"].to_numpy(),
            "peak_forecast_ts": peaks["forecast_ts"].to_numpy(),
            "peak_horizon_step": peaks["horizon_step"].to_numpy(),
            "predicted_peak_w": peaks["predicted_w"].astype(float).to_numpy(),
            "predicted_peak_kwh": peaks["predicted_kwh"].astype(float).to_numpy(),
            "transformer_count": peaks["transformer_count"].to_numpy(),
        }
    )
    out["generated_at"] = now
    return out[list(PEAK_PREDICTED_FEEDER_COLUMNS)].reset_index(drop=True)


def _peak_predicted_spark_schema():  # type: ignore[no-untyped-def]
    """Full gold_peak_predicted schema (:data:`PEAK_PREDICTED_COLUMNS`), for empty writes."""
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
            StructField("transformer_id", StringType()),
            StructField("peak_forecast_ts", TimestampType()),
            StructField("peak_horizon_step", IntegerType()),
            StructField("predicted_peak_w", DoubleType()),
            StructField("predicted_peak_kwh", DoubleType()),
            StructField("generated_at", TimestampType()),
        ]
    )


def _peak_predicted_feeder_spark_schema():  # type: ignore[no-untyped-def]
    """Full gold_peak_predicted_feeder schema (:data:`PEAK_PREDICTED_FEEDER_COLUMNS`)."""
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
            StructField("feeder_id", StringType()),
            StructField("substation_id", StringType()),
            StructField("region_id", StringType()),
            StructField("peak_forecast_ts", TimestampType()),
            StructField("peak_horizon_step", IntegerType()),
            StructField("predicted_peak_w", DoubleType()),
            StructField("predicted_peak_kwh", DoubleType()),
            StructField("transformer_count", LongType()),
            StructField("generated_at", TimestampType()),
        ]
    )


def _transformer_peaks_spark(forecasts):  # type: ignore[no-untyped-def]
    """Per-transformer predicted peak via a Spark window (no driver collect).

    ``row_number`` over ``partitionBy(transformer_id)`` ordered by ``predicted_w``
    descending then ``horizon_step`` ascending picks the max-load step (earliest on
    ties) for each transformer; keeping ``rn == 1`` is the distributed equivalent of
    :func:`compute_transformer_peaks`.
    """
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    w = Window.partitionBy("transformer_id").orderBy(
        F.col(PEAK_METRIC).desc(), F.col("horizon_step").asc()
    )
    ranked = forecasts.withColumn("_rn", F.row_number().over(w)).filter(F.col("_rn") == 1)
    return (
        ranked.withColumn("peak_forecast_ts", F.col("forecast_ts"))
        .withColumn("peak_horizon_step", F.col("horizon_step"))
        .withColumn("predicted_peak_w", F.col("predicted_w"))
        .withColumn("predicted_peak_kwh", F.col("predicted_kwh"))
        .withColumn("generated_at", F.current_timestamp())
        .select(*PEAK_PREDICTED_COLUMNS)
    )


def _feeder_peaks_spark(forecasts, dim):  # type: ignore[no-untyped-def]
    """Coincident feeder predicted peak via Spark groupBy + window (no driver collect).

    Joins the forecasts to the transformer->feeder dim, sums the predicted load per
    (feeder, forecast_ts, horizon_step) across transformers, then ``row_number``
    over ``partitionBy(feeder)`` ordered by the summed load picks the peak step --
    the distributed equivalent of :func:`compute_feeder_peaks`.
    """
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    joined = forecasts.join(dim, on="transformer_id", how="inner")
    curve = joined.groupBy(*FEEDER_KEYS, "forecast_ts", "horizon_step").agg(
        F.sum("predicted_w").alias("predicted_w"),
        F.sum("predicted_kwh").alias("predicted_kwh"),
        F.countDistinct("transformer_id").alias("transformer_count"),
    )
    w = Window.partitionBy(*FEEDER_KEYS).orderBy(
        F.col(PEAK_METRIC).desc(), F.col("horizon_step").asc()
    )
    ranked = curve.withColumn("_rn", F.row_number().over(w)).filter(F.col("_rn") == 1)
    return (
        ranked.withColumn("peak_forecast_ts", F.col("forecast_ts"))
        .withColumn("peak_horizon_step", F.col("horizon_step"))
        .withColumn("predicted_peak_w", F.col("predicted_w"))
        .withColumn("predicted_peak_kwh", F.col("predicted_kwh"))
        .withColumn("generated_at", F.current_timestamp())
        .select(*PEAK_PREDICTED_FEEDER_COLUMNS)
    )


def run(config: PeakDetectionPredictedConfig) -> None:
    """Find each transformer's predicted peak over the next-24h horizon -> gold table.

    Spark-native end to end: reads ``gold_transformer_forecast_agg`` and reduces it
    per transformer with a window (max ``predicted_w`` step), writing
    ``gold_peak_predicted``. When ``enable_feeder_rollup`` is set, also joins the
    distinct transformer->feeder dim from ``silver_interval`` and writes the
    coincident ``gold_peak_predicted_feeder`` rollup. The full forecast set is NEVER
    collected to the driver -- the window and aggregation run distributed. If the
    forecast table is empty, empty gold tables are written so re-runs stay idempotent.
    """
    from analytics.jobs._common import get_or_create_spark, overwrite_table

    spark = get_or_create_spark("peak_detection_predicted")

    forecasts = spark.table(config.forecast_agg_table).select(*_FORECAST_COLUMNS)

    if forecasts.head(1) == []:
        empty = spark.createDataFrame([], schema=_peak_predicted_spark_schema())
        overwrite_table(empty, config.peak_table)
        if config.enable_feeder_rollup:
            empty_feeder = spark.createDataFrame([], schema=_peak_predicted_feeder_spark_schema())
            overwrite_table(empty_feeder, config.feeder_peak_table)
        return

    overwrite_table(_transformer_peaks_spark(forecasts), config.peak_table)

    if config.enable_feeder_rollup:
        # Small dimension: one row per transformer (its feeder/substation/region).
        # Distributed shuffle join -- we deliberately do NOT force a driver-side
        # broadcast of a fleet-scale dim (the OOM trap); AQE may still broadcast if
        # it is actually small enough.
        dim = spark.table(config.silver_table).select(*_DIM_COLUMNS).distinct()
        overwrite_table(_feeder_peaks_spark(forecasts, dim), config.feeder_peak_table)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecast-agg-table", default=_GOLD_TRANSFORMER_FORECAST_AGG)
    parser.add_argument("--silver-table", default=_SILVER_INTERVAL)
    parser.add_argument("--peak-table", default=_GOLD_PEAK_PREDICTED)
    parser.add_argument("--feeder-peak-table", default=_GOLD_PEAK_PREDICTED_FEEDER)
    parser.add_argument(
        "--feeder-rollup",
        default="true",
        choices=["true", "false"],
        help="build the optional coincident gold_peak_predicted_feeder rollup",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run(
        PeakDetectionPredictedConfig(
            forecast_agg_table=args.forecast_agg_table,
            silver_table=args.silver_table,
            peak_table=args.peak_table,
            feeder_peak_table=args.feeder_peak_table,
            enable_feeder_rollup=(args.feeder_rollup == "true"),
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

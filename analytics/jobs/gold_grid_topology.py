"""Gold job: gold_grid_topology (CONTRACT.md §5 use-case 4, the deep-dive).

Run the voltage-correlation clusterer from :mod:`analytics.core.topology` per
feeder. Transformer membership only needs to be resolved among meters on the
same feeder, and the pairwise correlation is O(n^2), so partitioning by feeder
keeps each correlation matrix small and the whole job tractable at fleet scale.

Two scale corrections make that actually hold at 1M meters:

1. **Globally-unique feeder key.** ``feeder_id`` alone is NOT globally unique:
   the generator labels feeders ``FDR-000..FDR-005`` and reuses those labels
   under every substation, so the live fleet has only ~6 distinct ``feeder_id``
   values across 1M meters. ``groupBy("feeder_id")`` therefore collapses the
   fleet into ~6 giant groups of ~166K meters each -> ~2.8e10 correlation pairs
   per group -> the job never completes. The true feeder is the
   ``(region_id, substation_id, feeder_id)`` chain (~192 distinct feeders), so we
   partition on that composite key instead.

2. **Bounded sub-batches.** Even a true feeder (~5K meters at 1M scale) is too
   big for one O(n^2) matrix, so within each feeder the meters are split into
   sub-batches of at most ``--max-group-meters`` (default 2000) and the
   correlation runs per sub-batch (see
   :func:`analytics.core.topology.map_topology_bounded`). Each matrix is then at
   most ~2000x2000 = ~4M pairs, matching the CONTRACT spec ("groups of 2000
   meters") and keeping every executor task feasible.

Cluster ids are namespaced with the globally-unique feeder key (and the
sub-batch index) so they stay unique across the Gold table. The output schema is
unchanged -- exactly :data:`analytics.core.topology.GOLD_GRID_TOPOLOGY_COLUMNS`.
"""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # import only for type-checkers, never at module runtime
    import pandas as pd

# Entry-file import-safety: this is a spark_python_task ENTRY file. The job's
# pre-execution validation imports this module before the project wheel
# (analytics.*) is on the path, so any module-top `import pandas` / `from
# analytics...` import fails validation (INVALID_RUN_CONFIGURATION). All pandas /
# analytics / pyspark imports are therefore done lazily inside the functions
# that use them (mirroring src/ingest_bronze.py); table FQNs are inlined here
# (mirroring analytics.jobs._common, the source of truth).
_SILVER_INTERVAL = "dante_classic_stable_catalog.smart_metering.silver_interval"
_GOLD_GRID_TOPOLOGY = "dante_classic_stable_catalog.smart_metering.gold_grid_topology"

# Columns that compose the GLOBALLY-UNIQUE feeder key. ``feeder_id`` alone is
# reused across substations (only ~6 distinct values fleet-wide), so the true
# feeder is this whole grid chain (~192 distinct values at 1M meters).
_FEEDER_KEY_COLUMNS = ("region_id", "substation_id", "feeder_id")

_NEEDED_COLUMNS = (
    "meter_id",
    "event_ts",
    "voltage_v_avg",
    "transformer_id",
    "region_id",
    "substation_id",
    "feeder_id",
)


def _feeder_key(values: tuple[object, ...]) -> str:
    """Render a ``(region_id, substation_id, feeder_id)`` tuple as a stable string."""
    return "|".join(str(v) for v in values)


def map_topology_by_feeder(
    silver_pdf: pd.DataFrame,
    *,
    corr_threshold: float | None = None,
    max_group_meters: int | None = None,
) -> pd.DataFrame:
    """Run the bounded clusterer per globally-unique feeder and concatenate.

    Meters are grouped by the composite ``(region_id, substation_id, feeder_id)``
    key (NOT the bare, non-unique ``feeder_id``); within each feeder the meters
    are sub-batched to at most ``max_group_meters`` so every correlation matrix
    stays O(max_group_meters^2). Cluster ids are namespaced with the feeder key
    so they are unique across the Gold table.

    The output columns are exactly :data:`GOLD_GRID_TOPOLOGY_COLUMNS`
    (``feeder_id`` is carried through from the core as the bare value, so the
    written Gold table schema is unchanged). ``corr_threshold`` /
    ``max_group_meters`` default to the core's
    :data:`DEFAULT_CORR_THRESHOLD` / :data:`DEFAULT_MAX_GROUP_METERS`.
    """
    import pandas as pd

    from analytics.core.topology import (
        DEFAULT_CORR_THRESHOLD,
        DEFAULT_MAX_GROUP_METERS,
        GOLD_GRID_TOPOLOGY_COLUMNS,
        map_topology_bounded,
    )

    if corr_threshold is None:
        corr_threshold = DEFAULT_CORR_THRESHOLD
    if max_group_meters is None:
        max_group_meters = DEFAULT_MAX_GROUP_METERS
    cols = list(GOLD_GRID_TOPOLOGY_COLUMNS)
    if silver_pdf.empty:
        return pd.DataFrame(columns=cols)
    parts: list[pd.DataFrame] = []
    for key_values, grp in silver_pdf.groupby(list(_FEEDER_KEY_COLUMNS), sort=True):
        feeder_key = _feeder_key(key_values if isinstance(key_values, tuple) else (key_values,))
        mapped = map_topology_bounded(
            grp, corr_threshold=corr_threshold, max_group_meters=max_group_meters
        )
        mapped["inferred_cluster_id"] = (
            feeder_key + "::" + mapped["inferred_cluster_id"].astype(str)
        )
        parts.append(mapped)
    return pd.concat(parts, ignore_index=True)[cols]


def _gold_topology_spark_schema():  # type: ignore[no-untyped-def]
    """Spark schema for the Gold table, matching :data:`GOLD_GRID_TOPOLOGY_COLUMNS`.

    Pinned explicitly (rather than inferred from a driver-collected pandas frame)
    because ``applyInPandas`` requires the output schema up front. The types
    mirror exactly what ``spark.createDataFrame`` previously inferred from the
    pandas result -- str->string, int64->long (``cluster_size``),
    float64->double (``cluster_purity``), bool->boolean -- so the written table
    schema is byte-for-byte unchanged.
    """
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
            StructField("meter_id", StringType(), True),
            StructField("feeder_id", StringType(), True),
            StructField("declared_transformer_id", StringType(), True),
            StructField("inferred_cluster_id", StringType(), True),
            StructField("cluster_size", LongType(), True),
            StructField("dominant_transformer_id", StringType(), True),
            StructField("cluster_purity", DoubleType(), True),
            StructField("agrees_with_declared", BooleanType(), True),
        ]
    )


def run(
    silver_table: str = _SILVER_INTERVAL,
    *,
    corr_threshold: float | None = None,
    max_group_meters: int | None = None,
) -> None:
    from analytics.core.topology import DEFAULT_CORR_THRESHOLD, DEFAULT_MAX_GROUP_METERS
    from analytics.jobs._common import get_or_create_spark, overwrite_table

    if corr_threshold is None:
        corr_threshold = DEFAULT_CORR_THRESHOLD
    if max_group_meters is None:
        max_group_meters = DEFAULT_MAX_GROUP_METERS

    spark = get_or_create_spark("gold_grid_topology")

    # Distribute the per-feeder clustering across the cluster instead of
    # collecting the whole fleet to the driver. Each (globally-unique) feeder's
    # rows are handed to one executor task as a pandas frame and run through the
    # SAME pure-pandas logic (`map_topology_by_feeder`), so semantics and output
    # schema are identical to the driver-side path -- but the driver never
    # materialises all 1M meters.
    #
    # The grouping key is the composite (region_id, substation_id, feeder_id)
    # chain, NOT the bare feeder_id: feeder_id is reused across substations
    # (~6 distinct values fleet-wide), so grouping on it alone produces ~6 groups
    # of ~166K meters -> ~2.8e10 O(n^2) correlation pairs per group, which never
    # completes. The composite key yields the true ~192 feeders, and the helper
    # then sub-batches each feeder to <= max_group_meters so every correlation
    # matrix is O(max_group_meters^2) and the job finishes at 1M scale.
    def _map_one_feeder(pdf):  # type: ignore[no-untyped-def]
        # Runs on an executor; one globally-unique feeder per call. Re-use the
        # tested fan-out helper (a single-group groupby here) so the cluster-id
        # namespacing, sub-batching, and exact column set come from one code path.
        return map_topology_by_feeder(
            pdf, corr_threshold=corr_threshold, max_group_meters=max_group_meters
        )

    silver = spark.table(silver_table).select(*_NEEDED_COLUMNS)
    gold = silver.groupBy(*_FEEDER_KEY_COLUMNS).applyInPandas(
        _map_one_feeder, schema=_gold_topology_spark_schema()
    )
    overwrite_table(gold, _GOLD_GRID_TOPOLOGY)


def build_arg_parser() -> argparse.ArgumentParser:
    from analytics.core.topology import DEFAULT_CORR_THRESHOLD, DEFAULT_MAX_GROUP_METERS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--silver-table", default=_SILVER_INTERVAL)
    parser.add_argument("--corr-threshold", type=float, default=DEFAULT_CORR_THRESHOLD)
    parser.add_argument(
        "--max-group-meters",
        type=int,
        default=DEFAULT_MAX_GROUP_METERS,
        help=(
            "Cap on meters per voltage-correlation matrix; feeders larger than "
            "this are sub-batched so each matrix stays O(max_group_meters^2)."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run(
        silver_table=args.silver_table,
        corr_threshold=args.corr_threshold,
        max_group_meters=args.max_group_meters,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

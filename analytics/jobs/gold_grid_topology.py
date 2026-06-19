"""Gold job: gold_grid_topology (CONTRACT.md §5 use-case 4, the deep-dive).

Thin wrapper: run the voltage-correlation clusterer from
:mod:`analytics.core.topology` **per feeder**. Transformer membership only needs
to be resolved among meters on the same feeder, and the pairwise correlation is
O(n^2), so partitioning by ``feeder_id`` keeps each correlation matrix small and
the whole job tractable at fleet scale (the alternative -- one global matrix
over all meters -- is both unnecessary and quadratically expensive).

The per-feeder runs use a feeder-local cluster id; we namespace it with the
feeder so cluster ids are unique across the Gold table.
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

_NEEDED_COLUMNS = ("meter_id", "event_ts", "voltage_v_avg", "transformer_id", "feeder_id")


def map_topology_by_feeder(
    silver_pdf: pd.DataFrame,
    *,
    corr_threshold: float | None = None,
) -> pd.DataFrame:
    """Run :func:`map_topology` independently per feeder and concatenate.

    Cluster ids are made globally unique by prefixing the feeder id. The output
    columns are exactly :data:`GOLD_GRID_TOPOLOGY_COLUMNS` (``feeder_id`` is one
    of them, carried through from the core), so the written Gold table matches
    the documented schema. ``corr_threshold`` defaults to
    ``analytics.core.topology.DEFAULT_CORR_THRESHOLD`` when not supplied.
    """
    import pandas as pd

    from analytics.core.topology import (
        DEFAULT_CORR_THRESHOLD,
        GOLD_GRID_TOPOLOGY_COLUMNS,
        map_topology,
    )

    if corr_threshold is None:
        corr_threshold = DEFAULT_CORR_THRESHOLD
    cols = list(GOLD_GRID_TOPOLOGY_COLUMNS)
    if silver_pdf.empty:
        return pd.DataFrame(columns=cols)
    parts: list[pd.DataFrame] = []
    for feeder_id, grp in silver_pdf.groupby("feeder_id", sort=True):
        mapped = map_topology(grp, corr_threshold=corr_threshold)
        mapped["inferred_cluster_id"] = (
            str(feeder_id) + "-" + mapped["inferred_cluster_id"].astype(str)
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
) -> None:
    from analytics.core.topology import DEFAULT_CORR_THRESHOLD
    from analytics.jobs._common import get_or_create_spark, overwrite_table

    if corr_threshold is None:
        corr_threshold = DEFAULT_CORR_THRESHOLD

    spark = get_or_create_spark("gold_grid_topology")

    # Distribute the per-feeder clustering across the cluster instead of
    # collecting the whole fleet to the driver. Each feeder's rows are handed to
    # one executor task as a pandas frame and run through the SAME pure-pandas
    # per-feeder logic (`map_topology_by_feeder`), so semantics and output schema
    # are identical to the old driver-side path -- but the driver never
    # materialises all 1M meters (the previous `.toPandas()` + driver-side
    # pivot/correlation/concat is what exhausted the driver heap at full scale).
    #
    # Partitioning by feeder_id is the algorithm's natural unit: transformer
    # membership is only resolved among meters on the same feeder and the
    # pairwise correlation is O(n^2), so each task's frame stays small/tractable.
    def _map_one_feeder(pdf):  # type: ignore[no-untyped-def]
        # Runs on an executor; one feeder per call. Re-use the tested fan-out
        # helper (a single-group groupby here) so the namespacing of cluster ids
        # and the exact column set are produced by one code path.
        return map_topology_by_feeder(pdf, corr_threshold=corr_threshold)

    silver = spark.table(silver_table).select(*_NEEDED_COLUMNS)
    gold = silver.groupBy("feeder_id").applyInPandas(
        _map_one_feeder, schema=_gold_topology_spark_schema()
    )
    overwrite_table(gold, _GOLD_GRID_TOPOLOGY)


def build_arg_parser() -> argparse.ArgumentParser:
    from analytics.core.topology import DEFAULT_CORR_THRESHOLD

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--silver-table", default=_SILVER_INTERVAL)
    parser.add_argument("--corr-threshold", type=float, default=DEFAULT_CORR_THRESHOLD)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run(silver_table=args.silver_table, corr_threshold=args.corr_threshold)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Gold job: gold_pv_predictions -- batch inference of the PV-only classifier.

The PV half of EV/PV detection, split into its own sized pipeline for
per-use_case cost attribution (use_case ``pv_detection``; see
``resources/pv_detection.yml``). Loads the supervised PV model registered by
:mod:`analytics.ml.train_pv` from the Unity Catalog Model Registry (latest
version), builds the **same** per-meter features used in training
(:mod:`analytics.ml.features`, now defaulting to the 48h / 576-read lookback),
scores every meter, and writes the predictions to the ``gold_pv_predictions``
Delta table.

This is independent of -- and does NOT touch -- the combined EV/PV path
(``gold_ev_pv_predictions``), which keeps emitting EV + PV from its own job.

Output schema (column order is the app-facing contract):

    meter_id STRING, device_type STRING, pred_is_pv BOOLEAN, pv_proba DOUBLE,
    model_version STRING, scored_ts TIMESTAMP

The frame-assembly (:func:`build_predictions`) is pure pandas so it is unit-test
-able offline; the model load, Spark read, and Delta write live in :func:`run`,
which imports mlflow/pyspark lazily. Mirrors
:mod:`analytics.jobs.gold_ev_pv_predictions`.
"""

from __future__ import annotations

import argparse
import datetime as dt
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # import only for type-checkers, never at module runtime
    import pandas as pd

# Entry-file import-safety: this is a notebook_task ENTRY module. The job's
# pre-execution validation imports it before the project wheel (analytics.*) is
# on the path, so any module-top `import pandas` / `from analytics...` import
# fails validation (INVALID_RUN_CONFIGURATION). All pandas / analytics / mlflow /
# pyspark imports are therefore done lazily inside the functions that use them;
# table + model FQNs are inlined here (mirroring analytics.jobs._common and
# analytics.ml.train_pv.REGISTERED_MODEL_NAME, the sources of truth).
_SILVER_INTERVAL = "dante_classic_stable_catalog.smart_metering.silver_interval"
_GOLD_PV_PREDICTIONS = "dante_classic_stable_catalog.smart_metering.gold_pv_predictions"
_REGISTERED_MODEL_NAME = "dante_classic_stable_catalog.smart_metering.pv_classifier"

# App-facing output schema -- order matters.
PREDICTIONS_COLUMNS: tuple[str, ...] = (
    "meter_id",
    "device_type",
    "pred_is_pv",
    "pv_proba",
    "model_version",
    "scored_ts",
)


def build_predictions(
    features: pd.DataFrame,
    preds: pd.DataFrame,
    *,
    model_version: str,
    scored_ts: dt.datetime,
) -> pd.DataFrame:
    """Assemble the ``gold_pv_predictions`` payload from features + preds.

    ``preds`` carries ``pred_is_pv``/``pv_proba`` (the model output, row-aligned
    with ``features``). Returns a frame with exactly :data:`PREDICTIONS_COLUMNS`
    in order. Pure pandas (no Spark/MLflow).
    """
    import pandas as pd

    if features.empty:
        return pd.DataFrame(columns=list(PREDICTIONS_COLUMNS))
    out = pd.DataFrame(
        {
            "meter_id": features["meter_id"].astype(str).to_numpy(),
            "device_type": features["device_type"].astype(str).to_numpy(),
            "pred_is_pv": preds["pred_is_pv"].astype(bool).to_numpy(),
            "pv_proba": preds["pv_proba"].astype(float).to_numpy(),
            "model_version": str(model_version),
            "scored_ts": pd.Timestamp(scored_ts),
        }
    )
    return out[list(PREDICTIONS_COLUMNS)]


def _predictions_spark_schema():  # type: ignore[no-untyped-def]
    """Explicit Spark schema pinning the app-facing column order + types."""
    from pyspark.sql.types import (
        BooleanType,
        DoubleType,
        StringType,
        StructField,
        StructType,
        TimestampType,
    )

    return StructType(
        [
            StructField("meter_id", StringType()),
            StructField("device_type", StringType()),
            StructField("pred_is_pv", BooleanType()),
            StructField("pv_proba", DoubleType()),
            StructField("model_version", StringType()),
            StructField("scored_ts", TimestampType()),
        ]
    )


def _load_latest_model(model_name: str):  # type: ignore[no-untyped-def]
    """Load the latest registered version of the UC model; return (model, version)."""
    import mlflow
    from mlflow.tracking import MlflowClient

    mlflow.set_registry_uri("databricks-uc")
    client = MlflowClient(registry_uri="databricks-uc")
    versions = client.search_model_versions(f"name = '{model_name}'")
    if not versions:
        raise ValueError(f"No registered versions found for model {model_name}.")
    latest = max(versions, key=lambda mv: int(mv.version))
    model = mlflow.pyfunc.load_model(f"models:/{model_name}/{latest.version}")
    return model, str(latest.version)


def run(
    silver_table: str = _SILVER_INTERVAL,
    *,
    model_name: str = _REGISTERED_MODEL_NAME,
) -> None:
    """Load the UC PV model, score Silver, and overwrite gold_pv_predictions."""
    import pandas as pd
    from pyspark.sql.functions import current_timestamp

    from analytics.jobs._common import get_or_create_spark, overwrite_table
    from analytics.ml.features import NEEDED_COLUMNS, build_features, feature_matrix

    spark = get_or_create_spark("gold_pv_predictions")
    model, model_version = _load_latest_model(model_name)

    pdf = spark.table(silver_table).select(*NEEDED_COLUMNS).toPandas()
    # build_features applies the 48h / 576-read lookback per meter by default.
    features = build_features(pdf)
    if features.empty:
        empty = spark.createDataFrame([], schema=_predictions_spark_schema())
        overwrite_table(empty, _GOLD_PV_PREDICTIONS)
        return

    preds = model.predict(feature_matrix(features))
    preds = pd.DataFrame(preds).reset_index(drop=True)

    # scored_ts is stamped authoritatively in Spark (cluster clock), so the pure
    # pandas assembly uses a placeholder that the overwrite below replaces.
    payload = build_predictions(
        features,
        preds,
        model_version=model_version,
        scored_ts=dt.datetime(1970, 1, 1),
    ).drop(columns=["scored_ts"])

    sdf = spark.createDataFrame(payload)
    sdf = sdf.withColumn("scored_ts", current_timestamp())
    sdf = sdf.select(*PREDICTIONS_COLUMNS)
    overwrite_table(sdf, _GOLD_PV_PREDICTIONS)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--silver-table", default=_SILVER_INTERVAL)
    parser.add_argument("--model-name", default=_REGISTERED_MODEL_NAME)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run(silver_table=args.silver_table, model_name=args.model_name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

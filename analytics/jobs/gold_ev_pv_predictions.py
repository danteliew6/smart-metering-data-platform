"""Gold job: gold_ev_pv_predictions -- batch inference of the EV/PV classifier.

Loads the supervised model registered by :mod:`analytics.ml.train_ev_pv` from
the Unity Catalog Model Registry (latest version), builds the **same** per-meter
features used in training (:mod:`analytics.ml.features`), scores every meter, and
writes the predictions to the ``gold_ev_pv_predictions`` Delta table for the app.

Output schema (column order is the app-facing contract):

    meter_id STRING, device_type STRING, pred_is_ev BOOLEAN, pred_is_pv BOOLEAN,
    ev_proba DOUBLE, pv_proba DOUBLE, model_version STRING, scored_ts TIMESTAMP

The frame-assembly (:func:`build_predictions`) is pure pandas so it is unit-test
-able offline; the model load, Spark read, and Delta write live in :func:`run`,
which imports mlflow/pyspark lazily.
"""

from __future__ import annotations

import argparse
import datetime as dt
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # import only for type-checkers, never at module runtime
    import pandas as pd

# Entry-file import-safety: this is a spark_python_task ENTRY file. The job's
# pre-execution validation imports this module before the project wheel
# (analytics.*) is on the path, so any module-top `import pandas` / `from
# analytics...` import fails validation (INVALID_RUN_CONFIGURATION). All pandas /
# analytics / mlflow / pyspark imports are therefore done lazily inside the
# functions that use them (mirroring src/ingest_bronze.py); table + model FQNs
# are inlined here (mirroring analytics.jobs._common and
# analytics.ml.train_ev_pv.REGISTERED_MODEL_NAME, the sources of truth).
_SILVER_INTERVAL = "dante_classic_stable_catalog.smart_metering.silver_interval"
_GOLD_EV_PV_PREDICTIONS = "dante_classic_stable_catalog.smart_metering.gold_ev_pv_predictions"
_REGISTERED_MODEL_NAME = "dante_classic_stable_catalog.smart_metering.ev_pv_classifier"

# App-facing output schema -- order matters (mirrored by the Dash app).
PREDICTIONS_COLUMNS: tuple[str, ...] = (
    "meter_id",
    "device_type",
    "pred_is_ev",
    "pred_is_pv",
    "ev_proba",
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
    """Assemble the ``gold_ev_pv_predictions`` payload from features + preds.

    ``preds`` carries ``pred_is_ev``/``pred_is_pv``/``ev_proba``/``pv_proba``
    (the model output, row-aligned with ``features``). Returns a frame with
    exactly :data:`PREDICTIONS_COLUMNS` in order. Pure pandas (no Spark/MLflow).
    """
    import pandas as pd

    if features.empty:
        return pd.DataFrame(columns=list(PREDICTIONS_COLUMNS))
    out = pd.DataFrame(
        {
            "meter_id": features["meter_id"].astype(str).to_numpy(),
            "device_type": features["device_type"].astype(str).to_numpy(),
            "pred_is_ev": preds["pred_is_ev"].astype(bool).to_numpy(),
            "pred_is_pv": preds["pred_is_pv"].astype(bool).to_numpy(),
            "ev_proba": preds["ev_proba"].astype(float).to_numpy(),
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
            StructField("pred_is_ev", BooleanType()),
            StructField("pred_is_pv", BooleanType()),
            StructField("ev_proba", DoubleType()),
            StructField("pv_proba", DoubleType()),
            StructField("model_version", StringType()),
            StructField("scored_ts", TimestampType()),
        ]
    )


def _predictions_payload_schema():  # type: ignore[no-untyped-def]
    """The applyInPandas output schema: the app-facing schema MINUS ``scored_ts``.

    ``scored_ts`` is stamped authoritatively in Spark (cluster clock) AFTER the
    distributed scoring, so the per-meter UDF emits everything except it. Derived
    from :func:`_predictions_spark_schema` so the two stay in lockstep.
    """
    from pyspark.sql.types import StructType

    full = _predictions_spark_schema()
    return StructType([f for f in full.fields if f.name != "scored_ts"])


def _latest_model_version(model_name: str) -> str:
    """Resolve the latest registered version string (driver-side, no model load).

    Pins ONE version on the driver so every executor scores with the same model
    (and so score always picks up a freshly registered version); the heavy
    ``load_model`` happens lazily per executor in :func:`_cached_model`.
    """
    import mlflow
    from mlflow.tracking import MlflowClient

    mlflow.set_registry_uri("databricks-uc")
    client = MlflowClient(registry_uri="databricks-uc")
    versions = client.search_model_versions(f"name = '{model_name}'")
    if not versions:
        raise ValueError(f"No registered versions found for model {model_name}.")
    return str(max(versions, key=lambda mv: int(mv.version)).version)


# Per-worker model cache: each Python worker process loads the pinned UC model
# AT MOST ONCE (keyed by name+version), NOT once per meter group, so the
# applyInPandas scoring stays cheap across the fleet. Populated lazily inside the
# scoring UDF, which runs in the executor's Python worker process.
_MODEL_CACHE: dict = {}


def _cached_model(model_name: str, version: str):  # type: ignore[no-untyped-def]
    """Return the loaded UC pyfunc model for (name, version), caching per worker."""
    key = (model_name, version)
    model = _MODEL_CACHE.get(key)
    if model is None:
        import mlflow

        mlflow.set_registry_uri("databricks-uc")
        model = mlflow.pyfunc.load_model(f"models:/{model_name}/{version}")
        _MODEL_CACHE[key] = model
    return model


def _score_meter_group(model_name: str, model_version: str):  # type: ignore[no-untyped-def]
    """Build the applyInPandas UDF that features + scores ONE meter -> one row.

    Runs on an executor: builds the meter's feature row (the same 48h/576-read
    window as training), scores it with the per-executor-cached model, and returns
    the app-facing payload (sans ``scored_ts``). No driver-side collect.
    """

    def _score(pdf):  # type: ignore[no-untyped-def]
        import datetime as _dt

        import pandas as pd

        from analytics.ml.features import build_features, feature_matrix

        payload_cols = [c for c in PREDICTIONS_COLUMNS if c != "scored_ts"]
        feats = build_features(pdf)
        if feats.empty:
            return pd.DataFrame(columns=payload_cols)
        model = _cached_model(model_name, model_version)
        preds = pd.DataFrame(model.predict(feature_matrix(feats))).reset_index(drop=True)
        return build_predictions(
            feats,
            preds,
            model_version=model_version,
            scored_ts=_dt.datetime(1970, 1, 1),
        ).drop(columns=["scored_ts"])

    return _score


def run(
    silver_table: str = _SILVER_INTERVAL,
    *,
    model_name: str = _REGISTERED_MODEL_NAME,
) -> None:
    """Score Silver DISTRIBUTED and overwrite gold_ev_pv_predictions.

    (1) Pin the latest registered model version on the driver. (2) Keep EXACTLY
    each meter's most-recent 576 reads via a distributed row_number window
    (preserves per-meter semantics for sparse/stale meters; thins the ~8B-row scan
    to ~576M rows). (3) Group by meter and feature+score each meter's tiny window on
    an executor via applyInPandas (model loaded once per Python worker process),
    writing one row/meter -- the driver never collects the fleet (the old
    silver.select(...).toPandas() blew collectAsArrow > driver.maxResultSize at
    8.064B rows). ``scored_ts`` is stamped in Spark afterwards so the cluster clock
    remains authoritative.
    """
    from pyspark.sql.functions import current_timestamp

    from analytics.jobs._common import get_or_create_spark, overwrite_table
    from analytics.ml.features import NEEDED_COLUMNS, select_recent_reads

    spark = get_or_create_spark("gold_ev_pv_predictions")
    model_version = _latest_model_version(model_name)

    silver = spark.table(silver_table).select(*NEEDED_COLUMNS)
    silver = select_recent_reads(silver)

    scored = silver.groupBy("meter_id").applyInPandas(
        _score_meter_group(model_name, model_version),
        schema=_predictions_payload_schema(),
    )
    scored = scored.withColumn("scored_ts", current_timestamp()).select(*PREDICTIONS_COLUMNS)
    overwrite_table(scored, _GOLD_EV_PV_PREDICTIONS)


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

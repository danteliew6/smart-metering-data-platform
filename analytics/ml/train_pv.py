"""Train + register the supervised **PV-only** classifier.

This is the PV half of EV/PV detection split into its own sized pipeline for
per-use_case cost attribution (use_case ``pv_detection``; see
``resources/pv_detection.yml``). It reuses the *same* feature builder
(:mod:`analytics.ml.features`, now defaulting to the 48h / 576-read lookback)
and the *same* free ground-truth label (``device_type == 'pv_prosumer'``) the
combined EV/PV trainer uses -- only the model is PV-specific:

* ``is_pv`` == (``device_type == 'pv_prosumer'``)

We fit a single binary :class:`~sklearn.ensemble.RandomForestClassifier` for PV
over the shared feature matrix, log params/metrics/model to MLflow, and register
it to the Unity Catalog Model Registry as :data:`REGISTERED_MODEL_NAME` (a
SEPARATE model from the combined ``ev_pv_classifier`` -- the EV path is
untouched). The combined model keeps emitting EV (and PV) on its own job; this
pipeline is the dedicated, independently-attributable PV path.

Layering mirrors :mod:`analytics.ml.train_ev_pv`: the pure-sklearn training
(:func:`train_pv_model`) and the fitted :class:`PvClassifier` take only a pandas
feature frame and import no Spark/MLflow, so they are unit-testable offline. The
Spark read, MLflow logging, the pyfunc wrapper, and UC registration live in
:func:`run` (and :func:`_make_pyfunc_model`), which import those heavy/
cluster-only libs lazily. Shared pure helpers (label derivation, hyper-params,
device-type constants) are imported lazily from :mod:`analytics.ml.train_ev_pv`
so the EV/PV classify logic stays the single source of truth.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # import only for type-checkers, never at module runtime
    import numpy as np
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier

# Entry-file import-safety: this is a notebook_task ENTRY module. The job's
# pre-execution validation imports it before the project wheel (analytics.*) is
# on the path, so any module-top `import pandas`/`import numpy`/`from analytics...`
# import fails validation (INVALID_RUN_CONFIGURATION). All numpy / pandas /
# analytics / sklearn / mlflow / pyspark imports are therefore done lazily inside
# the functions that use them (mirroring analytics.ml.train_ev_pv); table/model
# FQNs are inlined here (mirroring analytics.jobs._common, the source of truth).
_SILVER_INTERVAL = "dante_classic_stable_catalog.smart_metering.silver_interval"

# UC three-level name for the registered PV model. DISTINCT from the combined
# ev_pv_classifier so the two pipelines register independently; pinned by tests.
REGISTERED_MODEL_NAME = "dante_classic_stable_catalog.smart_metering.pv_classifier"

# Output columns produced by the PV model at inference time.
PREDICTION_COLUMNS: tuple[str, ...] = ("pred_is_pv", "pv_proba")


def _proba_true(clf: RandomForestClassifier, x: pd.DataFrame) -> np.ndarray:
    """P(label == True), robust to a model fit on a single class.

    A RandomForest fit on a degenerate target (all-True or all-False) exposes
    only one column in ``predict_proba``; map back through ``classes_`` so we
    always return the probability of the positive (``True``) class. (Same logic
    as :func:`analytics.ml.train_ev_pv._proba_true`, re-declared here so this
    entry module needs no module-top analytics import.)
    """
    import numpy as np

    proba = clf.predict_proba(x)
    classes = list(clf.classes_)
    if True in classes:
        return proba[:, classes.index(True)].astype(float)
    # Only the False class was seen during fit -> P(True) == 0.
    return np.zeros(len(x), dtype=float)


@dataclass
class PvClassifier:
    """A single binary RandomForest (PV) over the shared feature matrix."""

    pv_clf: RandomForestClassifier
    # Defaults to analytics.ml.features.FEATURE_COLUMNS, resolved lazily in
    # __post_init__ so this entry module needs no module-top analytics import.
    feature_columns: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.feature_columns:
            from analytics.ml.features import FEATURE_COLUMNS

            self.feature_columns = FEATURE_COLUMNS

    def predict_frame(self, features: pd.DataFrame) -> pd.DataFrame:
        """Predict the PV label + probability for a feature frame.

        Accepts either a full feature frame (with id columns) or just the model
        inputs; only :data:`~analytics.ml.features.FEATURE_COLUMNS` are used, in
        order.
        """
        import pandas as pd

        from analytics.ml.train_ev_pv import DECISION_THRESHOLD

        x = features[list(self.feature_columns)]
        pv_p = _proba_true(self.pv_clf, x)
        return pd.DataFrame(
            {
                "pred_is_pv": pv_p >= DECISION_THRESHOLD,
                "pv_proba": pv_p,
            }
        )


def train_pv_model(
    features: pd.DataFrame,
    *,
    n_estimators: int | None = None,
    max_depth: int | None = None,
    random_state: int | None = None,
) -> tuple[PvClassifier, dict[str, float]]:
    """Fit the PV classifier and return it with training metrics.

    ``features`` must contain :data:`~analytics.ml.features.FEATURE_COLUMNS` plus
    a ``device_type`` column (the label source). Metrics are training-set
    accuracy/precision/recall for PV -- a smoke-level signal for the demo, not a
    held-out evaluation. Pure sklearn: no Spark/MLflow. Hyper-parameters default
    to the same values as the combined trainer (reused as the single source of
    truth).
    """
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, precision_score, recall_score

    from analytics.ml.features import feature_matrix
    from analytics.ml.train_ev_pv import (
        MAX_DEPTH,
        N_ESTIMATORS,
        RANDOM_STATE,
        labels_from_device_type,
    )

    n_estimators = N_ESTIMATORS if n_estimators is None else n_estimators
    max_depth = MAX_DEPTH if max_depth is None else max_depth
    random_state = RANDOM_STATE if random_state is None else random_state

    x = feature_matrix(features)
    labels = labels_from_device_type(features["device_type"])

    pv_clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        class_weight="balanced",
    )
    pv_clf.fit(x, labels["is_pv"].to_numpy())
    model = PvClassifier(pv_clf=pv_clf)

    preds = model.predict_frame(features)
    y_true = labels["is_pv"].to_numpy()
    y_pred = preds["pred_is_pv"].to_numpy()
    metrics: dict[str, float] = {
        "n_meters": float(len(features)),
        "pv_accuracy": float(accuracy_score(y_true, y_pred)),
        "pv_precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "pv_recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "pv_positives": float(int(np.sum(y_true))),
    }
    return model, metrics


def _make_pyfunc_model(classifier: PvClassifier):  # type: ignore[no-untyped-def]
    """Build a real ``mlflow.pyfunc.PythonModel`` bound to a fitted classifier.

    Done here (not at import time) so ``mlflow`` is only required on the cluster.
    Mirrors :func:`analytics.ml.train_ev_pv._make_pyfunc_model`.
    """
    from mlflow.pyfunc import PythonModel

    class _Wrapped(PythonModel):  # type: ignore[misc]
        def predict(self, context, model_input, params=None):  # type: ignore[no-untyped-def]
            return classifier.predict_frame(model_input)

    return _Wrapped()


def run(
    silver_table: str = _SILVER_INTERVAL,
    *,
    registered_model_name: str = REGISTERED_MODEL_NAME,
) -> str:
    """Read Silver, train the PV model, log to MLflow, and register to UC.

    Returns the registered model version (as a string). Spark/MLflow/Databricks
    are imported lazily so this module imports cleanly off-cluster.
    """
    import mlflow
    from mlflow.models.signature import infer_signature

    from analytics.jobs._common import get_or_create_spark
    from analytics.ml.features import (
        FEATURE_COLUMNS,
        NEEDED_COLUMNS,
        build_features_distributed,
        feature_matrix,
        select_recent_reads,
    )
    from analytics.ml.train_ev_pv import MAX_DEPTH, N_ESTIMATORS, PV_DEVICE_TYPE, RANDOM_STATE

    spark = get_or_create_spark("train_pv")

    # Build features DISTRIBUTED, then collect ONLY the bounded per-meter feature
    # table to fit sklearn -- never the row-scaling Silver frame (the old
    # silver.select(...).toPandas() blew collectAsArrow > driver.maxResultSize at
    # 8.064B rows). (1) keep EXACTLY each meter's most-recent 576 reads via a
    # distributed row_number window (preserves per-meter semantics for sparse/stale
    # meters; thins the ~8B-row scan to ~576M); (2) groupBy('meter_id').applyInPandas
    # builds each meter's tiny window into one feature row on an executor; (3) collect
    # that result.
    #
    # COLLECTED-SIZE PROOF: the feature table is ONE row per meter -- ~1M rows x
    # (15 float64 features = 120 B + 2 short string ids ~= 40 B) ~= 160 MB. Bounded
    # by the meter count (NOT the 8B interval count) and ~200x under the 30 GiB
    # spark.driver.maxResultSize, so collecting it is safe; sklearn needs the full
    # matrix in one process to fit, so this collect is intentional. (See
    # tests/test_evpv_pv_distribution.py::test_collected_feature_table_size_is_bounded.)
    silver = spark.table(silver_table).select(*NEEDED_COLUMNS)
    silver = select_recent_reads(silver)
    features = build_features_distributed(silver).toPandas()
    if features.empty:
        raise ValueError(f"No meters found in {silver_table}; cannot train.")

    classifier, metrics = train_pv_model(features)

    # UC Model Registry: register under the three-level catalog.schema.model name.
    mlflow.set_registry_uri("databricks-uc")

    x_example = feature_matrix(features).head(5)
    signature = infer_signature(x_example, classifier.predict_frame(features.head(5)))

    with mlflow.start_run() as active_run:
        mlflow.log_params(
            {
                "n_estimators": N_ESTIMATORS,
                "max_depth": MAX_DEPTH,
                "random_state": RANDOM_STATE,
                "feature_columns": ",".join(FEATURE_COLUMNS),
                "pv_device_type": PV_DEVICE_TYPE,
            }
        )
        mlflow.log_metrics(metrics)
        info = mlflow.pyfunc.log_model(
            artifact_path="model",
            python_model=_make_pyfunc_model(classifier),
            signature=signature,
            input_example=x_example,
            registered_model_name=registered_model_name,
        )
        run_id = active_run.info.run_id

    version = str(getattr(info, "registered_model_version", "") or "")
    print(f"MLflow run_id={run_id}")
    print(f"Registered model {registered_model_name} version={version}")
    return version


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--silver-table", default=_SILVER_INTERVAL)
    parser.add_argument("--registered-model-name", default=REGISTERED_MODEL_NAME)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run(silver_table=args.silver_table, registered_model_name=args.registered_model_name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

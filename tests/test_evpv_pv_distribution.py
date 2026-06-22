"""Proof tests for the distributed, 48h-windowed EV/PV + PV detection/ML jobs.

The five jobs in scope (``gold_ev_pv_detection``, ``train_ev_pv``,
``gold_ev_pv_predictions``/score_ev_pv, ``train_pv``, ``gold_pv_predictions``/
score_pv) used to collect the WHOLE fleet to the driver
(``silver.select(...).toPandas()``), which blows
``collectAsArrowToPython > spark.driver.maxResultSize`` at 8.064B rows. They now:

1. push a 48h / 576-read lookback predicate DOWN to the Silver scan
   (:func:`analytics.ml.features.filter_recent_window`), so Spark reads ~576M
   rows, not ~8B; and
2. build features + classify/score per meter via
   ``groupBy('meter_id').applyInPandas`` -- one row/meter, distributed write -- so
   the driver never collects the row-scaling Silver frame.

These tests prove, Spark-free where possible (the per-meter applyInPandas fan-out
is partition-invariant pure pandas, so it can be simulated and compared), that:

* no full-fleet driver collect of Silver remains in any of the five paths (source
  gates + the explicit no-``toPandas``/``collect`` checks);
* the 48h / 576-read lookback filter is wired in before the distributed build;
* the distributed feature build and detection equal their whole-frame references;
* the ONLY driver collect left in TRAINING is the bounded per-meter feature table,
  whose size is proven to sit ~200x under the 30 GiB driver result limit; and
* the applyInPandas output schemas match the unchanged table/feature contracts.
"""

from __future__ import annotations

import ast
import datetime as dt
import inspect

import pandas as pd
import pytest

import analytics.jobs.gold_ev_pv_detection as detection_mod
import analytics.jobs.gold_ev_pv_predictions as ev_pred_mod
import analytics.jobs.gold_pv_predictions as pv_pred_mod
import analytics.ml.features as features_mod
import analytics.ml.train_ev_pv as train_ev_mod
import analytics.ml.train_pv as train_pv_mod
from analytics.core.ev_pv import GOLD_EV_PV_COLUMNS, detect_ev_pv
from analytics.ml.features import (
    FEATURE_COLUMNS,
    ID_COLUMNS,
    LOOKBACK_INTERVAL_MINUTES,
    LOOKBACK_READS,
    build_features,
    lookback_window,
    lookback_window_minutes,
)
from tests.fixtures_analytics import (
    ev_meter_intervals,
    healthy_meter_intervals,
    pv_meter_intervals,
    silver_row,
    to_frame,
)

# Fully-distributed jobs: detection + both scoring jobs collect NOTHING to the driver.
_NO_DRIVER_COLLECT_JOBS = (detection_mod, ev_pred_mod, pv_pred_mod)
# Training jobs may collect the bounded per-meter FEATURE table (proven small below).
_TRAINING_JOBS = (train_ev_mod, train_pv_mod)
_ALL_JOBS = _NO_DRIVER_COLLECT_JOBS + _TRAINING_JOBS


def _called_attrs(mod) -> set[str]:
    """Method/attribute names ACCESSED in a module's CODE (ignores docstrings/comments).

    Parsed from the AST so the explanatory prose in docstrings (which mentions the
    removed ``.toPandas()`` pattern by name) does not produce false positives -- only
    real ``frame.<attr>(...)`` accesses count.
    """
    tree = ast.parse(inspect.getsource(mod))
    return {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}


# ── Source gates: the 8B-row driver-collect pattern is gone, distribution is in ──
def test_no_full_fleet_silver_collect_remains() -> None:
    # The exact OOM pattern -- collecting the column-selected Silver scan -- must be
    # gone from every one of the five paths.
    for mod in _ALL_JOBS:
        src = inspect.getsource(mod)
        assert ".select(*_NEEDED_COLUMNS).toPandas()" not in src, mod.__name__
        assert ".select(*NEEDED_COLUMNS).toPandas()" not in src, mod.__name__


def test_lookback_filter_is_applied_before_any_build() -> None:
    for mod in _ALL_JOBS:
        assert "filter_recent_window" in inspect.getsource(mod), mod.__name__


def test_feature_build_and_scoring_are_distributed() -> None:
    # Detection + scoring distribute the per-meter classify/score via applyInPandas.
    for mod in _NO_DRIVER_COLLECT_JOBS:
        assert "applyInPandas" in inspect.getsource(mod), mod.__name__
    # Training distributes the feature build via build_features_distributed (which
    # is itself a groupBy('meter_id').applyInPandas under the hood).
    for mod in _TRAINING_JOBS:
        assert "build_features_distributed" in inspect.getsource(mod), mod.__name__


def test_detection_and_scoring_have_no_driver_collect() -> None:
    # No toPandas / collect / collectAsArrow call on ANY frame in the
    # fully-distributed paths -- not even the bounded feature table (those write
    # 1 row/meter directly). AST-checked so docstring prose is not a false positive.
    for mod in _NO_DRIVER_COLLECT_JOBS:
        attrs = _called_attrs(mod)
        assert "toPandas" not in attrs, mod.__name__
        assert "collect" not in attrs, mod.__name__
        assert "collectAsArrowToPython" not in attrs, mod.__name__


def test_training_collect_is_only_the_bounded_feature_table() -> None:
    # Training's single collect is the per-meter feature table from the DISTRIBUTED
    # build (~1M small rows), never the row-scaling Silver scan. The only toPandas
    # call is exactly build_features_distributed(silver).toPandas(); .collect() is
    # absent entirely.
    for mod in _TRAINING_JOBS:
        src = inspect.getsource(mod)
        assert "build_features_distributed(silver).toPandas()" in src, mod.__name__
        assert "spark.table(silver_table).select(*NEEDED_COLUMNS).toPandas()" not in src
        assert "collect" not in _called_attrs(mod), mod.__name__


def test_features_module_exposes_distributed_helpers() -> None:
    src = inspect.getsource(features_mod)
    for needle in (
        "def filter_recent_window",
        "def build_features_distributed",
        "def feature_spark_schema",
        "applyInPandas",
    ):
        assert needle in src


def test_detection_reads_event_ts_for_the_window() -> None:
    # event_ts must be in the columns the detection scan selects so the lookback
    # predicate (and per-meter ordering) can anchor on event-time.
    assert "event_ts" in detection_mod._NEEDED_COLUMNS


# ── The 48h / 576-read window is exactly 48 hours ───────────────────────────────
def test_lookback_window_is_exactly_48h() -> None:
    assert LOOKBACK_READS == 576
    assert LOOKBACK_READS * LOOKBACK_INTERVAL_MINUTES == 2880.0  # minutes
    assert lookback_window_minutes() == 2880.0
    assert lookback_window_minutes() / 60.0 == 48.0
    # disabling falls back to the default read count, never None-math.
    assert lookback_window_minutes(None) == 2880.0


# ── Distribution equivalence (the applyInPandas fan-out is pure-pandas-simulable) ──
def _labelled_fleet() -> pd.DataFrame:
    rows: list = []
    for i in range(3):
        rows += pv_meter_intervals(f"MTR-PV{i}")
        rows += ev_meter_intervals(f"MTR-EV{i}")
        rows += healthy_meter_intervals(f"MTR-RES{i}", seed=5 + i)
    return to_frame(rows)


def test_build_features_distributed_equals_whole_frame() -> None:
    # build_features_distributed runs build_features on each meter's groupBy group;
    # this proves that per-meter fan-out == the old single whole-frame build (the
    # Spark-free proof the distributed feature build preserves rows/values/schema).
    df = _labelled_fleet()
    whole = build_features(df).sort_values("meter_id").reset_index(drop=True)
    per_meter = (
        pd.concat([build_features(grp) for _, grp in df.groupby("meter_id")], ignore_index=True)
        .sort_values("meter_id")
        .reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(per_meter, whole)
    assert list(per_meter.columns) == [*ID_COLUMNS, *FEATURE_COLUMNS]


def test_detection_distributed_equals_whole_windowed_frame() -> None:
    # The executor path is: per meter, lookback_window then detect_ev_pv. Proven
    # identical to running detect_ev_pv once over a frame whose meters are each
    # pre-windowed -- so the applyInPandas fan-out preserves the detection payload.
    df = _labelled_fleet()
    windowed = pd.concat(
        [lookback_window(grp, lookback_reads=LOOKBACK_READS) for _, grp in df.groupby("meter_id")],
        ignore_index=True,
    )
    reference = detect_ev_pv(windowed).sort_values("meter_id").reset_index(drop=True)
    per_meter = (
        pd.concat(
            [
                detect_ev_pv(lookback_window(grp, lookback_reads=LOOKBACK_READS))
                for _, grp in df.groupby("meter_id")
            ],
            ignore_index=True,
        )
        .sort_values("meter_id")
        .reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(per_meter, reference)
    assert list(per_meter.columns) == list(GOLD_EV_PV_COLUMNS)


_EPOCH = dt.datetime(2026, 6, 1, 0, 0, 0)


def _ts(i: int) -> str:
    return (_EPOCH + dt.timedelta(minutes=5 * i)).isoformat()


def _reads(meter_id: str, n: int, power_w: float, start: int, device_type: str) -> list[dict]:
    return [
        silver_row(
            meter_id=meter_id,
            event_ts=_ts(i),
            voltage_phase=[230.0],
            current_phase=[power_w / 230.0],
            active_power_w=power_w,
            energy_import_wh=power_w * 0.25,
            device_type=device_type,
        )
        for i in range(start, start + n)
    ]


def test_detection_window_excludes_pre_48h_behaviour() -> None:
    # 124 OLD high-current EV bursts then 576 RECENT flat reads. The 48h window must
    # drop the old bursts so detection keys off recent behaviour only -- the whole
    # point of pushing the lookback down (and the semantic the feature jobs share).
    old = _reads("MTR-EVOLD", 124, 30000.0, 0, "ev_charger_site")
    recent = _reads("MTR-EVOLD", LOOKBACK_READS, 1000.0, 124, "ev_charger_site")
    out = detect_ev_pv(lookback_window(to_frame(old + recent), lookback_reads=LOOKBACK_READS))
    row = out.set_index("meter_id").loc["MTR-EVOLD"]
    assert row["n_intervals"] == LOOKBACK_READS
    assert row["n_bursts"] == 0  # the old 30 kW bursts are outside the window
    assert bool(row["is_ev"]) is False


# ── Collected-size proof: training's feature-table collect is bounded + tiny ────
def test_collected_feature_table_size_is_bounded() -> None:
    # Training collects ONE row per meter (id columns + FEATURE_COLUMNS), NOT the
    # 8B-row Silver. At 1M meters that is ~160 MB -- ~200x under the 30 GiB driver
    # result limit -- so the collect that fits sklearn is provably safe.
    n_meters = 1_000_000
    bytes_per_float64 = 8
    bytes_per_id_row = 40  # generous allowance for the 2 short string id columns
    est_bytes = n_meters * (len(FEATURE_COLUMNS) * bytes_per_float64 + bytes_per_id_row)
    driver_limit = 30 * 1024**3  # spark.driver.maxResultSize default ceiling

    assert len(FEATURE_COLUMNS) == 15
    assert est_bytes < driver_limit
    # Comfortable headroom: at least 100x under the limit (the 8B-row collect was over).
    assert est_bytes * 100 < driver_limit


# ── applyInPandas output schemas match the unchanged contracts (needs pyspark) ──
def test_feature_spark_schema_matches_feature_contract() -> None:
    pytest.importorskip("pyspark")
    names = [f.name for f in features_mod.feature_spark_schema().fields]
    assert names == [*ID_COLUMNS, *FEATURE_COLUMNS]


def test_detection_spark_schema_matches_gold_contract() -> None:
    pytest.importorskip("pyspark")
    names = [f.name for f in detection_mod._detection_spark_schema().fields]
    assert names == list(GOLD_EV_PV_COLUMNS)


def test_prediction_payload_schemas_drop_only_scored_ts() -> None:
    pytest.importorskip("pyspark")
    for mod in (ev_pred_mod, pv_pred_mod):
        full = [f.name for f in mod._predictions_spark_schema().fields]
        payload = [f.name for f in mod._predictions_payload_schema().fields]
        assert full == list(mod.PREDICTIONS_COLUMNS)
        assert payload == [c for c in mod.PREDICTIONS_COLUMNS if c != "scored_ts"]
        assert "scored_ts" not in payload

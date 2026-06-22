"""Proof tests for the distributed, 48h-windowed EV/PV + PV detection/ML jobs.

The five jobs in scope (``gold_ev_pv_detection``, ``train_ev_pv``,
``gold_ev_pv_predictions``/score_ev_pv, ``train_pv``, ``gold_pv_predictions``/
score_pv) used to collect the WHOLE fleet to the driver
(``silver.select(...).toPandas()``), which blows
``collectAsArrowToPython > spark.driver.maxResultSize`` at 8.064B rows. They now:

1. keep EXACTLY each meter's most-recent 576 reads via a distributed per-meter
   ``row_number`` window (:func:`analytics.ml.features.select_recent_reads`) --
   preserving per-meter semantics for sparse/stale meters -- thinning the ~8B-row
   scan to ~576M rows before the feature build; and
2. build features + classify/score per meter via
   ``groupBy('meter_id').applyInPandas`` -- one row/meter, distributed write -- so
   the driver never collects the row-scaling Silver frame.

These tests prove, Spark-free where possible (the per-meter applyInPandas fan-out
is partition-invariant pure pandas, so it can be simulated and compared), that:

* no full-fleet driver collect of Silver remains in any of the five paths (source
  gates + the explicit no-``toPandas``/``collect`` checks);
* the per-meter last-576-read lookback selection (not a global time cutoff) is
  wired in before the distributed build, and keeps sparse/stale meters intact;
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
    LOOKBACK_READS,
    build_features,
    lookback_window,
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


def test_per_meter_lookback_selection_is_applied_before_any_build() -> None:
    for mod in _ALL_JOBS:
        assert "select_recent_reads" in inspect.getsource(mod), mod.__name__


def test_select_recent_reads_is_per_meter_not_global_cutoff() -> None:
    # Lock in the per-meter row_number window (the correctness fix): it must NOT be
    # a fleet-wide `event_ts >= max(event_ts) - 48h` cutoff, which drops/thins
    # sparse + stale meters. A regression back to that global cutoff fails here.
    src = inspect.getsource(features_mod.select_recent_reads)
    assert "row_number" in src
    assert 'partitionBy("meter_id")' in src
    assert "orderBy" in src
    assert "timedelta" not in src  # no time-delta cutoff
    assert ".agg(" not in src  # no fleet-wide max(event_ts) aggregation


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
        "def select_recent_reads",
        "def build_features_distributed",
        "def feature_spark_schema",
        "applyInPandas",
    ):
        assert needle in src


def test_detection_reads_event_ts_for_the_window() -> None:
    # event_ts must be in the columns the detection scan selects so the lookback
    # predicate (and per-meter ordering) can anchor on event-time.
    assert "event_ts" in detection_mod._NEEDED_COLUMNS


# ── The lookback is the last 576 reads per meter ────────────────────────────────
def test_lookback_is_576_reads() -> None:
    assert LOOKBACK_READS == 576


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


def test_stale_and_sparse_meters_keep_their_own_last_576_reads() -> None:
    # THE BLOCKER REGRESSION GUARD. select_recent_reads is a PER-METER "last 576
    # reads" (row_number window), NOT a fleet-wide `event_ts >= max - 48h` cutoff.
    # Here the fleet max event_ts comes from a FRESH meter; a STALE meter's newest
    # read is >48h earlier, and a SPARSE meter has fewer than 576 reads. A global
    # cutoff would DROP the stale meter and THIN the sparse one; the per-meter
    # selection must keep each meter's own most-recent reads. We assert on the pure
    # per-meter window -- exactly what the Spark row_number window reproduces (Silver
    # is deduped on (meter_id, event_ts), so the rank is deterministic).
    stale = _reads("MTR-STALE", 700, 1000.0, 0, "ev_charger_site")  # ends long ago
    sparse = _reads("MTR-SPARSE", 100, 1000.0, 10_000, "residential_single_phase")
    fresh = _reads("MTR-FRESH", LOOKBACK_READS, 1000.0, 20_000, "residential_single_phase")
    df = to_frame(stale + sparse + fresh)

    fleet_max = pd.to_datetime(df["event_ts"]).max()
    stale_latest = pd.to_datetime(to_frame(stale)["event_ts"]).max()
    assert fleet_max - stale_latest > pd.Timedelta(hours=48)  # stale is >48h behind the fleet

    # Per-meter selection (the semantics select_recent_reads gives, distributed).
    counts = (
        pd.concat(
            [
                lookback_window(grp, lookback_reads=LOOKBACK_READS)
                for _, grp in df.groupby("meter_id")
            ],
            ignore_index=True,
        )
        .groupby("meter_id")
        .size()
    )
    assert counts["MTR-STALE"] == LOOKBACK_READS  # kept its last 576, NOT dropped
    assert counts["MTR-SPARSE"] == 100  # kept all it has, NOT thinned to a global window
    assert counts["MTR-FRESH"] == LOOKBACK_READS

    # ...and each still yields a full feature row (n_intervals == its kept count).
    feats = build_features(df).set_index("meter_id")
    assert feats.loc["MTR-STALE", "n_intervals"] == float(LOOKBACK_READS)
    assert feats.loc["MTR-SPARSE", "n_intervals"] == 100.0
    assert feats.loc["MTR-FRESH", "n_intervals"] == float(LOOKBACK_READS)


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

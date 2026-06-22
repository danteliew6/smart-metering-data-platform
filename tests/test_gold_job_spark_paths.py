"""Local Spark equivalence tests for distributed Gold job paths."""

from __future__ import annotations

from dataclasses import asdict

import pandas as pd
import pytest

pyspark = pytest.importorskip("pyspark")  # noqa: F841
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from analytics.core.neutral_integrity import detect_neutral_integrity, score_meter
from analytics.core.transformer import GOLD_TRANSFORMER_LOAD_COLUMNS, aggregate_transformers
from tests.fixtures_analytics import (
    faulted_meter_intervals,
    healthy_meter_intervals,
    shared_transformer_intervals,
    to_frame,
)


@pytest.fixture(scope="module")
def spark():  # type: ignore[no-untyped-def]
    session = (
        SparkSession.builder.master("local[2]")
        .appName("gold-job-spark-path-tests")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )
    yield session
    session.stop()


def _patch_job_io(monkeypatch, spark, source_pdf: pd.DataFrame):  # type: ignore[no-untyped-def]
    from analytics.jobs import _common

    captured = {}
    source_sdf = spark.createDataFrame(source_pdf)

    def get_or_create_spark(_app_name: str):  # type: ignore[no-untyped-def]
        return spark

    def table(name: str):  # type: ignore[no-untyped-def]
        assert name == "unit_silver"
        return source_sdf

    def overwrite_table(df, target_table: str) -> None:  # type: ignore[no-untyped-def]
        captured["target_table"] = target_table
        captured["df"] = df

    monkeypatch.setattr(_common, "get_or_create_spark", get_or_create_spark)
    monkeypatch.setattr(_common, "overwrite_table", overwrite_table)
    monkeypatch.setattr(spark, "table", table)
    return captured


def test_gold_transformer_load_spark_job_path_matches_legacy_core(spark, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from analytics.jobs import gold_transformer_load as job

    source_pdf = to_frame(
        shared_transformer_intervals("TX-0001", ["MTR-A1", "MTR-A2"], seed=1)
        + shared_transformer_intervals("TX-0002", ["MTR-B1", "MTR-B2"], seed=44)
    )
    captured = _patch_job_io(monkeypatch, spark, source_pdf)

    job.run(silver_table="unit_silver")
    actual_sdf = captured["df"]

    assert actual_sdf.columns == list(GOLD_TRANSFORMER_LOAD_COLUMNS)
    expected = aggregate_transformers(source_pdf).sort_values(
        ["transformer_id", "event_ts"]
    ).reset_index(drop=True)
    actual = actual_sdf.orderBy("transformer_id", "event_ts").toPandas()
    actual["event_ts"] = pd.to_datetime(actual["event_ts"], utc=True)
    expected["event_ts"] = pd.to_datetime(expected["event_ts"], utc=True)

    pd.testing.assert_frame_equal(actual, expected, check_dtype=False, rtol=1e-9, atol=1e-9)


def test_gold_neutral_integrity_spark_job_path_matches_legacy_core(spark, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from analytics.jobs import gold_neutral_integrity as job

    source_pdf = to_frame(
        healthy_meter_intervals("MTR-A", seed=1) + faulted_meter_intervals("MTR-B", seed=2)
    )
    captured = _patch_job_io(monkeypatch, spark, source_pdf)

    job.run(silver_table="unit_silver")
    actual_sdf = captured["df"]

    expected_columns = list(asdict(score_meter("schema", [], [])).keys())
    assert actual_sdf.columns == expected_columns
    assert actual_sdf.schema.fieldNames() == expected_columns

    expected = detect_neutral_integrity(source_pdf).sort_values("meter_id").reset_index(drop=True)
    actual = actual_sdf.orderBy("meter_id").toPandas()

    pd.testing.assert_frame_equal(actual, expected, check_dtype=False, rtol=1e-9, atol=1e-9)

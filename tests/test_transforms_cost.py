"""Tests for app.transforms.cost — the cost_model adapter (PR #2 integration)."""

from __future__ import annotations

from app.transforms import cost


def test_get_estimate_returns_nine_use_cases() -> None:
    est = cost.get_estimate()
    assert len(est.use_cases_prototype) == 9
    assert len(est.use_cases_target) == 9


def test_use_case_frame_has_all_lines() -> None:
    est = cost.get_estimate()
    uc = cost.use_case_frame(est)
    assert len(uc) == 9
    assert list(uc.columns) == [
        "n",
        "use_case",
        "incremental_usd_25k",
        "incremental_usd_1m",
    ]
    # 1M figures must exceed 25k figures (more meters → more cost).
    assert (uc["incremental_usd_1m"] >= uc["incremental_usd_25k"]).all()


def test_baseline_frame_layers() -> None:
    est = cost.get_estimate()
    base = cost.baseline_frame(est)
    assert set(base["component"]) == {
        "Storage",
        "Ingest (streaming)",
        "Silver (DLT)",
        "Gold infra (Jobs)",
        "SQL serving",
    }


def test_totals_consistency() -> None:
    est = cost.get_estimate()
    totals = cost.totals(est)
    assert totals.prototype_meters == 25_000
    assert totals.target_meters == 1_000_000
    assert totals.extrapolation_factor == 40
    # Grand total = baseline + use-cases at each scale.
    assert (
        abs(
            totals.grand_total_usd_proto
            - (totals.baseline_usd_proto + totals.use_cases_usd_proto)
        )
        < 1e-6
    )
    assert (
        abs(
            totals.grand_total_usd_target
            - (totals.baseline_usd_target + totals.use_cases_usd_target)
        )
        < 1e-6
    )
    # Target scale costs strictly more than prototype.
    assert totals.grand_total_usd_target > totals.grand_total_usd_proto


def test_volume_frame_rows() -> None:
    est = cost.get_estimate()
    vol = cost.volume_frame(est)
    metrics = set(vol["metric"])
    assert "Meters" in metrics
    assert "Rows / day" in metrics

"""Page-helper tests for the live-wired EV/PV + Cost sections.

Exercises the pure figure/block builders the new callbacks call — with mock
data AND with empty frames (the "job hasn't run yet" fallbacks) — so the pages
render without a live warehouse and degrade gracefully.
"""

from __future__ import annotations

import pandas as pd

from app.data import schemas
from app.pages import cost as cost_page
from app.pages import ev_pv as evpv_page
from app.transforms import cost as cm
from tests.conftest_app import make_backend


def test_evpv_kpis_with_and_without_model() -> None:
    b = make_backend()
    rule = b.ev_pv_detection()
    preds = b.ev_pv_predictions()
    # With a model present, KPI strip builds and reports the model version.
    assert evpv_page._kpis(rule, preds, has_model=True) is not None
    # Without a model, it still builds (shows a "—" placeholder card).
    assert evpv_page._kpis(rule, preds.iloc[0:0], has_model=False) is not None


def test_evpv_agreement_block_present_and_absent() -> None:
    b = make_backend()
    rule = b.ev_pv_detection()
    preds = b.ev_pv_predictions()
    # Model present → a DataTable summarising agreement.
    assert evpv_page._agreement_block(rule, preds, has_model=True) is not None
    # Model absent → a graceful message div, no crash.
    assert evpv_page._agreement_block(rule, preds.iloc[0:0], has_model=False) is not None


def test_evpv_agreement_stats_full_scoring() -> None:
    b = make_backend()
    rule = b.ev_pv_detection()
    preds = b.ev_pv_predictions()
    stats, n_total, n_unscored = evpv_page.agreement_stats(rule, preds)
    # Every meter scored → no unscored, total == fleet size.
    assert n_total == len(rule)
    assert n_unscored == 0
    assert list(stats["class"]) == ["EV", "PV"]
    # agree + rule_only + model_only sums to the scored count (== total here).
    for _, row in stats.iterrows():
        assert row["agree"] + row["rule_only"] + row["model_only"] == n_total
        assert row["unscored"] == 0


def test_evpv_agreement_stats_partial_scoring() -> None:
    # Partial scoring run: the model scored only HALF the meters. The LEFT join
    # must surface the rest as unscored rather than silently dropping them.
    b = make_backend()
    rule = b.ev_pv_detection()
    preds = b.ev_pv_predictions()
    half = preds.iloc[: len(preds) // 2]

    stats, n_total, n_unscored = evpv_page.agreement_stats(rule, half)
    assert n_total == len(rule)  # full meter set retained
    assert n_unscored == len(rule) - len(half)  # dropped-by-model meters counted
    # The "unscored" count is reported on every class row for the UI.
    assert (stats["unscored"] == n_unscored).all()
    # Agreement % is over the SCORED subset, so it is not diluted to ~0 by the
    # unscored half — it stays a meaningful figure.
    assert (stats["agreement_pct"] >= 0.0).all()
    # And the per-class counts sum to the scored subset, not the full fleet.
    n_scored = len(half)
    for _, row in stats.iterrows():
        assert row["agree"] + row["rule_only"] + row["model_only"] == n_scored


def test_evpv_agreement_block_renders_with_partial_scoring() -> None:
    b = make_backend()
    rule = b.ev_pv_detection()
    preds = b.ev_pv_predictions().iloc[: len(rule) // 3]
    block = evpv_page._agreement_block(rule, preds, has_model=True)
    # The "N of M meters lack a model score" note is surfaced in the rendered UI.
    assert "lack a model score" in str(block)


def test_evpv_model_scatters_build() -> None:
    b = make_backend()
    preds = b.ev_pv_predictions()
    pv = evpv_page._conf_scatter(preds, "pv_proba", "pv_proba", "pred_is_pv", "#f2cc60", 0.5)
    ev = evpv_page._conf_scatter(preds, "ev_proba", "ev_proba", "pred_is_ev", "#bc8cff", 0.5)
    assert len(pv.data) == 2  # detected / not-detected traces
    assert len(ev.data) == 2
    # Comparison works against the model's pred_is_* columns too.
    assert evpv_page._compare(preds, "pred_is_ev", "pred_is_pv") is not None


def _cost_snapshot() -> pd.DataFrame:
    rows = [
        ("neutral_integrity", "gold", "JOBS_COMPUTE", "DBU", 40.0, 6.0),
        ("ev_pv_detection", "gold", "JOBS_COMPUTE", "DBU", 20.0, 3.0),
        ("ev_pv_detection", "gold", "JOBS_COMPUTE_PHOTON", "DBU", 10.0, 1.5),
    ]
    df = pd.DataFrame(
        [
            {
                "usage_date": pd.Timestamp("2026-06-15"),
                "use_case": uc,
                "layer": layer,
                "sku_name": sku,
                "usage_unit": unit,
                "dbu_quantity": dbu,
                "cost_usd": cost,
                "snapshot_ts": pd.Timestamp("2026-06-15T02:00:00"),
            }
            for uc, layer, sku, unit, dbu, cost in rows
        ]
    )
    for col, dtype in schemas.GOLD_COST_ATTRIBUTION_DAILY.items():
        df[col] = df[col].astype(dtype)
    return df


def test_cost_usecase_fig_with_data() -> None:
    by_uc = cm.monthly_by_use_case(_cost_snapshot(), runs_per_month=30.0)
    fig = cost_page._usecase_fig(by_uc)
    # One horizontal bar trace over the monthly per-use_case figures.
    assert len(fig.data) == 1
    assert len(fig.data[0].x) == by_uc["use_case"].nunique()


def test_cost_usecase_fig_empty_is_annotation() -> None:
    empty = cm.monthly_by_use_case(
        pd.DataFrame(columns=list(schemas.GOLD_COST_ATTRIBUTION_DAILY.keys())), 30.0
    )
    fig = cost_page._usecase_fig(empty)
    # No crash on an empty (no-snapshot) frame — an annotation figure instead.
    assert fig is not None


def test_cost_mock_backend_renders_empty_state() -> None:
    # The offline mock has no measured cost, so the page's data path produces an
    # empty snapshot — the layout/figure builders must handle it gracefully.
    b = make_backend()
    snapshot = b.cost_attribution_daily()
    assert snapshot.empty
    assert cm.measured_total(snapshot) == 0.0
    assert cost_page.layout() is not None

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


def test_evpv_model_scatters_build() -> None:
    b = make_backend()
    preds = b.ev_pv_predictions()
    pv = evpv_page._conf_scatter(preds, "pv_proba", "pv_proba", "pred_is_pv", "#f2cc60", 0.5)
    ev = evpv_page._conf_scatter(preds, "ev_proba", "ev_proba", "pred_is_ev", "#bc8cff", 0.5)
    assert len(pv.data) == 2  # detected / not-detected traces
    assert len(ev.data) == 2
    # Comparison works against the model's pred_is_* columns too.
    assert evpv_page._compare(preds, "pred_is_ev", "pred_is_pv") is not None


def test_cost_measured_vs_modeled_fig_with_data() -> None:
    b = make_backend()
    est = cm.get_estimate()
    vs = cm.measured_vs_modeled(b.cost_attribution_daily(), est)
    fig = cost_page._measured_vs_modeled_fig(vs)
    # Two grouped series (measured + modeled) for the lined-up use-cases.
    assert len(fig.data) == 2


def test_cost_measured_vs_modeled_fig_no_overlap() -> None:
    # A snapshot with only platform-overhead tags has no modeled line to pair
    # with → the fig falls back to an annotation figure, not a crash.
    est = cm.get_estimate()
    empty = pd.DataFrame(columns=list(schemas.GOLD_COST_ATTRIBUTION_DAILY.keys()))
    vs = cm.measured_vs_modeled(empty, est)
    # All measured NaN; the paired (notna modeled but the fig filters those with
    # measured too) still builds an empty-annotation figure safely.
    fig = cost_page._measured_vs_modeled_fig(vs.assign(modeled_usd_per_month=pd.NA))
    assert fig is not None

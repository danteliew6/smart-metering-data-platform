"""Unit tests for analytics.core.power (power-triangle math)."""

from __future__ import annotations

import math

import numpy as np

from analytics.core.power import (
    apparent_from_active_reactive,
    power_factor,
    reactive_from_apparent_active,
    reconcile_triangle,
    signed_net_power_w,
)


def test_apparent_uses_magnitude_for_exporting_meter() -> None:
    # Negative (exporting) active power must still give positive apparent power.
    s = apparent_from_active_reactive(-1000.0, 0.0)
    assert math.isclose(float(s), 1000.0, rel_tol=1e-9)


def test_triangle_identity_holds() -> None:
    active = np.array([968.2, -2000.0, 0.0])
    reactive = np.array([112.4, 300.0, 0.0])
    apparent = apparent_from_active_reactive(active, reactive)
    recovered_q = reactive_from_apparent_active(apparent, active)
    assert np.allclose(recovered_q, reactive, atol=1e-6)


def test_reactive_clamped_nonnegative_under_rounding() -> None:
    # Apparent slightly below |active| (rounding) must clamp Q to 0, not NaN.
    q = reactive_from_apparent_active(999.9, -1000.0)
    assert float(q) == 0.0


def test_power_factor_in_unit_range_and_zero_when_idle() -> None:
    pf = power_factor(np.array([800.0, 0.0]), np.array([1000.0, 0.0]))
    assert math.isclose(float(pf[0]), 0.8, rel_tol=1e-9)
    assert float(pf[1]) == 0.0


def test_signed_net_power_direction() -> None:
    # 242 Wh imported over a 900 s interval => +968 W; export => negative.
    p_import = signed_net_power_w(242.0, 0.0, 900)
    p_export = signed_net_power_w(0.0, 500.0, 900)
    assert float(p_import) > 0
    assert float(p_export) < 0
    assert math.isclose(float(p_import), 242.0 * 3600.0 / 900.0, rel_tol=1e-9)


def test_reconcile_triangle_exporting() -> None:
    tri = reconcile_triangle(-2000.0, reactive_var=300.0)
    assert tri.is_exporting is True
    assert tri.apparent_va > 0
    assert math.isclose(tri.apparent_va, math.hypot(2000.0, 300.0), rel_tol=1e-9)
    assert 0.0 <= tri.power_factor <= 1.0


def test_reconcile_triangle_fills_reactive_from_apparent() -> None:
    tri = reconcile_triangle(800.0, apparent_va=1000.0)
    assert math.isclose(tri.reactive_var, 600.0, rel_tol=1e-9)


def test_reconcile_triangle_defaults_unity_pf_when_no_reactive_info() -> None:
    tri = reconcile_triangle(500.0)
    assert math.isclose(tri.reactive_var, 0.0, abs_tol=1e-9)
    assert math.isclose(tri.apparent_va, 500.0, rel_tol=1e-9)
    assert math.isclose(tri.power_factor, 1.0, rel_tol=1e-9)

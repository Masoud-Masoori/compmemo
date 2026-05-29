"""Tests for the adjustment engine.

Critical invariants for KV's underwriters:
  - Foreclosures should ADD adjustment (their raw price is depressed).
  - Date drift adjustment should go UP for old comps (modern $ are bigger).
  - Bigger subject than comp → adjusted price goes UP.
"""

from __future__ import annotations

from datetime import date

import pytest

from compmemo.adjust import (
    ANNUAL_PRICE_DRIFT,
    CONDITION_STEP_PCT,
    FORECLOSURE_HAIRCUT,
    adjust_one,
)
from compmemo.models import (
    CompMatch,
    FeatureContribution,
    PropertyRecord,
)


def _match(**overrides) -> CompMatch:
    base = dict(
        record_id="COMP-X",
        address="X",
        city="Edmonton",
        postal_code_prefix="T6G",
        property_class="residential",
        lot_area_sqft=5500,
        building_area_sqft=2000,
        year_built=1998,
        condition="good",
        sale_price_cad=500000.0,
        sale_date=date(2024, 6, 1),
        sale_type="arms_length",
    )
    base.update(overrides)
    comp = PropertyRecord(**base)
    contributions = [
        FeatureContribution(feature="geography", weight=1.0, similarity=1.0, rationale="x")
    ]
    return CompMatch(comp=comp, total_score=1.0, contributions=contributions)


def test_date_drift_is_upward_for_old_comp() -> None:
    m = _match(sale_date=date(2024, 6, 1))
    a = adjust_one(m, 2000, "good", asof=date(2025, 12, 1))
    drift = next(adj for adj in a.adjustments if adj.factor == "date_drift")
    assert drift.direction == "up"
    months = 18
    expected = 500000 * ANNUAL_PRICE_DRIFT * (months / 12.0)
    assert drift.amount_cad == pytest.approx(expected, abs=1.0)


def test_foreclosure_adds_back_haircut() -> None:
    m = _match(sale_type="foreclosure")
    a = adjust_one(m, 2000, "good", asof=date(2024, 6, 1))
    fc = next(adj for adj in a.adjustments if adj.factor == "sale_type_foreclosure")
    assert fc.direction == "up"
    assert fc.amount_cad == pytest.approx(500000 * FORECLOSURE_HAIRCUT, abs=1.0)


def test_subject_bigger_than_comp_adjusts_up() -> None:
    m = _match(building_area_sqft=1800)  # smaller comp
    a = adjust_one(m, subject_building_area_sqft=2200, subject_condition="good", asof=date(2024, 6, 1))
    bld = next(adj for adj in a.adjustments if adj.factor == "building_area")
    assert bld.direction == "up"
    assert a.adjusted_price_cad > a.raw_price_cad


def test_condition_one_step_up_adds_about_5_percent() -> None:
    m = _match(condition="fair")
    a = adjust_one(m, 2000, "good", asof=date(2024, 6, 1))
    cond = next(adj for adj in a.adjustments if adj.factor == "condition")
    assert cond.direction == "up"
    assert cond.amount_cad == pytest.approx(500000 * CONDITION_STEP_PCT, abs=1.0)

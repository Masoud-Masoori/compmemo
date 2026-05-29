"""Tests for the deterministic scorer.

Two property aspects that are mission-critical for KV:
  - Geography (FSA match) dominates: a same-FSA comp should always score
    above an out-of-FSA comp of the same shape.
  - The scoring is bounded to [0, 1] — sanity for downstream code.
"""

from __future__ import annotations

from datetime import date

import pytest

from compmemo.models import PropertyRecord
from compmemo.score import DEFAULT_WEIGHTS, score_one


@pytest.fixture
def subject() -> PropertyRecord:
    return PropertyRecord(
        record_id="SUBJECT-001",
        address="1234 109 St NW",
        city="Edmonton",
        postal_code_prefix="T6G",
        property_class="residential",
        lot_area_sqft=5500,
        building_area_sqft=2100,
        year_built=1998,
        bedrooms=3,
        bathrooms=2.5,
        condition="good",
    )


def _comp(**overrides) -> PropertyRecord:
    base = dict(
        record_id="COMP-X",
        address="X",
        city="Edmonton",
        postal_code_prefix="T6G",
        property_class="residential",
        lot_area_sqft=5500,
        building_area_sqft=2100,
        year_built=1998,
        condition="good",
        sale_price_cad=500000.0,
        sale_date=date(2025, 12, 1),
        sale_type="arms_length",
    )
    base.update(overrides)
    return PropertyRecord(**base)


def test_perfect_match_scores_near_one(subject: PropertyRecord) -> None:
    m = score_one(subject, _comp(record_id="COMP-PERFECT"), asof=date(2025, 12, 1))
    assert m.total_score == pytest.approx(1.0, abs=0.01)


def test_same_fsa_beats_different_fsa(subject: PropertyRecord) -> None:
    same_fsa = score_one(
        subject,
        _comp(record_id="COMP-SAME-FSA"),
        asof=date(2025, 12, 1),
    )
    diff_fsa = score_one(
        subject,
        _comp(record_id="COMP-DIFF-FSA", postal_code_prefix="T2S"),
        asof=date(2025, 12, 1),
    )
    assert same_fsa.total_score > diff_fsa.total_score


def test_class_mismatch_drops_score(subject: PropertyRecord) -> None:
    residential = score_one(subject, _comp(), asof=date(2025, 12, 1))
    commercial = score_one(
        subject, _comp(property_class="commercial"), asof=date(2025, 12, 1)
    )
    assert residential.total_score - commercial.total_score == pytest.approx(
        DEFAULT_WEIGHTS["property_class"], rel=1e-6
    )


def test_score_is_bounded_zero_to_one(subject: PropertyRecord) -> None:
    """No single feature or combination should let total_score escape [0, 1]."""
    for size in (1000, 3000, 5500, 8000, 12000):
        for cond in ("poor", "fair", "good", "excellent"):
            m = score_one(
                subject,
                _comp(lot_area_sqft=size, building_area_sqft=size * 0.4, condition=cond),
                asof=date(2025, 12, 1),
            )
            assert 0.0 <= m.total_score <= 1.0, f"score {m.total_score} out of bounds"


def test_old_comp_recency_decays(subject: PropertyRecord) -> None:
    fresh = score_one(
        subject, _comp(sale_date=date(2025, 11, 15)), asof=date(2025, 12, 1)
    )
    old = score_one(
        subject, _comp(sale_date=date(2024, 1, 1)), asof=date(2025, 12, 1)
    )
    assert fresh.total_score > old.total_score

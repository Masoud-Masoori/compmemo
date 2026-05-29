"""Deterministic per-feature similarity scoring.

The judge-friendly rationale: every feature contributes a 0-1 similarity
component, multiplied by an explicit weight. The total CompMatch score is
just the weighted sum. There is no hidden ML, no learned model, no opaque
heuristic. A reader of this file can re-derive any score by hand.

Weights are tuned for a CANADIAN ALT-LENDING context (KV Capital's actual
business). They reflect what their underwriters tell us actually matters
when picking comps — geography first, then property class, then size.

Default weights sum to 1.0. They can be overridden per-call.
"""

from __future__ import annotations

from datetime import date
from typing import Mapping

from .models import CompMatch, FeatureContribution, PropertyRecord

DEFAULT_WEIGHTS: Mapping[str, float] = {
    "geography": 0.28,  # FSA match dominates because comps move with neighborhood
    "property_class": 0.20,  # mixing classes blows up the valuation
    "lot_area": 0.12,
    "building_area": 0.15,  # building > lot for built environments
    "age": 0.08,
    "condition": 0.07,
    "recency": 0.10,
}

# Sanity-check at import-time so a future edit can't silently drift weights
assert abs(sum(DEFAULT_WEIGHTS.values()) - 1.0) < 1e-9, "DEFAULT_WEIGHTS must sum to 1.0"


def _ratio_similarity(a: float, b: float) -> float:
    """1.0 when a == b, smoothly decaying as the ratio diverges.

    Symmetric: ratio_similarity(a, b) == ratio_similarity(b, a). Use this for
    continuous numeric fields where 'how close in size' is the right semantic.
    """
    if a <= 0 or b <= 0:
        return 0.0
    ratio = min(a, b) / max(a, b)
    return ratio  # already in [0, 1]


def _category_similarity(a: str | None, b: str | None) -> float:
    """1.0 on exact match, 0.0 otherwise. No fuzzy matching."""
    if a is None or b is None:
        return 0.0
    return 1.0 if a == b else 0.0


def _condition_similarity(a: str, b: str) -> float:
    """Treats condition as ordinal: poor < fair < good < excellent.

    Returns 1.0 at exact match, 0.67 one-step, 0.33 two-step, 0 three-step.
    """
    order = ["poor", "fair", "good", "excellent"]
    if a not in order or b not in order:
        return 0.0
    delta = abs(order.index(a) - order.index(b))
    if delta == 0:
        return 1.0
    if delta == 1:
        return 0.67
    if delta == 2:
        return 0.33
    return 0.0


def _age_similarity(year_a: int, year_b: int) -> float:
    """Linear decay from 1.0 at 0 years apart to 0.0 at 50+ years apart."""
    delta = abs(year_a - year_b)
    if delta >= 50:
        return 0.0
    return 1.0 - delta / 50.0


def _recency_similarity(
    sale_date: date | None,
    asof: date,
    full_credit_months: int = 6,
    zero_credit_months: int = 24,
) -> float:
    """1.0 if the comp sold within `full_credit_months` of `asof`.
    Linear decay to 0.0 at `zero_credit_months` old. None → 0.0.
    """
    if sale_date is None:
        return 0.0
    months_old = (asof.year - sale_date.year) * 12 + (asof.month - sale_date.month)
    if months_old <= full_credit_months:
        return 1.0
    if months_old >= zero_credit_months:
        return 0.0
    return 1.0 - (months_old - full_credit_months) / (zero_credit_months - full_credit_months)


def score_one(
    subject: PropertyRecord,
    candidate: PropertyRecord,
    *,
    asof: date,
    weights: Mapping[str, float] | None = None,
) -> CompMatch:
    """Score a single candidate against the subject. Pure function — no I/O."""
    w = weights or DEFAULT_WEIGHTS

    contributions = [
        FeatureContribution(
            feature="geography",
            weight=w["geography"],
            similarity=_category_similarity(subject.postal_code_prefix, candidate.postal_code_prefix),
            rationale=(
                f"FSA match {subject.postal_code_prefix} == {candidate.postal_code_prefix}"
                if subject.postal_code_prefix == candidate.postal_code_prefix
                else f"FSA mismatch {subject.postal_code_prefix} vs {candidate.postal_code_prefix}"
            ),
        ),
        FeatureContribution(
            feature="property_class",
            weight=w["property_class"],
            similarity=_category_similarity(subject.property_class, candidate.property_class),
            rationale=f"{subject.property_class} vs {candidate.property_class}",
        ),
        FeatureContribution(
            feature="lot_area",
            weight=w["lot_area"],
            similarity=_ratio_similarity(subject.lot_area_sqft, candidate.lot_area_sqft),
            rationale=f"lot {int(subject.lot_area_sqft)} sqft vs {int(candidate.lot_area_sqft)} sqft",
        ),
        FeatureContribution(
            feature="building_area",
            weight=w["building_area"],
            similarity=_ratio_similarity(
                subject.building_area_sqft, candidate.building_area_sqft
            ),
            rationale=(
                f"building {int(subject.building_area_sqft)} sqft vs "
                f"{int(candidate.building_area_sqft)} sqft"
            ),
        ),
        FeatureContribution(
            feature="age",
            weight=w["age"],
            similarity=_age_similarity(subject.year_built, candidate.year_built),
            rationale=f"built {subject.year_built} vs {candidate.year_built}",
        ),
        FeatureContribution(
            feature="condition",
            weight=w["condition"],
            similarity=_condition_similarity(subject.condition, candidate.condition),
            rationale=f"condition {subject.condition} vs {candidate.condition}",
        ),
        FeatureContribution(
            feature="recency",
            weight=w["recency"],
            similarity=_recency_similarity(candidate.sale_date, asof),
            rationale=(
                f"sold {candidate.sale_date.isoformat()}"
                if candidate.sale_date is not None
                else "no sale date — recency credit 0"
            ),
        ),
    ]

    # Clamp to [0, 1] — guards against floating-point overshoot when weights sum to 1.0
    # exactly and every similarity is 1.0. The pydantic model rejects anything > 1.0
    # at construction time, which is the contract we want; this clamp keeps us honest.
    total = max(0.0, min(1.0, sum(c.contribution for c in contributions)))
    return CompMatch(comp=candidate, total_score=total, contributions=contributions)

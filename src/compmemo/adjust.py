"""Deterministic adjustments to comp sale prices.

Adjustments are FORMULAS. The LLM never touches a number — it only narrates.
A reader of this file can manually re-derive any adjusted price.

The adjustment factors come from KV's lending business reality (per the brief):
- date drift: a comp from 18 months ago is not directly comparable
- size: per-sqft adjustment on the delta
- condition: a step in condition is worth ~5% of price
- sale type: foreclosures get a haircut (or a markup if you go the other way)

Defaults below are SANE STARTING POINTS. Real KV underwriters will tune
these against their actual market data — and we make tuning trivial by
making each rate a constant at the top of the file.
"""

from __future__ import annotations

from datetime import date

from .models import Adjustment, AdjustedComp, CompMatch

# Tunable constants — overrideable per call but documented here so any
# reader knows the defaults.
ANNUAL_PRICE_DRIFT = 0.04  # +4%/year baseline appreciation (Canadian alt-lending heuristic)
PRICE_PER_SQFT_DELTA = 250.0  # $/sqft used to value building-area gaps
CONDITION_STEP_PCT = 0.05  # one step in condition (poor→fair→good→excellent) = 5% price
FORECLOSURE_HAIRCUT = 0.12  # foreclosures usually sell 12% under arm's-length
NON_ARMS_LENGTH_HAIRCUT = 0.05  # 5% under arm's-length for related-party sales


CONDITION_ORDER = ["poor", "fair", "good", "excellent"]


def _months_between(a: date, b: date) -> int:
    return (a.year - b.year) * 12 + (a.month - b.month)


def adjust_one(
    match: CompMatch,
    subject_building_area_sqft: float,
    subject_condition: str,
    asof: date,
) -> AdjustedComp:
    """Apply the standard adjustment stack to one CompMatch.

    Returns an AdjustedComp with the full per-adjustment audit trail.
    """
    comp = match.comp
    raw_price = comp.sale_price_cad
    if raw_price is None or comp.sale_date is None:
        raise ValueError(f"cannot adjust comp without sale_price + sale_date: {comp.record_id}")

    adjustments: list[Adjustment] = []
    running = raw_price

    # 1. Date drift — bring an old comp forward to today's dollars
    months_old = _months_between(asof, comp.sale_date)
    if months_old > 0:
        drift_amount = raw_price * ANNUAL_PRICE_DRIFT * (months_old / 12.0)
        adjustments.append(
            Adjustment(
                factor="date_drift",
                amount_cad=round(drift_amount, 2),
                direction="up",
                rationale=(
                    f"comp sold {months_old} months ago; bring forward at "
                    f"{ANNUAL_PRICE_DRIFT * 100:.1f}%/year"
                ),
            )
        )
        running += drift_amount

    # 2. Building area delta — $/sqft applied to the difference
    bld_delta = subject_building_area_sqft - comp.building_area_sqft
    if abs(bld_delta) >= 50:  # ignore noise < 50 sqft
        size_amount = round(abs(bld_delta) * PRICE_PER_SQFT_DELTA, 2)
        direction = "up" if bld_delta > 0 else "down"
        adjustments.append(
            Adjustment(
                factor="building_area",
                amount_cad=size_amount,
                direction=direction,
                rationale=(
                    f"subject building area {int(subject_building_area_sqft)} sqft vs comp "
                    f"{int(comp.building_area_sqft)} sqft ({int(bld_delta):+d} sqft) at "
                    f"${PRICE_PER_SQFT_DELTA:.0f}/sqft"
                ),
            )
        )
        running += size_amount if direction == "up" else -size_amount

    # 3. Condition delta — step adjustments
    if subject_condition in CONDITION_ORDER and comp.condition in CONDITION_ORDER:
        delta = CONDITION_ORDER.index(subject_condition) - CONDITION_ORDER.index(comp.condition)
        if delta != 0:
            cond_amount = round(raw_price * CONDITION_STEP_PCT * abs(delta), 2)
            direction = "up" if delta > 0 else "down"
            adjustments.append(
                Adjustment(
                    factor="condition",
                    amount_cad=cond_amount,
                    direction=direction,
                    rationale=(
                        f"subject condition {subject_condition} vs comp {comp.condition} "
                        f"({delta:+d} step × {CONDITION_STEP_PCT * 100:.0f}%)"
                    ),
                )
            )
            running += cond_amount if direction == "up" else -cond_amount

    # 4. Sale type haircuts
    if comp.sale_type == "foreclosure":
        haircut = round(raw_price * FORECLOSURE_HAIRCUT, 2)
        adjustments.append(
            Adjustment(
                factor="sale_type_foreclosure",
                amount_cad=haircut,
                direction="up",
                rationale=f"foreclosure sale typically {FORECLOSURE_HAIRCUT * 100:.0f}% under arm's-length; add back",
            )
        )
        running += haircut
    elif comp.sale_type == "non_arms_length":
        haircut = round(raw_price * NON_ARMS_LENGTH_HAIRCUT, 2)
        adjustments.append(
            Adjustment(
                factor="sale_type_non_arms_length",
                amount_cad=haircut,
                direction="up",
                rationale=(
                    f"related-party sale typically {NON_ARMS_LENGTH_HAIRCUT * 100:.0f}% under "
                    "arm's-length; add back"
                ),
            )
        )
        running += haircut

    return AdjustedComp(
        match=match,
        raw_price_cad=round(raw_price, 2),
        adjustments=adjustments,
        adjusted_price_cad=round(running, 2),
    )

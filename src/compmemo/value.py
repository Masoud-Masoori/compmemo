"""Valuation aggregation.

Given the top-K adjusted comps, derive the point estimate + range. The LLM
NEVER touches these numbers — it only writes prose AFTER this is computed.
"""

from __future__ import annotations

from statistics import median, quantiles
from typing import Sequence

from .models import AdjustedComp, Valuation


def value_from_adjusted(
    adjusted: Sequence[AdjustedComp],
    top_k: int = 5,
    method: str = "median_adjusted_top_k",
) -> Valuation:
    """Compute the point estimate + range from a sequence of AdjustedComp records.

    Default method: median of top-K adjusted prices, with IQR (Q1, Q3) as the range.
    """
    if not adjusted:
        raise ValueError("need at least one AdjustedComp to value")

    # Sort by match score (highest first), take top_k
    sorted_comps = sorted(adjusted, key=lambda a: a.match.total_score, reverse=True)
    top = sorted_comps[: max(1, min(top_k, len(sorted_comps)))]
    prices = [a.adjusted_price_cad for a in top]

    if method == "weighted_mean_top_k":
        weights = [a.match.total_score for a in top]
        if sum(weights) == 0:
            point = sum(prices) / len(prices)
        else:
            point = sum(p * w for p, w in zip(prices, weights)) / sum(weights)
    else:
        method = "median_adjusted_top_k"
        point = float(median(prices))

    if len(prices) >= 4:
        q = quantiles(prices, n=4)
        low, high = q[0], q[2]
    else:
        low, high = min(prices), max(prices)

    return Valuation(
        point_estimate_cad=round(point, 2),
        range_low_cad=round(low, 2),
        range_high_cad=round(high, 2),
        method=method,  # type: ignore[arg-type]
        top_k=len(top),
    )

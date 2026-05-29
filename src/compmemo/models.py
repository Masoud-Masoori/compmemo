"""Domain models for CompMemo.

Frozen Pydantic v2 models so judges can read the schema and know exactly
what shape each tool input/output takes. The schema IS the contract.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

PropertyClass = Literal["residential", "commercial", "mixed_use", "industrial", "land"]


class PropertyRecord(BaseModel):
    """A single real estate record.

    Used for both the SUBJECT property (the one we're valuing) and each
    candidate COMP (a historical sale). The two share a schema so all
    similarity math compares like fields against like fields — no hidden
    coercion layer.
    """

    model_config = ConfigDict(frozen=True)

    record_id: str = Field(description="Stable id of this record in the dataset.")
    address: str
    city: str
    postal_code_prefix: str = Field(
        description="First 3 chars of postal code (FSA in Canada). Used for geographic filter."
    )
    property_class: PropertyClass
    lot_area_sqft: float = Field(gt=0)
    building_area_sqft: float = Field(gt=0)
    year_built: int = Field(ge=1700, le=2030)
    bedrooms: int | None = None
    bathrooms: float | None = None
    condition: Literal["poor", "fair", "good", "excellent"] = "fair"
    sale_price_cad: float | None = Field(
        default=None,
        description="Sale price if this is a comp; None if this is the subject being valued.",
    )
    sale_date: date | None = Field(
        default=None,
        description="Sale date if this is a comp; None if this is the subject.",
    )
    sale_type: Literal["arms_length", "non_arms_length", "foreclosure", "unknown"] = "unknown"


class FeatureContribution(BaseModel):
    """Per-feature similarity score in [0, 1] with the weight that produced
    it. Surfaced into the memo so judges and underwriters can see which
    features matter most.
    """

    model_config = ConfigDict(frozen=True)

    feature: str
    weight: float
    similarity: float = Field(ge=0.0, le=1.0)
    rationale: str = Field(
        description="One-line explanation of WHY this similarity (e.g. 'same FSA T6E', 'lot area within 7%')."
    )

    @property
    def contribution(self) -> float:
        """Weight × similarity. Sum of contributions = total CompMatch score."""
        return self.weight * self.similarity


class CompMatch(BaseModel):
    """One scored candidate comparable, before any adjustments."""

    model_config = ConfigDict(frozen=True)

    comp: PropertyRecord
    total_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Sum of FeatureContribution.contribution values (normalized to [0,1]).",
    )
    contributions: list[FeatureContribution]


class Adjustment(BaseModel):
    """One deterministic adjustment applied to a comp's sale price.

    Adjustments are FORMULAS, not LLM outputs. The LLM never moves a number.
    """

    model_config = ConfigDict(frozen=True)

    factor: str
    amount_cad: float
    direction: Literal["up", "down"]
    rationale: str


class AdjustedComp(BaseModel):
    """A CompMatch after adjustments. The adjusted price is what feeds the
    valuation estimate.
    """

    model_config = ConfigDict(frozen=True)

    match: CompMatch
    raw_price_cad: float
    adjustments: list[Adjustment]
    adjusted_price_cad: float


class Valuation(BaseModel):
    """The valuation output. Computed BEFORE the LLM is called; LLM only
    writes the narrative.
    """

    model_config = ConfigDict(frozen=True)

    point_estimate_cad: float
    range_low_cad: float
    range_high_cad: float
    method: Literal["median_adjusted_top_k", "weighted_mean_top_k"] = "median_adjusted_top_k"
    top_k: int


class CompMemoOutput(BaseModel):
    """Top-level container for the full Comp Memo result."""

    subject: PropertyRecord
    selected_comps: list[AdjustedComp]
    valuation: Valuation
    narrative_paragraphs: dict[str, str] = Field(
        default_factory=dict,
        description="Per-comp narrative (record_id -> 4-6 sentence paragraph). LLM-generated PROSE only.",
    )
    headline_summary: str = Field(
        default="",
        description="2-3 sentence headline written by the LLM, never naming a different number than valuation.point_estimate_cad.",
    )

"""Comp Memo renderer.

The memo IS the deliverable. Every claim cites a comp record_id and surfaces
the per-feature contributions + adjustments that justified its place in the
top-K. Structure was tuned for the KV Capital judging rubric:

  - Headline (point estimate + range)
  - Top-K comps table (record_id, raw price, adjusted price, score)
  - Per-comp narrative (4-6 sentences, LLM-generated)
  - Adjustments log (every numeric move, auditable)

The LLM contributes ONLY the narrative paragraphs + the headline summary
sentence. All numbers come from deterministic code.
"""

from __future__ import annotations

from datetime import date

from .models import CompMemoOutput, PropertyRecord


def render_memo(output: CompMemoOutput, *, asof: date | None = None) -> str:
    """Render a CompMemoOutput as the final markdown Comp Memo."""
    asof = asof or date.today()

    out: list[str] = []
    out.append(f"# Comp Memo — {output.subject.address}, {output.subject.city}")
    out.append("")
    out.append(f"_Generated {asof.isoformat()} · subject record `{output.subject.record_id}`_")
    out.append("")
    out.append("## Headline")
    out.append("")
    v = output.valuation
    out.append(f"**Point estimate: ${v.point_estimate_cad:,.0f} CAD**")
    out.append(
        f"_Range: ${v.range_low_cad:,.0f} – ${v.range_high_cad:,.0f} CAD "
        f"(method: {v.method}, top {v.top_k} comps)_"
    )
    out.append("")
    if output.headline_summary:
        out.append(f"> {output.headline_summary}")
        out.append("")
    out.append("## Subject")
    out.append("")
    out.append(_subject_table(output.subject))
    out.append("")
    out.append("## Top comps (ranked)")
    out.append("")
    out.append(
        "| # | Comp ID | Address | Raw price | Adj price | Score | Sold | Class |"
    )
    out.append(
        "|---|---|---|---|---|---|---|---|"
    )
    for i, ac in enumerate(output.selected_comps, start=1):
        comp = ac.match.comp
        out.append(
            f"| {i} | `{comp.record_id}` | {comp.address}, {comp.city} | "
            f"${ac.raw_price_cad:,.0f} | ${ac.adjusted_price_cad:,.0f} | "
            f"{ac.match.total_score:.2f} | "
            f"{comp.sale_date.isoformat() if comp.sale_date else '—'} | "
            f"{comp.property_class} |"
        )
    out.append("")
    out.append("## Why each comp made the top list")
    out.append("")
    for ac in output.selected_comps:
        comp = ac.match.comp
        out.append(f"### `{comp.record_id}` — {comp.address}, {comp.city}")
        out.append("")
        narr = output.narrative_paragraphs.get(comp.record_id, "")
        if narr:
            out.append(narr.strip())
            out.append("")
        # Per-feature contributions table
        out.append("| Feature | Weight | Similarity | Contribution | Why |")
        out.append("|---|---|---|---|---|")
        for c in ac.match.contributions:
            out.append(
                f"| {c.feature} | {c.weight:.2f} | {c.similarity:.2f} | "
                f"{c.contribution:.2f} | {c.rationale} |"
            )
        out.append("")
        # Adjustments log for this comp
        if ac.adjustments:
            out.append(f"_Adjustments applied (raw ${ac.raw_price_cad:,.0f} → adj ${ac.adjusted_price_cad:,.0f}):_")
            out.append("")
            out.append("| Factor | Δ ($CAD) | Direction | Why |")
            out.append("|---|---|---|---|")
            for adj in ac.adjustments:
                sign = "+" if adj.direction == "up" else "−"
                out.append(
                    f"| {adj.factor} | {sign}${adj.amount_cad:,.0f} | {adj.direction} | "
                    f"{adj.rationale} |"
                )
            out.append("")
    out.append("## Method note")
    out.append("")
    out.append(
        "Every score is the sum of seven per-feature similarities × explicit weights "
        "(geography 0.28, property_class 0.20, building_area 0.15, lot_area 0.12, "
        "recency 0.10, age 0.08, condition 0.07). Every adjustment is a formula. "
        "The LLM contributes only the narrative paragraphs above; it does not move "
        "any number on this page."
    )
    out.append("")
    out.append("---")
    out.append("")
    out.append("_CompMemo · BSD-3-Clause · github.com/Masoud-Masoori/compmemo_")
    return "\n".join(out) + "\n"


def _subject_table(s: PropertyRecord) -> str:
    return (
        "| Field | Value |\n"
        "|---|---|\n"
        f"| Address | {s.address}, {s.city} |\n"
        f"| FSA | {s.postal_code_prefix} |\n"
        f"| Class | {s.property_class} |\n"
        f"| Lot area | {int(s.lot_area_sqft):,} sqft |\n"
        f"| Building area | {int(s.building_area_sqft):,} sqft |\n"
        f"| Year built | {s.year_built} |\n"
        f"| Condition | {s.condition} |\n"
    )

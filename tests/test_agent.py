"""End-to-end test: the full pipeline against the hand-authored synthetic CSV.

Validates that:
  - Real-class comps make the top list; the commercial comp does NOT.
  - The same-FSA comps dominate the top 5.
  - The valuation lands inside a sane band for the subject.
"""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path

from compmemo.agent import find_comparable_memo
from compmemo.models import PropertyRecord


def test_end_to_end_against_synthetic_dataset() -> None:
    project_root = Path(__file__).resolve().parents[1]
    dataset_csv = project_root / "data" / "synthetic" / "records.csv"
    subject_json = project_root / "data" / "synthetic" / "subject.json"

    subject = PropertyRecord.model_validate_json(subject_json.read_text(encoding="utf-8"))

    # Force the deterministic fallback path so this test is hermetic
    os.environ.pop("ANTHROPIC_API_KEY", None)

    result = find_comparable_memo(
        subject=subject,
        dataset_csv=dataset_csv,
        asof=date(2026, 3, 15),
        top_k=5,
        enable_llm=False,
    )

    # 1. We selected 5 comps
    assert len(result.selected_comps) == 5

    # 2. None of the top 5 should be the commercial mismatch (COMP-012)
    chosen_ids = {ac.match.comp.record_id for ac in result.selected_comps}
    assert "COMP-012" not in chosen_ids, "commercial comp should be filtered out by class"

    # 3. Same-FSA T6G comps should make the top 5 (vs T6K/T2S)
    for ac in result.selected_comps:
        assert ac.match.comp.postal_code_prefix == "T6G"

    # 4. Valuation should land in a sane band — between $400k and $700k for a
    #    Edmonton T6G ~2100 sqft residential in this synthetic dataset
    assert 400_000 <= result.valuation.point_estimate_cad <= 700_000

    # 5. Each top comp got a deterministic fallback narrative citing its record_id
    for ac in result.selected_comps:
        rid = ac.match.comp.record_id
        assert rid in result.narrative_paragraphs
        assert rid in result.narrative_paragraphs[rid]

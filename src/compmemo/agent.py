"""The CompMemo agent — orchestrates retrieve → score → adjust → value → narrate.

This is the "agent" by KV Capital's brief: it calls a series of discrete tools
(load_records, filter_candidates, score_one, adjust_one, value_from_adjusted,
draft_narratives) and assembles the result. Tool boundaries are explicit so
judges can swap any one with a different implementation.

The LLM call is gated by env var ANTHROPIC_API_KEY. If unset, narrative
generation falls back to a deterministic 1-line summary so the memo still
renders. This is intentional — agents should degrade gracefully.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path
from typing import Mapping

from .adjust import adjust_one
from .memo import render_memo
from .models import (
    AdjustedComp,
    CompMatch,
    CompMemoOutput,
    PropertyRecord,
    Valuation,
)
from .retrieve import filter_candidates, load_records
from .score import score_one
from .value import value_from_adjusted

ANTHROPIC_API = "https://api.anthropic.com/v1/messages"
DEFAULT_MODEL = "claude-haiku-4-5-20251001"


def find_comparable_memo(
    subject: PropertyRecord,
    dataset_csv: str | Path,
    *,
    asof: date | None = None,
    top_k: int = 5,
    weights: Mapping[str, float] | None = None,
    enable_llm: bool = True,
    log_path: str | Path | None = None,
) -> CompMemoOutput:
    """End-to-end: subject in, CompMemoOutput out.

    Steps and their tool boundaries:
      1. load_records(dataset_csv)        -> all records
      2. filter_candidates(...)            -> candidate comps
      3. score_one(subject, c, asof=asof)  -> CompMatch per candidate
      4. adjust_one(match, ..., asof)      -> AdjustedComp per top match
      5. value_from_adjusted(...)          -> Valuation
      6. draft_narratives(...)             -> per-comp paragraph (LLM, optional)
    """
    asof = asof or date.today()
    log_entries: list[dict] = []

    # Step 1
    all_records = load_records(dataset_csv)
    log_entries.append(
        {"ts": time.time(), "step": "load_records", "n": len(all_records)}
    )

    # Step 2
    candidates = filter_candidates(all_records, subject, asof=asof)
    log_entries.append(
        {"ts": time.time(), "step": "filter_candidates", "n": len(candidates)}
    )

    # Step 3
    matches: list[CompMatch] = [
        score_one(subject, c, asof=asof, weights=weights) for c in candidates
    ]
    matches.sort(key=lambda m: m.total_score, reverse=True)
    log_entries.append(
        {
            "ts": time.time(),
            "step": "score_all",
            "n_scored": len(matches),
            "top_scores": [round(m.total_score, 3) for m in matches[:top_k]],
        }
    )

    # Step 4: adjust the top top_k
    top_matches = matches[:top_k]
    adjusted = [
        adjust_one(
            m,
            subject_building_area_sqft=subject.building_area_sqft,
            subject_condition=subject.condition,
            asof=asof,
        )
        for m in top_matches
    ]
    log_entries.append(
        {
            "ts": time.time(),
            "step": "adjust_top",
            "n_adjusted": len(adjusted),
            "adjusted_prices": [a.adjusted_price_cad for a in adjusted],
        }
    )

    # Step 5: value
    valuation = value_from_adjusted(adjusted, top_k=top_k)
    log_entries.append({"ts": time.time(), "step": "value", "valuation": valuation.model_dump()})

    # Step 6: LLM narrative (optional)
    narratives: dict[str, str] = {}
    headline = ""
    if enable_llm and os.environ.get("ANTHROPIC_API_KEY"):
        narratives, headline = draft_narratives(
            subject=subject, adjusted=adjusted, valuation=valuation
        )
        log_entries.append({"ts": time.time(), "step": "narrative_llm", "n_paragraphs": len(narratives)})
    else:
        for a in adjusted:
            narratives[a.match.comp.record_id] = _fallback_narrative(a)
        headline = _fallback_headline(subject, valuation)
        log_entries.append({"ts": time.time(), "step": "narrative_fallback", "reason": "ANTHROPIC_API_KEY not set or LLM disabled"})

    # Persist the comp-log
    if log_path is not None:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "w", encoding="utf-8") as f:
            for entry in log_entries:
                f.write(json.dumps(entry, default=str) + "\n")

    return CompMemoOutput(
        subject=subject,
        selected_comps=adjusted,
        valuation=valuation,
        narrative_paragraphs=narratives,
        headline_summary=headline,
    )


def _fallback_narrative(a: AdjustedComp) -> str:
    """Deterministic 1-line narrative used when ANTHROPIC_API_KEY is unset.

    Cites the comp record_id + the strongest 2 feature contributions.
    """
    strongest = sorted(a.match.contributions, key=lambda c: c.contribution, reverse=True)[:2]
    feats = "; ".join(f"{c.feature} ({c.rationale})" for c in strongest)
    return f"Comp `{a.match.comp.record_id}` chosen on: {feats}."


def _fallback_headline(subject: PropertyRecord, v: Valuation) -> str:
    return (
        f"Top-{v.top_k} adjusted comps support a ${v.point_estimate_cad:,.0f} CAD valuation "
        f"for {subject.address}, with a range of ${v.range_low_cad:,.0f}–${v.range_high_cad:,.0f}."
    )


def draft_narratives(
    subject: PropertyRecord, adjusted: list[AdjustedComp], valuation: Valuation
) -> tuple[dict[str, str], str]:
    """Call Anthropic Claude for per-comp narrative + headline.

    The LLM is constrained by prompt to: (a) write 4-6 sentences per comp,
    (b) reference only data we already showed it, (c) NEVER name a different
    valuation than valuation.point_estimate_cad.
    """
    api_key = os.environ["ANTHROPIC_API_KEY"]

    user_payload = {
        "subject": subject.model_dump(mode="json"),
        "valuation": valuation.model_dump(),
        "comps": [a.model_dump(mode="json") for a in adjusted],
    }

    system = (
        "You are a real estate comp memo writer for a Canadian alt-lender. "
        "For EACH comp passed in, write 4-6 sentences explaining (a) why this comp "
        "is the right fit for the subject, citing 2-3 specific features by name, "
        "(b) what adjustments were applied and why, (c) any caveats or weaknesses. "
        "ALSO write a 2-sentence headline_summary.\n"
        "\n"
        "HARD CONSTRAINTS:\n"
        "  1. Never invent numbers. Only reference values already in the payload.\n"
        "  2. NEVER state a valuation different from valuation.point_estimate_cad.\n"
        "  3. Cite comps by their record_id at least once per paragraph.\n"
        "  4. No marketing language ('amazing', 'incredible'). Underwriter tone.\n"
        "  5. Output STRICT JSON with shape: "
        '{"headline_summary": "...", "narratives": {"<record_id>": "..."}}'
    )

    body = json.dumps(
        {
            "model": DEFAULT_MODEL,
            "max_tokens": 1500,
            "system": system,
            "messages": [{"role": "user", "content": json.dumps(user_payload)}],
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        ANTHROPIC_API,
        data=body,
        headers={
            "content-type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        # Graceful fallback: surface a single error narrative + headline
        msg = e.read().decode("utf-8", errors="ignore")[:200]
        return ({a.match.comp.record_id: f"LLM call failed: {msg}" for a in adjusted},
                f"LLM unavailable; deterministic headline: ${valuation.point_estimate_cad:,.0f} CAD")

    text = data.get("content", [{}])[0].get("text", "")
    # Find the first JSON object in the LLM's output
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        return ({a.match.comp.record_id: "LLM returned no JSON." for a in adjusted}, "")
    try:
        parsed = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return ({a.match.comp.record_id: "LLM JSON parse failed." for a in adjusted}, "")

    narratives = parsed.get("narratives", {})
    headline = parsed.get("headline_summary", "")
    # Coerce to strings (defensive: LLM might return nested objects)
    safe_narratives: dict[str, str] = {}
    for rid, n in narratives.items():
        safe_narratives[rid] = n if isinstance(n, str) else str(n)
    return safe_narratives, str(headline)


def memo_markdown(
    subject: PropertyRecord,
    dataset_csv: str | Path,
    *,
    asof: date | None = None,
    top_k: int = 5,
    enable_llm: bool = True,
    log_path: str | Path | None = None,
) -> str:
    """Convenience: end-to-end pipeline → markdown memo string."""
    output = find_comparable_memo(
        subject=subject,
        dataset_csv=dataset_csv,
        asof=asof,
        top_k=top_k,
        enable_llm=enable_llm,
        log_path=log_path,
    )
    return render_memo(output, asof=asof)

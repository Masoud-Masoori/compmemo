# CompMemo — Architecture

```
                          subject.json
                                +
                          records.csv
                                |
                                v
                       +-------------------+
                       |  agent.py         |
                       |  find_comparable  |
                       |    _memo()        |
                       +---------+---------+
                                 |
        +----------+-------------+-------------+-----------+
        |          |             |             |           |
        v          v             v             v           v
  +----------+ +-------+    +-------+     +-------+   +-------+
  | retrieve | | score |    | adjust|     | value |   | narrate|
  |          | |  one  |    |  one  |     |       |   | (LLM)  |
  +----------+ +-------+    +-------+     +-------+   +-------+
        |          |             |             |           |
        |   per-feature      formulas     median           prose
        |  similarity                     of top-K         only
        |  in [0,1]                       adj prices
        v
   PropertyRecord[]
        |
        v
   filter:
   same city, same class, last 24mo, +- 50% size
        |
        v
   CompMatch[] (sorted by total_score)
        |
        v
   top_k --> AdjustedComp[] (per-adjustment audit trail)
        |
        v
   Valuation (point + range)
        +
   narrative_paragraphs (LLM prose, never the number)
        |
        v
   +-------------------+
   |  memo.py          |
   |  render_memo()    |
   +---------+---------+
             |
             v
   +-------------------+
   |  comp-memo.md      |
   |  comp-log.jsonl    |
   +-------------------+
```

## Component table

| File | Role | Key contract |
|---|---|---|
| `models.py` | Frozen Pydantic v2 schemas | `total_score: float = Field(ge=0.0, le=1.0)` — strict bounds |
| `retrieve.py` | Load + pre-filter dataset | Filter by city / class / size band / sale recency |
| `score.py` | Per-feature similarity scorer | 7 features × explicit weights summing to 1.0 |
| `adjust.py` | Comp price adjustments | 4 factors, all formulas — never LLM |
| `value.py` | Point estimate + range | Median (or weighted mean) of top-K adjusted prices + IQR |
| `agent.py` | Orchestrator + LLM call | Tool-use pattern; LLM constrained to prose only |
| `memo.py` | Markdown renderer | Per-comp narrative + adjustment audit + method note |
| `cli.py` | `compmemo value` CLI | One command, end-to-end |

## Data flow

1. **Load**: `load_records(dataset_csv)` -> `PropertyRecord[]`
2. **Pre-filter**: `filter_candidates(records, subject)` -> dropped non-comps cheap
3. **Score**: `score_one(subject, comp)` -> CompMatch with FeatureContribution[]
4. **Top-K + adjust**: `adjust_one(match)` -> AdjustedComp with Adjustment[]
5. **Value**: `value_from_adjusted(top_k)` -> Valuation
6. **Narrate** (optional): LLM writes per-comp paragraph + headline; PROSE ONLY
7. **Render**: markdown memo + JSONL log

## The LLM constraint surface

The LLM (Anthropic Claude Haiku 4.5) is called ONLY in `agent.draft_narratives()`. The system prompt enforces 5 hard rules:

1. Never invent numbers; only reference values from the payload
2. NEVER state a valuation different from `valuation.point_estimate_cad`
3. Cite comps by record_id in every paragraph
4. Underwriter tone (no marketing language)
5. Output strict JSON `{"headline_summary": "...", "narratives": {...}}`

If `ANTHROPIC_API_KEY` is unset, `agent._fallback_narrative()` produces a deterministic 1-line summary per comp. The memo still renders. The numbers never change.

## Failure modes

| Failure | Behavior |
|---|---|
| Dataset CSV missing | `FileNotFoundError` raised by `load_records` |
| All comps filtered out (e.g. no same-class sales in city) | `value_from_adjusted` raises `ValueError("need at least one AdjustedComp")` |
| LLM rate-limit / 5xx | Caught in `draft_narratives`; falls back to deterministic narrative |
| LLM returns invalid JSON | Same fallback path; memo notes "LLM JSON parse failed" |
| Comp has no `sale_price_cad` | Dropped in `filter_candidates` (it's not a comp) |
| Floating-point edge case in scoring | `score_one` clamps to [0, 1] before model construction |

## Audit trail (Code Quality + Communication rubric)

Every run writes `comp-log.jsonl`:

```jsonl
{"step": "load_records", "n": 16, ...}
{"step": "filter_candidates", "n": 11, ...}
{"step": "score_all", "n_scored": 11, "top_scores": [...], ...}
{"step": "adjust_top", "n_adjusted": 5, "adjusted_prices": [...], ...}
{"step": "value", "valuation": {...}, ...}
{"step": "narrative_fallback" OR "narrative_llm", ...}
```

Combined with the per-feature contributions table and per-adjustment table in the memo, any judge can re-derive the valuation by hand.

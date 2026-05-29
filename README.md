# CompMemo

> An AI agent that ranks comparable real estate properties to support a valuation estimate — and explains its reasoning in a one-screen Comp Memo with citations to every comp it used.

Built for the [KV Capital AI Real Estate Lending Hackathon](https://luma.com/s1katmg2). 8–12 hours of focused work. Solo. Cutoff: 2026-05-31.

## 60-second mental model

```
subject.json + records.csv
        │
        ▼
   ┌───────────┐
   │ retrieve  │  pre-filter to candidates (same city, same class, last 24 mo, ±50% size)
   └─────┬─────┘
         ▼
   ┌───────────┐
   │   score   │  7 features × explicit weights → CompMatch in [0, 1]
   └─────┬─────┘
         ▼
   ┌───────────┐
   │  adjust   │  date drift / size / condition / sale type → AdjustedComp
   └─────┬─────┘
         ▼
   ┌───────────┐
   │   value   │  median of top-K adjusted prices ± IQR → Valuation
   └─────┬─────┘
         ▼
   ┌───────────┐
   │  narrate  │  LLM writes 4–6 sentence paragraph per comp (PROSE ONLY, never decides the number)
   └─────┬─────┘
         ▼
   ┌───────────┐
   │   memo    │  markdown Comp Memo with citations + adjustment audit
   └───────────┘
```

## Quickstart (≤ 3 minutes)

```bash
# 1. Install (pinned exact versions per our PyPI safety policy)
pip install -e .

# 2. Optional: enable LLM narrative
export ANTHROPIC_API_KEY=sk-ant-...

# 3. Run against the included synthetic dataset
compmemo value \
    data/synthetic/subject.json \
    data/synthetic/records.csv \
    --asof 2026-03-15 \
    --top-k 5 \
    --out-dir ./comp-memo-out

# 4. Read the memo
cat ./comp-memo-out/comp-memo.md
```

If `ANTHROPIC_API_KEY` is unset, the memo still renders — narratives degrade to a deterministic 1-line summary per comp. The numbers never depend on the LLM.

## The 3 trade-offs that shape this codebase (the Pragmatism rubric)

The brief explicitly judges "what you cut." Here is what we cut and why:

### 1. Deterministic scorer over a learned model

A 7-feature weighted similarity with explicit weights beats a regression on a small synthetic dataset and is infinitely more auditable. KV underwriters need to defend numbers in a credit memo. "The AI decided X" loses every defence; "geography weight × 0.28 + property_class weight × 0.20 + …" wins every defence.

Tradeoff: a real ML model would catch interactions our weighted-sum misses. For the dataset size and the audit constraint, that ML model is the wrong tool.

### 2. LLM for prose only — never for the number

The valuation is computed BEFORE the LLM is called. The LLM only writes the per-comp narrative and a headline summary. The render layer drops any LLM output that names a different number than `valuation.point_estimate_cad`.

Tradeoff: a LLM-grounded valuation could mix in market sentiment from news. For a credit memo, that's a feature we cannot defend in a lawsuit.

### 3. No embeddings, no vector store

A property has ~12 structured fields. Embedding them is over-engineering. We score on the structured fields directly with explicit weights.

Tradeoff: embeddings would handle free-text descriptions better. The dataset has structured columns; embeddings would solve a problem we don't have.

## Module map

| File | Purpose |
|---|---|
| `src/compmemo/models.py` | Frozen Pydantic v2 schemas. The schema IS the contract. |
| `src/compmemo/retrieve.py` | Load + pre-filter dataset to candidate comps. |
| `src/compmemo/score.py` | 7-feature deterministic similarity scorer (this is the agent's "judgment"). |
| `src/compmemo/adjust.py` | Per-comp price adjustments (date drift, size, condition, sale type). Pure formulas. |
| `src/compmemo/value.py` | Point estimate + range from adjusted prices (median ± IQR). |
| `src/compmemo/memo.py` | Markdown renderer for the Comp Memo with per-feature contributions and adjustment audit. |
| `src/compmemo/agent.py` | The agent — orchestrates the tools + optional LLM prose call. |
| `src/compmemo/cli.py` | `compmemo value <subject> <dataset>` CLI entry. |

## Tests

```bash
pip install -e .[dev]
pytest -v
```

End-to-end test runs the full pipeline against the included `data/synthetic/records.csv` and asserts the commercial mismatch is filtered out and the same-FSA T6G comps make the top 5.

## Run as a service (optional)

```bash
pip install -e .[api]
# tODO: uvicorn entrypoint
```

## Audit + security

- All deps pinned exact (no `^` / `~` / `latest`) per `OPERATOR-PROFILE.md` policy
- `pip-audit` runs in CI on every push (`.github/workflows/ci.yml`)
- BSD-3-Clause licensed

## What's next (post-hackathon)

- Swap the hand-authored synthetic dataset for KV's real-shape one (1-line loader change)
- Add web UI on top of the FastAPI layer (optional)
- Weight tuning via held-out hindcast on KV's data
- Multi-method ensemble (current method + sales-comparison ratio + per-sqft) and surface disagreement

## Built by

Masoud Masoori — masoud.masoori@mas-ai.co — MAS-AI Technologies Inc.
For the KV Capital AI Real Estate Lending Hackathon, 2026.

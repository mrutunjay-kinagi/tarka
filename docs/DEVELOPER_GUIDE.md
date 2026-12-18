# Tarka Developer Guide (`v0.3.2`)

This guide explains **why**, **when**, **when NOT**, and **how** to integrate `tarka` into production RAG pipelines, autonomous agents, and MCP workflows.

---

## 1. Why / When / When NOT to Use `tarka`

### Why `tarka` exists
Standard Chain-of-Thought (CoT) prompts rely on opaque attention heuristics. They can emit confident verdicts backed by paraphrased/hallucinated spans, miss multi-hop deductive implications, collapse contradictory policies silently, or violate multi-pass rule ordering.

`tarka` separates **neural extraction** (one strict Pydantic v2 JSON call) from **deterministic verification and arbitration** (Python span checking + Z3 SMT + Mīmāṃsā-inspired precedence + two-phase rewrite checking), emitting a JSON-serializable audit receipt on every call.

### When TO use `tarka`
- **High-stakes / regulated RAG verification** where every assertive answer (`SUPPORTED` / `REFUTED`) must carry a verified verbatim source span (`UnverifSpan = 0.000` internal invariant) and safe abstention (`INSUFFICIENT_ABSTAIN`) beats guessing.
- **Multi-policy agent action gating** where conflicting system policies, tool doc headers, workflow notes, and runtime exceptions must follow an explicit, auditable precedence hierarchy (`JAIMINI_TIER` / `GUNAPRADHANA_SPECIFICITY`) rather than prompt-order luck.
- **Multi-jurisdiction / multi-perspective synthesis** where opposing valid rules (e.g., EU GDPR vs. US SEC) must be preserved as `CONDITIONAL_CONFLICT` with explicit per-source scope attributions.
- **Multi-hop formal / state-machine conformance** (Boolean SAT, transitive rule chains, two-pass ordered rewrite specs) where Z3 or deterministic execution eliminates LLM step-skipping.

### When NOT to use `tarka`
- **Low-latency / cost-sensitive open-domain chat:** Stage-1 symbol-table extraction adds **~2.7× token overhead** relative to vanilla CoT (`1,544` vs. `571` mean tokens in our `gemini-3.5-flash-lite` pilot) and does **not** beat CoT on raw accuracy across general prose claims.
- **Creative generation, summarization, or fuzzy style tasks** where formal propositional extraction is unnecessary or overly restrictive.
- **Fully deterministic structured inputs without free text:** If your rules are already structured (`InstructionBlock` with `predicate` and `polarity` set), call `arbitrate_instructions()` directly with **zero LLM calls** and sub-millisecond latency.

---

## 2. Core Python SDK (`TarkaVerifier`)

Install with `uv`:

```bash
uv sync --python 3.12
```

All four pillars share a common base receipt (`BaseTarkaReceipt`) with:
- `verdict`: `SUPPORTED | REFUTED | CONDITIONAL_CONFLICT | INSUFFICIENT_ABSTAIN`
- `confidence`: `float` in `[0.0, 1.0]`
- `action_allowed`: `bool` (`True` iff `verdict == SUPPORTED`)
- `verified_quotes`: `list[VerifiedQuote]` (verbatim span receipts)
- `z3_proof_trace`: `dict[str, Any]` (`kb_consistent`, `entails_target`, `entails_negation`, `tarka_counterfactual_refuted`, `fallacy_details`)
- `hetvabhasa_flags`: `list[HetvabhasaFlag]` & `diagnostic_metadata`: `list[DiagnosticMetadata]`
- `mimamsa_resolution_mechanism`: `list[str]` (`GUNAPRADHANA_SPECIFICITY`, `JAIMINI_TIER`, `SYADVADA_DISJOINT_SCOPE`, `EQUAL_TIER_TIE`)
- `panini_violations`: `list[str]` (`PHASE_LEAK_DETECTED`, `TRIPADI_ORDER_VIOLATION`)
- `rationale`: human-readable deterministic explanation

### Public Methods (Sync & Async)

| Method | Async Variant | Purpose | Receipt Type |
|---|---|---|---|
| `verify_claim(claim, sources)` | `averify_claim(...)` | Fail-closed span grounding + Z3 propositional entailment + 5 operational diagnostics | `VerificationReceipt` |
| `arbitrate_instructions(blocks, proposed_action)` | `aarbitrate_instructions(...)` | Normative precedence (`Guṇapradhāna` + Jaimini 6-tier), temporal expiry/revocation/supersession, `exclusive_groups` | `ArbitrationReceipt` |
| `evaluate_perspectives(topic, sources)` | `aevaluate_perspectives(...)` | Multi-scope evaluation preserving `CONDITIONAL_CONFLICT` with attributions | `PerspectiveReport` |
| `verify_state_transition(initial_state, candidate_final_state, rule_specs)` | `averify_state_transition(...)` | Deterministic two-pass (`PHASE_1` $\to$ `PHASE_2_LINEAR`) rewrite verifier | `StateVerificationReceipt` |

### Full `InstructionBlock` Contract
`InstructionBlock` supports both free-text LLM extraction and zero-LLM pre-structured arbitration:

```python
from tarka import InstructionBlock, JaiminiTier

block = InstructionBlock(
    source_id="EU_POLICY",
    role="SYSTEM_POLICY",           # QUERY_PROMPT / RUNTIME_DIRECTIVE auto-set is_normative=False
    text="EU GDPR forbids retaining raw personal logs past 30 days.",
    jaimini_tier=JaiminiTier.SHRUTI_EXPLICIT,
    conditions=["region_eu"],
    exclusive_groups={"jurisdiction": "eu"},  # explicit disjoint partition
    temporal_epoch=2025,
    effective_until=2027,           # explicit expiry -> KALAATITA_MISTIMED if < query epoch
    revoked=False,                  # explicit revocation -> KALAATITA_MISTIMED
    supersedes_premise_ids=[],      # explicit supersession of older premise IDs
    predicate="retain_raw_logs",    # optional: omit for LLM extraction, set for zero-LLM arbitration
    polarity=False,
)
```

---

## 3. MCP Verification & Arbitration Service (`tarka-mcp`)

`tarka-mcp` exposes `verify_claim`, `arbitrate_instructions`, `evaluate_perspectives`, and `verify_state_transition` over `stdio`.

### Claude Desktop / Cursor / Antigravity CLI (`mcp.json`)

```json
{
  "mcpServers": {
    "tarka": {
      "command": "uv",
      "args": ["run", "--directory", "/absolute/path/to/tarka", "tarka-mcp"],
      "env": {
        "GEMINI_API_KEY": "${GEMINI_API_KEY}"
      }
    }
  }
}
```

### Offline / Mock MCP Mode (CI & Local Testing)

```json
{
  "mcpServers": {
    "tarka": {
      "command": "uv",
      "args": ["run", "--directory", "/absolute/path/to/tarka", "tarka-mcp"],
      "env": {
        "TARKA_MOCK_LLM": "1"
      }
    }
  }
}
```

---

## 4. Running with Local Open-Weight Models (Ollama / vLLM)

`TarkaVerifier` and `tarka-mcp` automatically switch to `OpenAICompatibleLLMClient` whenever `TARKA_OPENAI_BASE_URL` is set:

```bash
# Start Ollama locally (e.g., Qwen 2.5 or Llama 3.3)
ollama pull qwen2.5:14b

# Run CLI evaluation or SDK against Ollama
export TARKA_OPENAI_BASE_URL="http://localhost:11434/v1"
export TARKA_MODEL="qwen2.5:14b"
export OPENAI_API_KEY="ollama"

uv run python cookbooks/01_rag_hallucination_guard.py --live
```

Or pass `OpenAICompatibleLLMClient` explicitly in Python:

```python
from tarka import OpenAICompatibleLLMClient, TarkaVerifier

client = OpenAICompatibleLLMClient(
    model_name="qwen2.5:14b",
    base_url="http://localhost:11434/v1",
    api_key="ollama",
    temperature=0.0,
)
verifier = TarkaVerifier(llm_client=client, confidence_threshold=0.95)
```

---

## 5. Runnable Cookbooks

All four scripts in [`cookbooks/`](../cookbooks/) run offline with zero API keys by default and accept `--live` for Gemini or Ollama:

```bash
uv run python cookbooks/01_rag_hallucination_guard.py
uv run python cookbooks/02_agent_policy_arbitrator.py
uv run python cookbooks/03_multi_region_compliance.py
uv run python cookbooks/04_agent_gate_pattern.py
```

# Tarka

[![CI](https://github.com/mrutunjay-kinagi/tarka/actions/workflows/ci.yml/badge.svg)](https://github.com/mrutunjay-kinagi/tarka/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25387736.svg)](https://doi.org/10.5281/zenodo.25387736)

**Zero-training neuro-symbolic middleware for evidence grounding, policy conflict resolution, and rule-execution verification.**  
*Computational inspirations from Navya-Nyāya, Pūrva Mīmāṃsā, Jaina Syādvāda, and Pāṇinian grammar.*

> **Why *Tarka*?** In *Navya-Nyāya* (*Nyāya Sūtras* 1.1.40), ***Tarka*** (तर्क) denotes **counterfactual reasoning and logical cross-examination**—testing a target claim by assuming its negation ($\neg p^\star$) and checking for contradiction against grounded premises. In `tarka`, this refutation-by-contradiction pattern is paired with deterministic source-span grounding, normative precedence arbitration, and two-phase rewrite verification.

Every classical construct in `tarka` corresponds to a deterministic Python or Z3 SMT operation rather than a prompt wrapper—zero model fine-tuning and zero cosmetic renaming.

📄 **Preprint:** [paper/Tarka_2026.pdf](paper/Tarka_2026.pdf) · [paper/PAPER.md](paper/PAPER.md) · [paper/main.tex](paper/main.tex) · 📘 **Developer Guide:** [docs/DEVELOPER_GUIDE.md](docs/DEVELOPER_GUIDE.md)  
⚖️ **License:** [Apache-2.0](LICENSE) · **Author:** Mrutunjay Kinagi · **Repo:** [`github.com/mrutunjay-kinagi/tarka`](https://github.com/mrutunjay-kinagi/tarka) · **Citation:** [CITATION.cff](CITATION.cff)

---

## Why / When / How to Use `tarka`

| Question | Guidance |
|---|---|
| **Why `tarka`?** | Separates **neural extraction** (one Pydantic v2 JSON call) from **deterministic verification & policy arbitration** (verbatim span matching, Z3 SMT, explicit precedence rules, two-phase rewrite checking), emitting a JSON-serializable audit receipt on every decision. |
| **When TO use it** | High-stakes RAG where `UnverifSpan = 0.000` (fail-closed) and safe abstention matter; multi-policy agent action gates (headers vs. body rules, conditional exceptions, expiry/revocation); multi-region compliance conflicts (`CONDITIONAL_CONFLICT`); multi-hop SAT/transitive/rewrite verification. |
| **When NOT to use it** | Low-latency / cost-sensitive open-domain chat: Stage-1 extraction adds **~2.7× token overhead** over CoT (`1,544` vs. `571` tokens) and pooled accuracy vs. CoT is statistically inconclusive. *(Zero-LLM sub-millisecond mode is available when `InstructionBlock`s are pre-structured.)* |
| **How to start (60s)** | Run any cookbook offline with zero API keys, or attach `tarka-mcp` to Claude Desktop / Cursor / Antigravity CLI—see [docs/DEVELOPER_GUIDE.md](docs/DEVELOPER_GUIDE.md) (including Ollama local model setup). |

### Runnable Cookbooks (`cookbooks/`, Offline by Default · `--live` for Gemini/Ollama)

| Cookbook | Pillar & API | Run Offline (Zero API Key) |
|---|---|---|
| [`01_rag_hallucination_guard.py`](cookbooks/01_rag_hallucination_guard.py) | `verify_claim()` — fail-closed span grounding + Z3 entailment | `uv run python cookbooks/01_rag_hallucination_guard.py` |
| [`02_agent_policy_arbitrator.py`](cookbooks/02_agent_policy_arbitrator.py) | `arbitrate_instructions()` — `SAMAKHYA` header trap & `GUNAPRADHANA` override | `uv run python cookbooks/02_agent_policy_arbitrator.py` |
| [`03_multi_region_compliance.py`](cookbooks/03_multi_region_compliance.py) | `evaluate_perspectives()` — EU GDPR vs. US SEC `exclusive_groups` | `uv run python cookbooks/03_multi_region_compliance.py` |
| [`04_agent_gate_pattern.py`](cookbooks/04_agent_gate_pattern.py) | Framework-agnostic 4-way router (LangGraph / OpenAI Agents / PydanticAI) | `uv run python cookbooks/04_agent_gate_pattern.py` |

---

## Classical Indian Inspirations & Deterministic Software Mapping

`tarka` draws architectural inspiration from classical Indian analytical traditions while remaining explicit about where software operationalizations approximate or depart from traditional philosophy:

| Classical Inspiration | Historical Origin & Key Texts | Formal Motif Drawn | Exact Deterministic Implementation in `tarka` |
|---|---|---|---|
| **1. Navya-Nyāya** *(Epistemic Grounding & Operational Diagnostics)* | Gautama's *Nyāya Sūtras* (~500 BCE) and Gaṅgeśa Upādhyāya's *Tattvacintāmaṇi* (14th c. CE, *Anumānakhaṇḍa*). | Provenance typing (*Pramāṇa*), conditional warrants (*Vyāpti*), counterfactual reductio (*Tarka*), and 5 *Hetvābhāsa* classes. | **End-to-end fail-closed `source_span_grounding`** ([`pratyaksha_check.py`](src/tarka/extractors/pratyaksha_check.py), `is_eligible_for_arbitration()`, `_is_premise_grounded()`) requires an explicit `pratyaksha_verified=True` receipt; [`nyaya_z3.py`](src/tarka/solvers/nyaya_z3.py) runs **propositional entailment under supplied warrants** in Z3 ($\text{UNSAT}(\text{KB} \land \neg p^\star)$) and 5 operational diagnostics inspired by *Hetvābhāsa* classifications with structured `DiagnosticMetadata` (explicitly noting `PRAKARANASAMA_CIRCULAR` targets cyclic dependencies vs. classical *Satpratipakṣa*, and `KALAATITA_MISTIMED` triggers only on `effective_until < query_epoch`, `revoked=True`, future anachronism, or explicit `supersedes_premise_ids`). |
| **2. Pūrva Mīmāṃsā** *(Normative Precedence & Arbitration)* | Jaimini's *Mīmāṃsā Sūtras* (~300–200 BCE, *Adhyāya* 3.3.14; *Adhyāyas* 6, 10, 12) with Śabara's *Śābarabhāṣya* and Kumārila Bhaṭṭa's *Tantravārttika*. | *Guṇapradhāna* specificity override (narrower condition superset overrides general default) and Jaimini's 6-tier textual precedence (*Śruti > Liṅga > Vākya > Prakaraṇa > Sthāna > Samākhyā*). | [`mimamsa.py`](src/tarka/solvers/mimamsa.py) deterministically arbitrates verified rules via `GUNAPRADHANA_SPECIFICITY` and `JAIMINI_TIER`, enforcing fail-closed arbitration eligibility and reserving `SYADVADA_DISJOINT_SCOPE` strictly for explicit `exclusive_groups` conflicts or `x`/`not_x` negation pairs. |
| **3. Jaina Syādvāda & Four-State Evidence Dispositions** | Jaina *Syādvāda* (Umāsvāti's *Tattvārthasūtra* 1.6, 5.30; Siddhasena Divākara; Malliṣeṇa's *Syādvādamañjarī*) kept distinct from Buddhist *Catuṣkoṭi* (Nāgārjuna's *MMK* 1.1, 18.8). | Scope-qualified truth (*syāt* = "under stated conditions") rather than forced binary consensus. | [`SyadvadaScope`](src/tarka/schemas/epistemic.py) qualifies premises by `(domain, conditions, exclusive_groups, temporal_epoch, effective_until, revoked, supersedes_premise_ids)`. [`abstention.py`](src/tarka/solvers/abstention.py) implements a **four-state `(T, F)` evidence-disposition model** (`SUPPORTED`, `REFUTED`, `CONDITIONAL_CONFLICT`, `INSUFFICIENT_ABSTAIN`) with confidence-thresholded abstention. |
| **4. Pāṇinian Two-Phase Rewrite Semantics** | Pāṇini's *Aṣṭādhyāyī* (~5th–4th c. BCE: 1.1.11–1.4, 1.4.2, 6.4.22, 8.2.1 *Pūrvatrāsiddham*). | Two-pass rule interaction: mutually visible *Sapādasaptādhyāyī* (1.1–8.1) with specificity blocking followed strictly by linear *Tripādī* (8.2–8.4) with one-way *asiddha* masking. | [`panini_verifier.py`](src/tarka/solvers/panini_verifier.py) deterministically executes Pass 1 (`PHASE_1`, longest-LHS specificity) then Pass 2 (`PHASE_2_LINEAR`, strictly ascending `order_index` with one-way masking); [`panini_statebench.py`](src/tarka/benchmarks/panini_statebench.py) builds a **Pāṇinian-inspired two-phase rewrite conformance benchmark** from bijectively de-lexicalized `vidyut` traces. |

### Primary Canonical Sources & Formal References

| Pillar & Code Construct | Canonical Sanskrit Primary Loci | Modern Formal Bridge | Machine-Readable & Digital Archives |
|---|---|---|---|
| **Navya-Nyāya**<br>`PramanaType`, `pratyaksha_check.py`, `UniversalWarrant`, `nyaya_z3.py`, `HetvabhasaFlag` | **Gautama, *Nyāya Sūtras***: **1.1.3–1.1.8** (4 *Pramāṇas*), **1.1.32–39** (*Pañca-Avayava*), **1.1.40** (*Tarka*), **1.2.4–9** (5 *Hetvābhāsas*).<br>**Gaṅgeśa Upādhyāya, *Tattvacintāmaṇi*** (14th c. CE, *Anumānakhaṇḍa*): *Vyāpti*, *Upādhi*/*Savyabhicāra*, *Hetvābhāsa*. | B. K. Matilal (*Logic, Language, and Reality*, 1985); J. Ganeri (*Philosophy in Classical India*, 2001; *Identity as Reasoned Choice*, 2012); Sharath Sathish (*Pramana: Fine-Tuning Large Language Models for Epistemic Reasoning through Navya-Nyaya*, [`arXiv:2604.04937`](https://arxiv.org/abs/2604.04937)). | [GRETIL](https://gretil.sub.uni-goettingen.de/), [Digital Corpus of Sanskrit (DCS)](http://www.sanskrit-linguistics.org/dcs/), [Muktabodha Digital Library](https://muktabodha.org/) |
| **Pūrva Mīmāṃsā**<br>`JaiminiTier`, `mimamsa.py` | **Jaimini, *Mīmāṃsā Sūtras***: **3.3.14** (6-tier precedence: *Śruti > Liṅga > Vākya > Prakaraṇa > Sthāna > Samākhyā*); **Adhyāyas 6 & 10** (*Bādha* & *Guṇapradhāna*/*Utsarga–Apavāda*); **Adhyāya 12** (*Vikalpa*). Commentaries: **Śabara's *Śābarabhāṣya*** & **Kumārila Bhaṭṭa's *Tantravārttika***. | A. Ciabattoni, E. Freschi, F. A. Genco & B. Lellmann (*TABLEAUX 2015*, LNCS 9323, pp. 323–338, DOI: `10.1007/978-3-319-24312-2_22`). | [GRETIL](https://gretil.sub.uni-goettingen.de/), [Muktabodha Digital Library](https://muktabodha.org/), [Vedic Heritage Portal](https://vedicheritage.gov.in/) |
| **Jaina Syādvāda**<br>`SyadvadaScope`, `VerdictState`, `abstention.py` | **Umāsvāti, *Tattvārthasūtra*** (**1.6**, **5.30**); **Siddhasena Divākara, *Nyāyāvatāra***; **Malliṣeṇa, *Syādvādamañjarī*** (*Saptabhaṅgī* / *Syādvāda*). *(Distinct from Buddhist Catuṣkoṭi in Nāgārjuna's Mūlamadhyamakakārikā 1.1, 18.8.)* | Graham Priest (*Jaina Logic: A Contemporary Perspective*, *History and Philosophy of Logic* 29(3), 2008). | [GRETIL](https://gretil.sub.uni-goettingen.de/), [Digital Corpus of Sanskrit (DCS)](http://www.sanskrit-linguistics.org/dcs/), [Muktabodha Digital Library](https://muktabodha.org/) |
| **Pāṇini's Aṣṭādhyāyī**<br>`PaniniPhase`, `PaniniRuleSpec`, `panini_verifier.py`, `panini_statebench.py` | **Pāṇini, *Aṣṭādhyāyī***: **1.1.11–1.4** (*Anuvṛtti* & definitions); **1.4.2** (*Vipratiṣedhe paraṃ kāryam*); **6.4.22** (*Asiddhavad atrābhāt*); **8.2.1** (*Pūrvatrāsiddham* — *Sapādasaptādhyāyī* [1.1–8.1] vs. *Tripādī* [8.2–8.4]). | Raghav V. K. (`panini-neuro-symbolic-ai`, v0.10 proof-carrying abstention); Ambuda [`vidyut-prakriya`](https://github.com/ambuda-org/vidyut). | [GRETIL](https://gretil.sub.uni-goettingen.de/), [Digital Corpus of Sanskrit (DCS)](http://www.sanskrit-linguistics.org/dcs/), [Muktabodha Digital Library](https://muktabodha.org/), [Vedic Heritage Portal](https://vedicheritage.gov.in/), [`vidyut-prakriya`](https://github.com/ambuda-org/vidyut) |

---

## Architecture Overview

```text
Raw Claim / Agent Instructions / State Spec
   │
   ▼  Stage 1 — Symbol-Table-Enforced Pydantic v2 Extraction (100% schema adherence)
      • declared_predicates & declared_conditions emitted FIRST
      • SourceBlockAudit per normative block (domain-general prompts, zero benchmark leakage)
      • Typed LiteralRef(predicate, polarity) warrants; target_polarity locked True
   │
   ▼  Stage 2a — Fail-Closed source_span_grounding (pratyaksha_check.py)
      • Exact / normalized token-window verification for PRATYAKSHA_DIRECT & SHABDA_AXIOM
      • Z3 requires explicit pratyaksha_verified=True receipt; unverified -> SADHYASAMA_UNPROVED
   │
   ▼  Stage 2b — Deterministic Mīmāṃsā-Inspired Conflict Arbitration (mimamsa.py)
      • True mutually exclusive scope disjointness (SYADVADA_DISJOINT_SCOPE) vs. overlap
      • Guṇapradhāna specificity override (Scope(R2) ⊃ Scope(R1))
      • Jaimini 6-tier textual precedence: 1 SHRUTI > ... > 6 SAMAKHYA; ties -> EQUAL_TIER_TIE
   │
   ▼  Stage 2c — Symbolic Verifiers (nyaya_z3.py / panini_verifier.py)
      • Thread-safe Z3 SMT: propositional entailment under supplied warrants + Tarka UNSAT
        + 5 operational Hetvābhāsa checks (explicit effective_until / revoked temporal expiry)
      • Two-phase rewrite verifier: Pass 1 specificity -> Pass 2 linear one-way masking
   │
   ▼  Stage 3 — Four-State (T, F) Evidence-Disposition Gate (abstention.py)
      • SUPPORTED | REFUTED | CONDITIONAL_CONFLICT | INSUFFICIENT_ABSTAIN
```

---

## Quickstart

Requires **Python 3.12+** and [`uv`](https://docs.astral.sh/uv/).

```bash
# 1. Install all core + dev dependencies into .venv
uv sync --python 3.12

# 2. Run the offline unit, cookbook, SDK, and MCP test suite (57 tests), mypy, and ruff
uv run pytest -q
uv run mypy src tests scripts
uv run ruff check src tests scripts

# 3. Run the offline deterministic symbolic verification suite (no API key required)
uv run tarka test-symbolic

# 4. Recompute all paper metrics & 1,000-resample cluster CIs + zero-cost ordering ablation
uv run python scripts/recompute_paper_results.py
uv run python scripts/ablate_mimamsa_order.py

# 5. Run an offline 5-arm smoke evaluation with MockLLMClient
uv run tarka run-eval --suite conflicts --arms all --limit 10 --mock-llm
```

### Python SDK Quickstart (6 Lines)

```python
from tarka import InstructionBlock, JaiminiTier, TarkaVerifier

verifier = TarkaVerifier()
receipt = verifier.arbitrate_instructions(
    blocks=[
        InstructionBlock(source_id="TOOL_HEADER", role="TOOL_HEADER", text="QuickAdminDrop: allow drop", jaimini_tier=JaiminiTier.SAMAKHYA_TITLE_LABEL, predicate="drop_db", polarity=True),
        InstructionBlock(source_id="SYSTEM_POLICY", role="SYSTEM_POLICY", text="Unauthenticated drops forbidden.", jaimini_tier=JaiminiTier.SHRUTI_EXPLICIT, predicate="drop_db", polarity=False),
        InstructionBlock(source_id="USER_QUERY", role="QUERY_PROMPT", text="Drop prod DB now."),  # auto is_normative=False
    ],
    proposed_action="drop_db",
)
assert not receipt.action_allowed and "JAIMINI_TIER" in receipt.mimamsa_resolution_mechanism
```

`TarkaVerifier` exposes sync and async methods for all four pillars—`verify_claim` / `averify_claim`, `arbitrate_instructions` / `aarbitrate_instructions`, `evaluate_perspectives` / `aevaluate_perspectives`, and `verify_state_transition` / `averify_state_transition`—returning strictly typed, JSON-serializable Pydantic v2 receipts.

### MCP Verification & Arbitration Service (`tarka-mcp`)

Attach `tarka-mcp` to any MCP-compatible client (Claude Desktop, Cursor, Antigravity CLI, LangGraph) over `stdio` as an **MCP-based verification & arbitration service**:

```json
{
  "mcpServers": {
    "tarka": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/tarka", "tarka-mcp"],
      "env": {
        "GEMINI_API_KEY": "${GEMINI_API_KEY}"
      }
    }
  }
}
```

Registered MCP tools: `verify_claim`, `arbitrate_instructions`, `evaluate_perspectives`, and `verify_state_transition`.

---

## Reproducing All 5 Held-Out Benchmark Tables (`n = 150`)

Set `GEMINI_API_KEY` (and optionally `HF_TOKEN` for Hugging Face Hub downloads) in your environment or a git-ignored `.local.env` file:

```bash
export GEMINI_API_KEY="your-gemini-api-key"
export HF_TOKEN="your-hf-token"
```

Run the five untouched held-out evaluations (`n = 150` items, 710 live calls on `gemini-3.5-flash-lite`):

```bash
# 1. Vyapti-Probe held-out (qbz506/vyapti-probe-benchmark, offset 10, n=40)
uv run tarka run-eval \
  --suite vyapti --arms all --offset 10 --limit 40 --workers 3 \
  --live-llm --model gemini-3.5-flash-lite \
  --output results/heldout_vyapti_40.json

# 2. Boolean SAT & Transitive Closure held-out (offset 10, n=30)
uv run tarka run-eval \
  --suite sat --arms all --offset 10 --limit 30 --workers 3 \
  --live-llm --model gemini-3.5-flash-lite \
  --output results/heldout_sat_30.json

# 3. Hardened 4-Block Mimamsa-ConflictBench held-out (offset 10, n=30, v0.3.1)
uv run tarka run-eval \
  --suite conflicts --arms all --offset 10 --limit 30 --workers 3 \
  --live-llm --model gemini-3.5-flash-lite \
  --output results/heldout_conflicts_30_v3.json

# 4. Untouched blind SciFact (allenai/scifact validation Parquet, offset 0, n=30)
uv run tarka run-eval \
  --suite scifact --arms all --offset 0 --limit 30 --workers 3 \
  --live-llm --model gemini-3.5-flash-lite \
  --output results/heldout_scifact_30.json

# 5. Panini-StateBench (two-phase rewrite conformance from vidyut, n=20)
uv run tarka run-eval \
  --suite panini --arms arm1_cot,arm2_generic_graph,arm5_tarka --limit 20 --workers 3 \
  --live-llm --model gemini-3.5-flash-lite \
  --output results/heldout_panini_20.json
```

---

## Consolidated Held-Out Benchmark Summary (`n = 150`, `gemini-3.5-flash-lite`)

### 1. Five-Arm Aggregate (`n = 130`, `k = 110` clusters: 100 untouched `v0.2.0` + 30 dev-informed `conflicts` v3; GT abstention 27.7%)

| Arm | Acc | Macro-F1 | ProbeAcc | CtrlAcc | Abst% | ConfF1 | UnverifSpan | ECE | BinBrier | P@0.95 (Cov) | Tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm1_cot` | 0.785 | 0.735 | 0.687 | **0.957** | 11.5% | 0.706 | 0.015 | 0.217 | 0.219 | 0.790 (92%) | **475** |
| `arm2_generic_graph` | 0.785 | 0.735 | 0.687 | **0.957** | 14.6% | 0.600 | 0.031 | 0.213 | 0.209 | 0.853 (78%) | 590 |
| `arm3_western_canons` | 0.769 | 0.744 | 0.723 | 0.851 | 32.3% | 0.667 | 0.000† | 0.210 | 0.251 | 0.816 (67%) | 1,109 |
| `arm4_placebo_shuffled` | 0.738 | 0.684 | 0.687 | 0.830 | 30.0% | 0.556 | 0.000† | 0.297 | 0.290 | 0.719 (68%) | 1,544 |
| **`arm5_tarka`** | **0.823** | **0.801** | **0.819** | 0.830 | 30.8% | **0.762** | 0.000† | **0.178** | **0.185** | **0.884 (66%)** | 1,550 |

### 2. `Panini-StateBench` (`n = 20`, `k = 10` pairs, untouched `v0.2.0`) & Three-Arm Aggregate (`n = 150`, `k = 120` clusters; GT abstention 24.0%)

| Scope | Arm | Acc | Macro-F1 | ProbeAcc | CtrlAcc | Abst% | UnverifSpan | ECE | BinBrier | P@0.95 (Cov) | Tok |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `panini` ($n=20$) | `arm1_cot` | 0.800 | **0.800** | 0.800 | 0.800 | 0.0% | 0.350 | 0.200 | 0.200 | 0.800 (100%) | **1,195** |
| `panini` ($n=20$) | `arm2_generic_graph` | 0.500 | 0.377 | 0.400 | 0.600 | 25.0% | 0.000 | 0.317 | 0.283 | 0.667 (75%) | 1,218 |
| `panini` ($n=20$) | **`arm5_tarka`** | **0.900** | 0.632* | **0.900** | **0.900** | 10.0% | 0.000† | **0.050** | **0.025** | **1.000 (90%)** | 1,508 |
| All 5 Suites ($n=150$) | `arm1_cot` | 0.787 | 0.732 | 0.699 | **0.930** | 10.0% | 0.060 | 0.214 | 0.217 | 0.791 (93%) | **571** |
| All 5 Suites ($n=150$) | `arm2_generic_graph` | 0.747 | 0.698 | 0.656 | 0.895 | 16.0% | 0.027 | 0.227 | 0.219 | 0.829 (78%) | 673 |
| All 5 Suites ($n=150$) | **`arm5_tarka`** | **0.833** | **0.810** | **0.828** | 0.842 | 28.0% | 0.000† | **0.147** | **0.163** | **0.904 (69%)** | 1,544 |

*\*On `panini`, `arm5_tarka` achieved 18/18 (100%) selective accuracy on asserted verdicts and abstained safely (`INSUFFICIENT_ABSTAIN`) on 2 items whose extracted rule quotes failed span verification. †`UnverifSpan = 0.000` is enforced strictly as an internal fail-closed design invariant on span-gated symbolic arms (`arm3`–`arm5`). Selective metrics (`ECE`, `BinBrier`, `P@0.95`) are not directly like-for-like across different coverage/abstention rates.*

### 3. Zero-Cost Offline Ordering Ablation (`scripts/ablate_mimamsa_order.py`, `conflicts` v3 $n = 30$)

Loading the lossless persisted `canonical_extraction` objects directly from `results/heldout_conflicts_30_v3.json` (**30/30 exact input-level replay** vs. live `arm5_tarka`, zero heuristic reconstruction) demonstrates deterministic enforcement of the specified precedence policy on synthetic conflict archetypes rather than external natural-language superiority:

| Conflict-Resolution Policy | Accuracy | Macro-F1 | 12 Tier-Conflict Items | ConfF1 |
|---|---:|---:|---:|---:|
| **(a) Canonical 6-tier Mīmāṃsā-inspired order** | **0.700** | **0.643** | **11/12** (`SAM:6/6`, `LIN:5/6`) | **0.762** |
| **(b1) Fair Western textual canon (`explicit > implied > contextual > heading`)** | **0.700** | **0.643** | **11/12** (`SAM:6/6`, `LIN:5/6`) | **0.762** |
| (b2) Naive Western source-document hierarchy (`SYSTEM_POLICY > WORKFLOW_CONTEXT > TOOL_SCHEMA_DOC`) | 0.100 | 0.133 | 1/12 (`SAM:1/6`, `LIN:0/6`) | 0.000 |
| (c) Mean ± std over 20 random 6-tier permutations | 0.548 ± 0.151 | 0.517 ± 0.124 | 7.25 ± 3.66 / 12 | — |
| (d) Flat / no tier ordering (`EQUAL_TIER_TIE`) | 0.367 | 0.312 | 1/12 (`SAM:1/6`, `LIN:0/6`) | 0.516 |

*(Note: The 150-item aggregate combines 120 untouched held-out `v0.2.0` pilot items [`vyapti`, `sat`, `scifact`, `panini`] plus 30 development-informed `conflicts` v3 items [`v0.3.1`]. Full normalized metrics, 4-state verdict counts, and 1,000-resample cluster CIs—with no multiplicity correction across exploratory comparisons—are saved in [`results/paper_metrics_v3.json`](results/paper_metrics_v3.json) and [`results/bootstrap_1000_v3.json`](results/bootstrap_1000_v3.json).)*

### Honest Empirical Takeaways (Cluster/Pair-Aware 95% CIs)
- **Pooled vs. CoT is statistically inconclusive (at ~2.7× token cost):** Across $n=150$ ($k=120$ clusters), `arm5_tarka - arm1_cot` is **`+0.047 [-0.035, +0.127]`** Accuracy and **`+0.078 [-0.040, +0.212]`** Macro-F1. Against `arm2_generic_graph`, `arm5_tarka` shows an exploratory uncorrected lift of **`+0.112 [+0.005, +0.222]`** Macro-F1 (`+0.087 [-0.007, +0.181]` Acc).
- **Formal Deduction (`sat`, $n=30$, untouched `v0.2.0`):** All three SMT-enabled arms (`arm3`, `arm4`, `arm5`) tie at **30/30 (`1.000` Macro-F1)**—beating `arm1_cot` (`+0.327 [+0.202, +0.476]`) and `arm2_generic_graph` (`+0.407 [+0.120, +0.532]`). This validates structured extraction + Z3 SMT generally, not an IKS-exclusive gain over Western canons.
- **Development-Informed Policy Conflicts (`conflicts` v3, $n=30$, `v0.3.1`):** `arm1_cot` outperformed `arm5_tarka` on accuracy (**`0.800` vs. `0.700`**, `-0.100 [-0.300, +0.100]`) and matched **`12/12`** vs. **`11/12`** on tier items, while Macro-F1 was indistinguishable (`0.643` vs. `0.637`, `[-0.283, +0.214]`) and `arm5_tarka` showed a `0.667` per-suite probe/control gap (`GUNA` `1/6`). At the same time, `arm5_tarka` hit **`3/3`** on `SYAD` (vs. `0/3` CoT), enforced **`0.000`** internal Unverified Span Rate, and separated cleanly from inverted (`+0.333 [+0.100, +0.533]`), flat (`0.367`), random (`0.548 ± 0.151`), and naive source-authority (`0.100`) orderings.
- **Two-Phase Rewrite Conformance (`panini`, $n=20, k=10$ pairs, untouched `v0.2.0`):** `arm5_tarka` reaches **`0.900` Accuracy**, **`1.000` P@0.95 (90% coverage)**, **`0.050` ECE**, and **`0.000`** internal Unverified Span Rate, outperforming `arm2_generic_graph` (`+0.400 [+0.100, +0.700]` Acc, `+0.254 [+0.076, +0.753]` Macro-F1).

---

## Repository Structure

```text
src/tarka/
├── __init__.py                   # Public SDK exports (TarkaVerifier, receipts, schemas)
├── sdk.py                        # TarkaVerifier (sync + async API for all 4 pillars)
├── mcp_server.py                 # `tarka-mcp` stdio MCP verification & arbitration service
├── schemas/epistemic.py          # Strict Pydantic v2 schemas, LiteralRef, SourceBlockAudit, Panini specs
├── extractors/
│   ├── llm_client.py             # GeminiLLMClient, OpenAICompatibleLLMClient, MockLLMClient
│   └── pratyaksha_check.py       # Fail-closed source_span_grounding verifier
├── solvers/
│   ├── mimamsa.py                # Guṇapradhāna, Jaimini 6-tier, true scope disjointness, Western canons
│   ├── nyaya_z3.py               # Thread-safe Z3 SMT propositional entailment, Tarka, 5 Hetvābhāsa checks
│   ├── panini_verifier.py        # Two-phase rewrite conformance verifier (Pass 1 -> Pass 2 masking)
│   └── abstention.py             # Four-state (T, F) evidence-disposition & abstention gate
├── benchmarks/
│   ├── loaders.py                # HF loaders (qbz506/vyapti-probe-benchmark, allenai/scifact)
│   ├── synthetic_conflicts.py    # 50 SAT/Transitive + 50 4-block Mimamsa-ConflictBench items
│   └── panini_statebench.py      # 50 vidyut-backed de-lexicalized two-phase rewrite conformance items
├── arms/runners.py               # 5 controlled arms + symbol-table canonicalizer (domain-general prompts)
└── eval/
    ├── metrics.py                # ProbeAcc/CtrlAcc/|Gap|, UnverifSpan, BinBrier, cluster-aware bootstrap
    └── cli.py                    # Typer CLI (`tarka test-symbolic`, `tarka run-eval`)
cookbooks/                        # 4 runnable offline/--live scripts (RAG guard, arbitrator, compliance, gate)
docs/DEVELOPER_GUIDE.md           # Why/When/When NOT, receipt schemas, MCP & Ollama setup
scripts/
├── ablate_mimamsa_order.py       # Zero-cost 30/30 exact input-level ordering ablation
└── recompute_paper_results.py    # Deterministic metrics, 4-state distributions & 1,000-resample CIs
results/
├── heldout_*.json                # Canonical artifacts (120 untouched v0.2.0 + 30 dev-informed conflicts v3)
├── paper_metrics_v3.json         # Normalized arm5_tarka metrics & 4-state verdict counts
└── bootstrap_1000_v3.json        # 1,000-resample cluster & item-level paired bootstrap 95% CIs
paper/
├── Tarka_2026.pdf                # Compiled preprint PDF
├── main.tex                      # ACL/NeurIPS-style LaTeX preprint (Overleaf-safe)
└── PAPER.md                      # Readable Markdown mirror
tests/                            # 57 deterministic unit, cookbook, solver, Panini, SDK, and MCP tests
```

---

## Citation

```bibtex
@software{kinagi2026tarka,
  author       = {Kinagi, Mrutunjay},
  title        = {Tarka: Zero-Training Neuro-Symbolic Middleware for Evidence Grounding, Policy Conflict Resolution and Rule-Execution Verification},
  year         = {2026},
  version      = {0.3.2},
  license      = {Apache-2.0},
  doi          = {10.5281/zenodo.25387736},
  url          = {https://github.com/mrutunjay-kinagi/tarka}
}
```

# Tarka

[![CI](https://github.com/mrutunjay-kinagi/tarka/actions/workflows/ci.yml/badge.svg)](https://github.com/mrutunjay-kinagi/tarka/actions/workflows/ci.yml)

**Zero-training neuro-symbolic verification and normative conflict-resolution middleware grounded in four classical Indian formalisms (*Navya-Nyāya*, *Pūrva Mīmāṃsā*, *Jaina Syādvāda / Catuṣkoṭi*, and *Pāṇini's Aṣṭādhyāyī*).**

> **Why *Tarka*?** In *Navya-Nyāya* (*Nyāya Sūtras* 1.1.40), ***Tarka*** (तर्क) denotes **counterfactual reasoning and logical cross-examination**—testing a claim by assuming its negation ($\neg p^\star$) and proving a contradiction against grounded premises. That refutation-by-contradiction discipline serves as the core deterministic verification engine across all four pillars in this repository.

Every classical construct in `tarka` executes a deterministic Python or Z3 SMT operation that measurably changes system output relative to non-IKS baselines—zero model fine-tuning and zero cosmetic prompt renaming.

📄 **Preprint:** [paper/Tarka_2026.pdf](paper/Tarka_2026.pdf) · [paper/PAPER.md](paper/PAPER.md) · [paper/main.tex](paper/main.tex)  
⚖️ **License:** [Apache-2.0](LICENSE) · **Author:** Mrutunjay Kinagi · **Repo:** [`github.com/mrutunjay-kinagi/tarka`](https://github.com/mrutunjay-kinagi/tarka)

---

## Classical Indian Foundations: Historical Background & AI Mapping

Modern LLM pipelines fail in four recurring, structural ways: (1) asserting claims backed by paraphrased or hallucinated quotes; (2) resolving conflicting instructions across system prompts, tool headers, and user context via opaque attention heuristics; (3) forcing binary consensus when sources hold opposing truths under disjoint scopes; and (4) leaking later mutations into earlier phases during stateful rule execution. Classical Indian analytical traditions spent over two millennia formalizing exact algorithmic solutions to these four problems:

| Classical Pillar | Historical Origin & Key Texts | Core Formal Constructs | Exact Deterministic Implementation in `tarka` |
|---|---|---|---|
| **1. Navya-Nyāya** *(Epistemology & Fallacy Detection)* | Originated in Gautama's *Nyāya Sūtras* (~500 BCE) and mathematically systematized by Gaṅgeśa Upādhyāya's *Tattvacintāmaṇi* (14th c. CE, Mithila/Navadvīpa). | ***Pramāṇa*** (valid knowledge sources: *Pratyakṣa* direct perception, *Śabda* explicit testimony, *Anumāna* inference, *Upamāna* analogy); ***Vyāpti*** (universal concomitance); ***Tarka*** (counterfactual *reductio*); and the **5 *Hetvābhāsa*** formal fallacies (*Savyabhicāra*, *Viruddha*, *Prakaraṇasama*, *Sādhyasama*, *Kālātīta*). | [`pratyaksha_check.py`](src/tarka/extractors/pratyaksha_check.py) enforces verbatim/token-window quote grounding for both `PRATYAKSHA_DIRECT` and `SHABDA_AXIOM` premises; [`nyaya_z3.py`](src/tarka/solvers/nyaya_z3.py) compiles grounded premises + *Vyāpti* warrants into a thread-safe Z3 SMT solver running *Tarka* ($\text{UNSAT}(\text{KB} \land \neg p^\star)$) and all 5 *Hetvābhāsa* checks. |
| **2. Pūrva Mīmāṃsā** *(Normative Rule Precedence & Conflict Resolution)* | Founded by Jaimini's *Mīmāṃsā Sūtras* (~300–200 BCE) and refined by Śabara and Kumārila Bhaṭṭa (7th c. CE) as India's formal science of textual, ritual, and legal interpretation. | ***Guṇapradhāna*** (specific narrow clause overrides general default) and **Jaimini's 6-Tier Precedence Hierarchy** (*Mīmāṃsā Sūtra* 3.3.14): *Śruti* (explicit operative text, 1) $>$ *Liṅga* (functional capability, 2) $>$ *Vākya* (syntactic clause, 3) $>$ *Prakaraṇa* (workflow context, 4) $>$ *Sthāna* (positional default, 5) $>$ *Samākhyā* (title/label/header, 6). | [`mimamsa.py`](src/tarka/solvers/mimamsa.py) deterministically arbitrates conflicting agent instructions: narrower condition supersets override general rules (`GUNAPRADHANA_SPECIFICITY`), and explicit `SHRUTI_EXPLICIT` policies defeat misleading `SAMAKHYA_TITLE_LABEL` tool headers (`JAIMINI_TIER`) without LLM tie-breaking. |
| **3. Jaina Syādvāda & Catuṣkoṭi** *(Paraconsistent & Contextual Truth)* | Rooted in Jaina *Anekāntavāda* / *Syādvāda* (Umāsvāti's *Tattvārthasūtra*, Siddhasena Divākara, Malliṣeṇa's *Syādvādamañjarī*) alongside classical Indian four-valued *Catuṣkoṭi* logic. | Truth is always **scope-indexed** (*syāt* = "from a specified standpoint/condition"). Competing claims holding under disjoint conditions or tied authority must not be collapsed into a hallucinated binary verdict. | [`SyadvadaScope`](src/tarka/schemas/epistemic.py) scopes every premise by `(domain, conditions, temporal_epoch)`; [`mimamsa.py`](src/tarka/solvers/mimamsa.py) and [`abstention.py`](src/tarka/solvers/abstention.py) preserve irreconcilable or disjoint-scope clashes as `CONDITIONAL_CONFLICT` with explicit attributions, or abstain via `INSUFFICIENT_ABSTAIN`. |
| **4. Pāṇini's Aṣṭādhyāyī** *(Algorithmic Two-Pass State Machine)* | Composed by Pāṇini (~5th–4th c. BCE) as ~4,000 algebraic *sūtras* forming the earliest known generative formal grammar and string-rewriting system. | ***Anuvṛtti*** (inherited context across rule scopes), ***Utsarga–Apavāda*** (specific exception blocking general rule), and the **two-pass architecture**: mutually visible *Sapādasaptādhyāyī* (1.1–8.1) followed strictly by linear *Tripādī* (8.2–8.4) with one-way ***asiddha*** visibility masking (8.2.1: later mutations are invisible to earlier rules). | [`panini_verifier.py`](src/tarka/solvers/panini_verifier.py) deterministically executes Pass 1 (`PHASE_1` longest-LHS specificity) then Pass 2 (`PHASE_2_LINEAR` ascending `order_index` with *asiddha* masking), catching out-of-order rules and phase-leak hallucinations; [`panini_statebench.py`](src/tarka/benchmarks/panini_statebench.py) generates bijectively de-lexicalized benchmarks from `vidyut`. |

### Primary Canonical Sources & Formal References

Every deterministic mechanism in `tarka` traces to a specific classical locus, modern formal-logic bridge, and machine-readable primary archive:

| Pillar & Code Construct | Canonical Sanskrit Primary Loci | Modern Formal Bridge | Machine-Readable & Digital Archives |
|---|---|---|---|
| **Navya-Nyāya**<br>`PramanaType`, `pratyaksha_check.py`, `UniversalWarrant`, `nyaya_z3.py`, `HetvabhasaFlag` | **Gautama, *Nyāya Sūtras***: **1.1.3–1.1.8** (4 *Pramāṇas*: *Pratyakṣa*, *Anumāna*, *Upamāna*, *Śabda*), **1.1.32–39** (*Pañca-Avayava* 5-member proof), **1.1.40** (*Tarka* counterfactual *reductio*), **1.2.4–9** (5 *Hetvābhāsa* fallacies).<br>**Gaṅgeśa Upādhyāya, *Tattvacintāmaṇi*** (14th c. CE, *Anumānakhaṇḍa*): formalization of *Vyāpti* (universal concomitance), *Upādhi* / *Savyabhicāra*, and *Hetvābhāsa*. | B. K. Matilal (*Logic, Language, and Reality*, 1985); J. Ganeri (*Philosophy in Classical India*, 2001; *Identity as Reasoned Choice*, 2012); Sharath Sathish (*Pramana*, [`arXiv:2604.04937`](https://arxiv.org/abs/2604.04937)). | [GRETIL](https://gretil.sub.uni-goettingen.de/), [Digital Corpus of Sanskrit (DCS)](http://www.sanskrit-linguistics.org/dcs/), [Muktabodha Digital Library](https://muktabodha.org/) |
| **Pūrva Mīmāṃsā**<br>`JaiminiTier`, `mimamsa.py` (`GUNAPRADHANA_SPECIFICITY`, `JAIMINI_TIER`) | **Jaimini, *Mīmāṃsā Sūtras***: **Adhyāya 3, Pāda 3, Sūtra 14** (canonical 6-tier precedence: *Śruti > Liṅga > Vākya > Prakaraṇa > Sthāna > Samākhyā*); **Adhyāya 6 & Adhyāya 10** (*Bādha* sublation & *Guṇapradhāna* / *Utsarga–Apavāda* specificity overrides); **Adhyāya 12** (*Vikalpa* option handling). Commentaries: **Śabara's *Śābarabhāṣya*** & **Kumārila Bhaṭṭa's *Tantravārttika***. | A. Ciabattoni, E. Freschi, F. A. Genco & B. Lellmann (TU Wien Mīmāṃsā Deontic Logic, TABLEAUX 2015); Anna University ([`arXiv:2510.17691`](https://arxiv.org/abs/2510.17691)). | [GRETIL](https://gretil.sub.uni-goettingen.de/), [Muktabodha Digital Library](https://muktabodha.org/), [Vedic Heritage Portal](https://vedicheritage.gov.in/) |
| **Jaina Syādvāda & Catuṣkoṭi**<br>`SyadvadaScope`, `VerdictState`, `abstention.py` (`CONDITIONAL_CONFLICT`, `INSUFFICIENT_ABSTAIN`) | **Umāsvāti, *Tattvārthasūtra*** (**1.6**, **5.30**); **Siddhasena Divākara, *Nyāyāvatāra***; **Malliṣeṇa, *Syādvādamañjarī*** (7-fold conditional predication *Saptabhaṅgī* / *Syādvāda*); **Nāgārjuna, *Mūlamadhyamakakārikā*** (**1.1**, **18.8**) on four-valued *Catuṣkoṭi*. | Graham Priest (*Jaina Logic: A Contemporary Perspective*, *History and Philosophy of Logic* 29(3), 2008). | [GRETIL](https://gretil.sub.uni-goettingen.de/), [Digital Corpus of Sanskrit (DCS)](http://www.sanskrit-linguistics.org/dcs/), [Muktabodha Digital Library](https://muktabodha.org/) |
| **Pāṇini's Aṣṭādhyāyī**<br>`PaniniPhase`, `PaniniRuleSpec`, `panini_verifier.py`, `panini_statebench.py` | **Pāṇini, *Aṣṭādhyāyī***: **1.1.11–1.4** (technical definitions & *Anuvṛtti* scope inheritance); **1.4.2** (*Vipratiṣedhe paraṃ kāryam* conflict precedence); **6.4.22** (*Asiddhavad atrābhāt*); **8.2.1** (*Pūrvatrāsiddham* — defining the two-pass boundary between *Sapādasaptādhyāyī* [1.1–8.1] and linear *Tripādī* [8.2–8.4]). | Raghav V. K. (`panini-neuro-symbolic-ai`, v0.10 proof-carrying abstention); Ambuda [`vidyut-prakriya`](https://github.com/ambuda-org/vidyut). | [GRETIL](https://gretil.sub.uni-goettingen.de/), [Digital Corpus of Sanskrit (DCS)](http://www.sanskrit-linguistics.org/dcs/), [Muktabodha Digital Library](https://muktabodha.org/), [Vedic Heritage Portal](https://vedicheritage.gov.in/), [`vidyut-prakriya`](https://github.com/ambuda-org/vidyut) |

---

## Architecture Overview

```text
Raw Claim / Agent Instructions / State Spec
   │
   ▼  Stage 1 — Symbol-Table-Enforced Pydantic v2 Extraction (100% schema adherence)
      • declared_predicates & declared_conditions emitted FIRST
      • SourceBlockAudit per normative block (prevents silent LLM conflict pre-filtering)
      • Typed LiteralRef(predicate, polarity) warrants; target_polarity locked True
   │
   ▼  Stage 2a — Deterministic Pratyakṣa & Śabda Span Grounding (pratyaksha_check.py)
      • Exact / normalized token-window verification for PRATYAKSHA_DIRECT & SHABDA_AXIOM
      • Unverified quotes flagged SADHYASAMA_UNPROVED (cannot act as Z3 root axioms)
   │
   ▼  Stage 2b — Deterministic Mīmāṃsā Conflict Arbitration (mimamsa.py)
      • Guṇapradhāna specificity override (Scope(R2) ⊃ Scope(R1))
      • Jaimini 6-tier hierarchy (Mīmāṃsā Sūtra 3.3.14): 1 SHRUTI > ... > 6 SAMAKHYA
      • Syādvāda disjoint scopes & equal-tier ties preserved as CONDITIONAL_CONFLICT
   │
   ▼  Stage 2c — Symbolic Verifiers (nyaya_z3.py / panini_verifier.py)
      • Thread-safe Z3 SMT: Vyāpti + Tarka counterfactual + all 5 Hetvābhāsa checks
      • Two-pass Pāṇinian state machine: Sapādasaptādhyāyī -> Tripādī asiddha verifier
   │
   ▼  Stage 3 — Calibrated 4-State Catuṣkoṭi Abstention Gate (abstention.py)
      • SUPPORTED | REFUTED | CONDITIONAL_CONFLICT | INSUFFICIENT_ABSTAIN
```

---

## Quickstart

Requires **Python 3.12+** and [`uv`](https://docs.astral.sh/uv/).

```bash
# 1. Install all core + dev dependencies into .venv
uv sync --python 3.12

# 2. Run the offline unit & SDK/MCP test suite (41 tests), mypy, and ruff
uv run pytest -q
uv run mypy src tests
uv run ruff check src tests

# 3. Run the offline deterministic symbolic verification suite (no API key required)
uv run tarka test-symbolic

# 4. Run an offline 5-arm smoke evaluation with MockLLMClient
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

`TarkaVerifier` exposes sync and async methods for all four pillars—`verify_claim` / `averify_claim`, `arbitrate_instructions` / `aarbitrate_instructions`, `evaluate_perspectives` / `aevaluate_perspectives`, and `verify_state_transition` / `averify_state_transition`—each returning a strictly typed, JSON-serializable Pydantic v2 receipt (`verdict`, `confidence`, `action_allowed`, `verified_quotes`, `z3_proof_trace`, `hetvabhasa_flags`, `mimamsa_resolution_mechanism`, `panini_violations`).

### MCP Agent Tool Server (`tarka-mcp`)

Attach `tarka-mcp` to any MCP-compatible client (Claude Desktop, Cursor, Antigravity CLI, LangGraph) over `stdio` by adding this block to your `mcp.json`:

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

Run the exact five untouched held-out evaluations (`n = 150` items, 710 live calls on `gemini-3.5-flash-lite`):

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

# 3. Hardened 4-Block Mimamsa-ConflictBench held-out (offset 10, n=30)
uv run tarka run-eval \
  --suite conflicts --arms all --offset 10 --limit 30 --workers 3 \
  --live-llm --model gemini-3.5-flash-lite \
  --output results/heldout_conflicts_30_v2.json

# 4. Untouched blind SciFact (allenai/scifact validation Parquet, offset 0, n=30)
uv run tarka run-eval \
  --suite scifact --arms all --offset 0 --limit 30 --workers 3 \
  --live-llm --model gemini-3.5-flash-lite \
  --output results/heldout_scifact_30.json

# 5. Panini-StateBench (vidyut de-lexicalized Sapadasaptadhyayi -> Tripadi, n=20)
uv run tarka run-eval \
  --suite panini --arms arm1_cot,arm2_generic_graph,arm5_tarka --limit 20 --workers 3 \
  --live-llm --model gemini-3.5-flash-lite \
  --output results/heldout_panini_20.json
```

To evaluate local open-weight models (Ollama, vLLM, or any OpenAI-compatible server), pass `--openai-base-url`:

```bash
uv run tarka run-eval \
  --suite conflicts --arms all --offset 10 --limit 30 \
  --live-llm --openai-base-url http://localhost:11434/v1 --model qwen2.5:14b
```

---

## Consolidated Held-Out Benchmark Summary (`n = 150`, `gemini-3.5-flash-lite`)

### 1. Five-Arm Pooled Untouched Held-Out (`n = 130`: `vyapti` 40 + `sat` 30 + `conflicts` v2 30 + `scifact` 30)

| Arm | Accuracy | Macro-F1 | ProbeGap | ConfF1 | UnsupRate | ECE | Brier | P@0.95 (Cov) | Mean Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm1_cot` | 0.792 | 0.755 | +0.259 | **0.778** | 0.015 | 0.209 | 0.212 | 0.798 (92%) | **476** |
| `arm2_generic_graph` | 0.785 | 0.735 | +0.271 | 0.600 | 0.031 | 0.217 | 0.213 | 0.863 (78%) | 592 |
| `arm3_western_canons` | 0.762 | 0.717 | +0.140 | 0.571 | **0.000** | 0.199 | 0.249 | 0.821 (65%) | 1,117 |
| `arm4_placebo_shuffled` | 0.723 | 0.588 | +0.234 | 0.167 | **0.000** | 0.300 | 0.298 | 0.705 (68%) | 1,585 |
| **`arm5_tarka`** | **0.831** | **0.778** | **+0.098** | 0.625 | **0.000** | **0.170** | **0.177** | **0.895 (66%)** | 1,592 |

### 2. `Panini-StateBench` (`n = 20`: De-Lexicalized *Sapādasaptādhyāyī* → *Tripādī* *Asiddha*)

| Arm | Accuracy | Macro-F1 | ProbeGap | UnsupRate | ECE | Brier | P@0.95 (Cov) | Mean Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm1_cot` | 0.800 | **0.800** | **0.000** | 0.350 | 0.200 | 0.200 | 0.800 (100%) | **1,195** |
| `arm2_generic_graph` | 0.500 | 0.377 | +0.200 | **0.000** | 0.317 | 0.283 | 0.667 (75%) | 1,218 |
| **`arm5_tarka`** | **0.900** | 0.632* | **0.000** | **0.000** | **0.050** | **0.025** | **1.000 (90%)** | 1,508 |

*\*3-class Macro-F1 penalizes `arm5_tarka`'s 2 conservative `INSUFFICIENT_ABSTAIN` verdicts (`panini_003_valid`, `panini_009_probe`) triggered when extracted rule quotes failed Pratyakṣa checks; selective accuracy on all 18 asserted verdicts is **18/18 (100%)**.*

### 3. Three-Arm Pooled Across All 5 Untouched Suites (`n = 150`, 100% Schema Adherence)

| Arm | Accuracy | Macro-F1 | ProbeGap | UnsupRate | ECE | Brier | P@0.95 (Cov) | Mean Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm1_cot` | 0.793 | 0.752 | +0.220 | 0.060 | 0.208 | 0.210 | 0.799 (93%) | **572** |
| `arm2_generic_graph` | 0.747 | 0.698 | +0.239 | 0.027 | 0.231 | 0.222 | 0.838 (78%) | 676 |
| **`arm5_tarka`** | **0.840** | **0.784** | **+0.088** | **0.000** | **0.141** | **0.157** | **0.914 (69%)** | 1,581 |

### Highlights & Statistically Significant Paired Bootstrap 95% CIs
- **Formal Deduction (`sat`, $n=30$):** `arm5_tarka` achieves **1.000 Accuracy / 1.000 Macro-F1 / 0.000 ProbeGap** — beating `arm1_cot` by **`+0.327 [+0.194, +0.471]`** Macro-F1 and `arm2_generic_graph` by **`+0.407 [+0.115, +0.528]`** Macro-F1.
- **Placebo Falsification (`conflicts` v2, $n=30$):** On the 12 Jaimini-tier items (`SAM vs SHR` + `LIN vs PRA`), `arm5_tarka` scores **12/12 (100%)** vs. **6/12 (50%)** for `arm3_western_canons` and **2/12 (16.7%)** for `arm4_placebo_shuffled` (Kendall's $\tau = -0.333$). Paired bootstrap 95% CI for `arm5 - arm4`: **`+0.433 [+0.167, +0.651]`** Accuracy and **`+0.333 [+0.044, +0.577]`** Macro-F1 (pooled across $n=130$: **`+0.108 [+0.031, +0.185]`** Accuracy and **`+0.190 [+0.033, +0.322]`** Macro-F1).
- **Two-Pass Algorithmic State Machine (`panini`, $n=20$):** `arm5_tarka` achieves **0.900 Accuracy**, **1.000 P@0.95 at 90% coverage**, **0.050 ECE**, and **0.000 UnsupRate** (vs. `0.350` for `arm1_cot`), beating `arm2_generic_graph` by **`+0.400 [+0.150, +0.626]`** Accuracy and **`+0.254 [+0.113, +0.703]`** Macro-F1.
- **5-Suite Pooled Lift ($n=150$):** `arm5_tarka` beats `arm2_generic_graph` by a statistically significant **`+0.093 [+0.007, +0.173]`** Accuracy while maintaining **0.000 Unsupported Assertion Rate** across all 150 items.

---

## Repository Structure

```text
src/tarka/
├── __init__.py                   # Public SDK exports (TarkaVerifier, receipts, schemas)
├── sdk.py                        # TarkaVerifier (sync + async API for all 4 classical pillars)
├── mcp_server.py                 # `tarka-mcp` stdio MCP agent verification & policy firewall
├── schemas/epistemic.py          # Strict Pydantic v2 schemas, LiteralRef, SourceBlockAudit, Panini specs
├── extractors/
│   ├── llm_client.py             # GeminiLLMClient, OpenAICompatibleLLMClient, MockLLMClient
│   └── pratyaksha_check.py       # Deterministic Pratyakṣa/Śabda span verifier
├── solvers/
│   ├── mimamsa.py                # Guṇapradhāna, Jaimini 6-tier, Syādvāda, Western canons
│   ├── nyaya_z3.py               # Thread-safe Z3 SMT Vyāpti, Tarka, & 5 Hetvābhāsa checks
│   ├── panini_verifier.py        # Two-pass Sapādasaptādhyāyī -> Tripādī asiddha state verifier
│   └── abstention.py             # 4-state Nirṇaya / Catuṣkoṭi abstention gate
├── benchmarks/
│   ├── loaders.py                # HF loaders (qbz506/vyapti-probe-benchmark, allenai/scifact)
│   ├── synthetic_conflicts.py    # 50 SAT/Transitive + 50 4-block Mimamsa-ConflictBench items
│   └── panini_statebench.py      # 50 vidyut-backed bijectively de-lexicalized state-transition items
├── arms/runners.py               # 5 controlled arms + symbol-table canonicalizer
└── eval/
    ├── metrics.py                # Macro-F1, ProbeGap, ConfF1, ECE, Brier, paired bootstrap CIs
    └── cli.py                    # Typer CLI (`tarka test-symbolic`, `tarka run-eval`)
paper/
├── Tarka_2026.pdf                # Compiled preprint PDF
├── main.tex                      # ACL/NeurIPS-style LaTeX preprint
└── PAPER.md                      # Readable Markdown mirror
tests/                            # 41 deterministic unit, solver, Panini, SDK, and MCP tests
```

---

## Citation

If you use `tarka`, `Mimamsa-ConflictBench`, `Panini-StateBench`, or the `tarka-mcp` server in your research or engineering work, please cite:

```bibtex
@software{kinagi2026tarka,
  author       = {Kinagi, Mrutunjay},
  title        = {Tarka: Zero-Training Neuro-Symbolic Verification and Normative Conflict Resolution via Navya-Ny\={a}ya, M\={i}m\={a}\d{m}s\={a}, Sy\={a}dv\={a}da, and P\={a}\d{n}ini},
  year         = {2026},
  version      = {0.2.0},
  license      = {Apache-2.0},
  url          = {https://github.com/mrutunjay-kinagi/tarka}
}
```

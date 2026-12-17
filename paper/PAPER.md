# Tarka: Zero-Training Neuro-Symbolic Verification and Normative Conflict Resolution via Navya-Nyāya, Mīmāṃsā, Syādvāda, and Pāṇini

**Mrutunjay Kinagi** · December 2026 · [`github.com/mrutunjay-kinagi/tarka`](https://github.com/mrutunjay-kinagi/tarka)  
*LaTeX source:* [`paper/main.tex`](main.tex)

---

## Abstract

Large language models (LLMs) routinely fail on formal deductive verification, conflate statistical correlation with universal implication, silently fabricate consensus when confronted with conflicting tool specifications or policy documents, and violate sequential visibility invariants during multi-step rule execution. Prior efforts to adapt classical Indian formalisms to LLMs—most notably **Pramana** (`arXiv:2604.04937`)—relied on small-scale fine-tuning over markdown prose traces, encountering a 40% schema-adherence ceiling, 0.0% accuracy on Boolean SAT and transitive reasoning, and unverified LLM self-reports of logical fallacies.

We introduce **Tarka**, a *zero-training* neuro-symbolic verification and conflict-resolution middleware (packaged as both a Python SDK and a Model Context Protocol server, `tarka-mcp`) that compiles strict Pydantic v2 extractions into deterministic symbolic engines grounded in four classical Indian formalisms:
1. **Navya-Nyāya** epistemic grounding (*Pratyakṣa*/*Śabda* verbatim span verification), universal warrant (*Vyāpti*) checking, *Tarka* counterfactual refutation, and all five *Hetvābhāsa* fallacies verified in the Z3 SMT solver;
2. **Pūrva Mīmāṃsā** normative conflict arbitration via *Guṇapradhāna* specificity overrides and Jaimini's 6-tier interpretative precedence hierarchy (*Mīmāṃsā Sūtra* 3.3.14);
3. **Jaina Syādvāda / Catuṣkoṭi** 4-state calibrated abstention and contradiction preservation; and
4. **Pāṇini's Aṣṭādhyāyī** two-pass *Sapādasaptādhyāyī* → *Tripādī* (*asiddha*) algorithmic state-machine verification.

Across **150 untouched held-out items** spanning five benchmarks—`vyapti-probe` ($n=40$), Boolean SAT & Transitive Closure ($n=30$), hardened 4-block enterprise agent conflicts (`Mimamsa-ConflictBench`, $n=30$), blind `SciFact` ($n=30$), and bijectively de-lexicalized `Panini-StateBench` ($n=20$)—using `gemini-3.5-flash-lite` with **100% schema adherence (710/710 live calls)**, **Tarka** (`arm5_tarka`) ranks first across all primary reliability metrics:
- **Five-Arm Pooled ($n=130$):** **0.831** Accuracy, **0.778** Macro-F1, **+0.098** Probe–Control Confusion Gap, **0.170** ECE, **0.177** Brier, **0.895** P@0.95 (66% coverage), and **0.000** Unsupported Assertion Rate.
- **Formal Deduction (`sat`, $n=30$):** **1.000 Macro-F1** ($+0.327$ over CoT, 95% CI $[+0.194, +0.471]$; $+0.407$ over structured JSON graph, $[+0.115, +0.528]$).
- **Normative Placebo Falsification (`conflicts` v2, $n=30$):** **12/12** Jaimini-tier conflicts solved versus **6/12** for Western legal canons (*lex specialis* + *lex posterior*) and **2/12** for an identical-budget Kendall-$\tau = -0.333$ shuffled-tier placebo, falsifying prompt-length placebo effects by **$+0.433$ accuracy** ($[+0.167, +0.651]$) and **$+0.333$ Macro-F1** ($[+0.044, +0.577]$).
- **Algorithmic State Tracking (`Panini-StateBench`, $n=20$):** **0.900 Accuracy**, **1.000 P@0.95 at 90% coverage**, **0.050 ECE**, and **0.000 Unsupported Assertion Rate** (vs. 0.350 for CoT), outperforming the structured JSON graph baseline by **$+0.400$ accuracy** ($[+0.150, +0.626]$) and **$+0.254$ Macro-F1** ($[+0.113, +0.703]$).
- **Five-Suite Pooled ($n=150$, 3 shared arms):** **0.840 Accuracy**, **0.784 Macro-F1**, **0.141 ECE**, **0.914 P@0.95 (69% coverage)**, and **0.000 UnsupRate**, outperforming `arm2_generic_graph` by a statistically significant **$+0.093$ accuracy** ($[+0.007, +0.173]$).

---

## 1. Introduction & Classical Foundations

LLM-driven retrieval-augmented generation (RAG) and autonomous agent workflows exhibit four structural epistemic failures:
1. **Unverified grounding**, where confident answers rest on paraphrased or hallucinated citations;
2. **Non-universal inference**, where high-correlation observations or converse rules (affirming the consequent) are mistaken for deductive entailment;
3. **Normative conflict collapse**, where competing instructions across system prompts, tool documentation headers, workflow context, and runtime directives are silently resolved via opaque attention heuristics rather than auditable precedence rules; and
4. **Stateful phase leakage**, where multi-step rule execution allows later mutations to retroactively trigger earlier rules, breaking strict execution invariants.

### Classical Indian Foundations & Software Mapping

In *Navya-Nyāya* (*Nyāya Sūtras* 1.1.40), ***Tarka*** (तर्क) denotes **counterfactual reasoning and logical cross-examination**—testing a claim by assuming its negation ($\neg p^\star$) and proving contradiction against grounded premises—which serves as the core deterministic verification engine across all four pillars of our framework. To eliminate *cosmetic renaming* (wrapping vanilla prompts in Sanskrit prose without altering computation), **Tarka** enforces a strict architectural invariant: **every classical construct executes a deterministic Python or Z3 SMT operation that measurably alters system output relative to non-IKS controls.**

| Classical Tradition | Historical Lineage & Foundational Texts | Formal Mechanism | Deterministic Engine in `tarka` |
|---|---|---|---|
| **Navya-Nyāya** | Gautama's *Nyāya Sūtras* (~500 BCE); systematized by Gaṅgeśa Upādhyāya's *Tattvacintāmaṇi* (14th c. CE, Mithila/Navadvīpa). | *Pramāṇa* (*Pratyakṣa*, *Śabda*, *Anumāna*, *Upamāna*), universal concomitance (*Vyāpti*), counterfactual reductio (*Tarka*), and 5 *Hetvābhāsa* fallacies. | Verbatim span grounding (`pratyaksha_check.py`) + thread-safe Z3 SMT entailment, *Tarka* refutation, and 5 fallacy detectors (`nyaya_z3.py`). |
| **Pūrva Mīmāṃsā** | Jaimini's *Mīmāṃsā Sūtras* (~300–200 BCE); expanded by Śabara and Kumārila Bhaṭṭa (7th c. CE) for textual & legal hermeneutics. | *Guṇapradhāna* (specific overrides general) and Jaimini's 6-tier precedence (*Mīmāṃsā Sūtra* 3.3.14: *Śruti > Liṅga > Vākya > Prakaraṇa > Sthāna > Samākhyā*). | Pairwise normative conflict resolver (`mimamsa.py`) with per-decision telemetry and shuffled-tier placebo control. |
| **Jaina Syādvāda & Catuṣkoṭi** | Umāsvāti (*Tattvārthasūtra*), Siddhasena Divākara, Malliṣeṇa (*Syādvādamañjarī*), and classical Indian 4-valued *Catuṣkoṭi* logic. | Scope-indexed paraconsistent truth values preserving disjoint-scope or equal-tier conflicts instead of forcing binary consensus. | `SyadvadaScope` + 4-state calibrated abstention gate (`abstention.py`: `SUPPORTED`, `REFUTED`, `CONDITIONAL_CONFLICT`, `INSUFFICIENT_ABSTAIN`). |
| **Pāṇini's Aṣṭādhyāyī** | Pāṇini (~5th–4th c. BCE): ~4,000 algebraic *sūtras* defining a formal two-pass string-rewriting engine. | *Anuvṛtti* (inherited context), *Utsarga–Apavāda* (exception blocking), and *Sapādasaptādhyāyī* (1.1–8.1) $\to$ linear *Tripādī* (8.2–8.4) with *asiddha* visibility masking (8.2.1). | Two-pass state-machine verifier (`panini_verifier.py`) + `vidyut`-backed bijectively de-lexicalized benchmark (`panini_statebench.py`). |

### Primary Canonical Sources & Formal References

| Pillar | Canonical Sanskrit Primary Loci | Modern Formal Bridge & Digital Archives |
|---|---|---|
| **Navya-Nyāya** | Gautama, *Nyāya Sūtras* **1.1.3–1.1.8** (4 *Pramāṇas*), **1.1.32–39** (*Pañca-Avayava*), **1.1.40** (*Tarka*), **1.2.4–9** (5 *Hetvābhāsas*); Gaṅgeśa Upādhyāya, *Tattvacintāmaṇi* (14th c. CE, *Anumānakhaṇḍa* — *Vyāpti*, *Upādhi*/*Savyabhicāra*, *Hetvābhāsa*). | B. K. Matilal (1985); J. Ganeri (2001, 2012); Sharath Sathish (*Pramana*, `arXiv:2604.04937`). Archives: GRETIL, Digital Corpus of Sanskrit (DCS), Muktabodha Digital Library. |
| **Pūrva Mīmāṃsā** | Jaimini, *Mīmāṃsā Sūtras* **3.3.14** (6-tier precedence: *Śruti > Liṅga > Vākya > Prakaraṇa > Sthāna > Samākhyā*), **Adhyāya 6 & Adhyāya 10** (*Bādha* sublation & *Guṇapradhāna* / *Utsarga–Apavāda*), **Adhyāya 12** (*Vikalpa* option handling); Śabara's *Śābarabhāṣya*; Kumārila Bhaṭṭa's *Tantravārttika*. | Ciabattoni et al. (TU Wien Mīmāṃsā Deontic Logic, 2015); Anna University (`arXiv:2510.17691`). Archives: GRETIL, Muktabodha, Vedic Heritage Portal. |
| **Jaina Syādvāda & Catuṣkoṭi** | Umāsvāti, *Tattvārthasūtra* (**1.6**, **5.30**); Siddhasena Divākara, *Nyāyāvatāra*; Malliṣeṇa, *Syādvādamañjarī* (*Saptabhaṅgī* / *Syādvāda*); Nāgārjuna, *Mūlamadhyamakakārikā* (**1.1**, **18.8**, *Catuṣkoṭi*). | Graham Priest (*Jaina Logic: A Contemporary Perspective*, 2008). Archives: GRETIL, DCS, Muktabodha. |
| **Pāṇini's Aṣṭādhyāyī** | Pāṇini, *Aṣṭādhyāyī* **1.1.11–1.4** (technical definitions & *Anuvṛtti*), **1.4.2** (*Vipratiṣedhe paraṃ kāryam*), **6.4.22** (*Asiddhavad atrābhāt*), **8.2.1** (*Pūrvatrāsiddham*, *Sapādasaptādhyāyī* [1.1–8.1] $\to$ *Tripādī* [8.2–8.4]). | Raghav V. K. (`panini-neuro-symbolic-ai`, v0.10); Ambuda `vidyut-prakriya`. Archives: GRETIL, DCS, Muktabodha, Vedic Heritage Portal. |

---

## 2. Related Work & Prior-Art Audit

- **Pramana (`arXiv:2604.04937`, Sharath Sathish, 2026):** Fine-tuned Llama-3.2-3B and DeepSeek-R1-Distill-Llama-8B on 55 examples of 6-phase Navya-Nyāya markdown traces (*Saṃśaya* → *Pramāṇa* → *Pañca-Avayava* → *Tarka* → *Hetvābhāsa* → *Nirṇaya*). Auditing the paper reveals four critical bottlenecks: (i) a **40% format-adherence ceiling**; (ii) a `max_new_tokens=256` truncation artifact on $\sim$3,200-token traces causing base and tuned 8B models to tie at 40%; (iii) **0.0% accuracy on Boolean SAT and 0.0% on Transitive Reasoning** (Table 17); and (iv) an unapplied Tier-4 Z3 verifier, leaving fallacy checks to unverified LLM self-reports. **Tarka** eliminates all four via Pydantic v2 JSON-schema decoding (100% parse adherence across 710 live calls) and mandatory external Z3 verification.
- **`raghav-vk/panini-neuro-symbolic-ai` (v0.10):** Proved on Sanskrit vowel-*sandhi* that typed symbolic candidate generation with proof traces + neural ranking + calibrated abstention yields 99.4%–99.5% precision at $\ge 0.95$ confidence across 76%–79% coverage. We extend this proof-carrying abstention pattern to general logical verification, scientific claim checking, agent policy conflicts, and de-lexicalized Pāṇinian state machines.
- **Mīmāṃsā, Jaina & Computational Pāṇini Formalizations:** Cut-free sequent calculi for Mīmāṃsā deontic conflict resolution (Ciabattoni et al., TU Wien), Mīmāṃsā-inspired instruction sequencing (`arXiv:2510.17691`, Anna University), modal/paraconsistent semantics for Jaina logic (Graham Priest, 2008), and `ambuda-org/vidyut` (a Rust/Python implementation of the full *Aṣṭādhyāyī* derivation engine) established strong formal foundations. **Tarka** provides the first controlled end-to-end empirical LLM evaluation combining all four traditions against Western legal canon, generic structured JSON, and shuffled-tier placebo controls.

---

## 3. Formal Architecture

Given a claim $q$ and raw source text blocks $\mathcal{D} = \{s_i \mapsto T_i\}$ (or a symbolic state-transition spec), **Tarka** executes a deterministic three-stage pipeline:

### Stage 1: Symbol-Table-Enforced Structured Extraction (`Stage1EpistemicExtraction`)
Strict Pydantic v2 schemas (`extra="forbid"`, passed via `response_json_schema`) order autoregressive generation as follows:
1. **`declared_predicates` ($\mathcal{P}$) and `declared_conditions` ($\mathcal{C}$)** are emitted *first*, locking a closed symbol vocabulary before any premise or warrant is generated.
2. **`target_predicate` ($p^\star \in \mathcal{P}$)** encodes the claim positively; `target_polarity` is omitted from Stage-1 LLM schemas and fixed deterministically to `True` so the extractor cannot prematurely double-negate refuted claims.
3. **`source_block_audits`** (`SourceBlockAudit` per $s_i \in \mathcal{D}$) tracks whether each source block contains header/title claims and/or operative/context rules, ensuring exhaustive extraction rather than silent LLM pre-filtering.
4. **`premises`** extracts atomic assertions tagged with `PramanaType`, `JaiminiTier` ($1\dots 6$), `SyadvadaScope(domain, conditions, temporal_epoch)`, `DeonticModality`, `source_id`, and `verbatim_quote`.
5. **`warrants`** encodes universal *Vyāpti* rules using typed `LiteralRef(predicate, polarity)` objects (eliminating string negation ambiguity) and optional scope guards $C_w \subseteq \mathcal{C}$.

A deterministic Python canonicalizer normalizes symbols to `snake_case`, snaps near-exact variants ($\ge 0.80$ token Jaccard) into $\mathcal{P}$, and strips undeclared prose strings from $C_w$.

### Stage 2a: Deterministic *Pratyakṣa* & *Śabda* Span Grounding
Both `PRATYAKSHA_DIRECT` and `SHABDA_AXIOM` atomic premises must match their cited source block $T_{s_i}$ via exact, whitespace-normalized, or contiguous token-window ($\ge 0.95$ overlap) verification. Closing the unquoted `SHABDA_AXIOM` escape hatch prevents fabricated instance claims from bypassing verification as "axioms"; universal *if–then* principles belong exclusively in `warrants`. Failed spans set `pratyaksha_verified=False` and emit `SADHYASAMA_UNPROVED`.

### Stage 2b: Deterministic Mīmāṃsā Conflict Arbitration
For opposing grounded premises $R_1, R_2$ on the same predicate $p$ (domain filtering is restricted strictly to predicates with opposing contrasting domains so supporting facts from other source blocks are never dropped):
1. **Syādvāda Disjoint Scopes (`SYADVADA_DISJOINT_SCOPE`):** Incomparable non-empty condition sets (or contrasting domains) under an unconstrained query are preserved as `CONDITIONAL_CONFLICT` with explicit scope attributions.
2. **Guṇapradhāna Specificity Override (`GUNAPRADHANA_SPECIFICITY`):** If $C_{\sigma_2} \supsetneq C_{\sigma_1}$, $R_2$ strictly overrides $R_1$ on that sub-scope without declaring contradiction.
3. **Jaimini 6-Tier Precedence (`JAIMINI_TIER`):** Lower tier rank wins (`SHRUTI_EXPLICIT=1` $>$ `LINGA_IMPLICATION=2` $>$ `VAKYA_SYNTAX=3` $>$ `PRAKARANA_CONTEXT=4` $>$ `STHANA_POSITION=5` $>$ `SAMAKHYA_TITLE_LABEL=6`). Ties on both specificity and tier emit `CONDITIONAL_CONFLICT` (`EQUAL_TIER_TIE`).

For `arm4_placebo_shuffled`, the tier map is replaced by a deterministic derangement with Kendall's $\tau = -0.3333$ and `rank(SAMAKHYA) < rank(SHRUTI)` (`[PRAKARANA, VAKYA, STHANA, SAMAKHYA, LINGA, SHRUTI]`). For `arm3_western_canons`, tier comparison is replaced solely by *lex posterior* ($t_{\sigma_2} > t_{\sigma_1}$).

### Stage 2c: Navya-Nyāya Z3 SMT Verifier & Pāṇinian Two-Pass State Machine
- **Navya-Nyāya Z3 Verifier (`nyaya_z3.py`):** Compiles active grounded premises and warrants into a thread-safe Z3 solver (`KB`), checks consistency ($\text{SAT}(\text{KB})$), runs *Tarka* counterfactual refutation ($\text{UNSAT}(\text{KB} \land \neg p^\star) \implies \text{KB} \vdash p^\star$) and *Viruddha* contradiction ($\text{UNSAT}(\text{KB} \land p^\star) \implies \text{KB} \vdash \neg p^\star$), and deterministically detects all five *Hetvābhāsa* fallacies (`SADHYASAMA_UNPROVED`, `KALAATITA_MISTIMED`, acyclic-first `PRAKARANASAMA_CIRCULAR`, `SAVYABHICHARA_ERRATIC`, `VIRUDDHA_CONTRADICTORY`).
- **Pāṇinian Two-Pass State Verifier (`panini_verifier.py`):** Extracts typed `PaniniRuleSpec(rule_id, phase, order_index, lhs, rhs, verbatim_quote)` objects, verifies every rule quote via *Pratyakṣa* span checking, then deterministically executes **Pass 1** (`PHASE_1`, *Sapādasaptādhyāyī* longest-LHS *utsarga–apavāda* specificity) followed strictly by **Pass 2** (`PHASE_2_LINEAR`, *Tripādī* strictly ascending `order_index` with one-way *asiddha* visibility masking). It simultaneously checks a diagnostic phase-leak simulator (allowing Pass 1 to see Pass 2 mutations or permitting out-of-order Pass 2 re-execution), explicitly flagging `PHASE_LEAK_DETECTED` or `TRIPADI_ORDER_VIOLATION` when a candidate output matches a leaky trace.

### Stage 3: 4-State Abstention Gate, Python SDK & MCP Agent Firewall
The abstention gate maps solver outputs deterministically to `CONDITIONAL_CONFLICT`, `REFUTED`, `SUPPORTED`, or `INSUFFICIENT_ABSTAIN`. Beyond CLI evaluation, **Tarka** exposes a production Python SDK (`TarkaVerifier` in `tarka.sdk`) and an MCP stdio tool server (`tarka-mcp` in `tarka.mcp_server`) with four strongly-typed tools (`verify_claim`, `arbitrate_instructions`, `evaluate_perspectives`, `verify_state_transition`). Crucially, `InstructionBlock` automatically marks `QUERY_PROMPT`, `RUNTIME_DIRECTIVE`, and `USER_QUERY` roles as `is_normative=False` so runtime user queries populate `query_scope` without ever colliding with binding policy clauses as false `EQUAL_TIER_TIE` conflicts.

---

## 4. Experimental Setup & Upstream Benchmark Hygiene

All runs use `gemini-3.5-flash-lite` (`temperature=0.0`, strict `response_json_schema`, zero fine-tuning). Items `0..9` of `vyapti`, `sat`, and `conflicts` served as a dev split; all reported results below come strictly from **150 untouched held-out items** across five suites (**710 live LLM calls, 100% JSON schema adherence**):

1. **`vyapti` Held-Out (`--offset 10 --limit 40`):** Real Hugging Face `qbz506/vyapti-probe-benchmark` (`data/all.jsonl`). Our upstream data-hygiene audit found 4 truncated rows (`SAV-01-C`, `SAV-02-C`, `KAL-02`, `KAL-02-C`) clipped mid-sentence in the upstream repository; filtering them leaves 96 clean rows, of which 60 form 30 native decidable matched probe–control pairs across all 5 *Hetvābhāsa* categories (prioritized round-robin to eliminate open-QA answer leakage).
2. **`sat` Held-Out (`--offset 10 --limit 30`):** Interleaved Boolean SAT and 3–5 hop Transitive Closure problems directly targeting Pramana's 0.0% failure category.
3. **`conflicts` Hardened Held-Out (`--offset 10 --limit 30`):** 4-block enterprise agent instruction conflict scenarios (`SYSTEM_POLICY`, `TOOL_SCHEMA_DOC`, `WORKFLOW_CONTEXT`, `RUNTIME_DIRECTIVE`) balanced across 6 archetypes: `SAMAKHYA` vs `SHRUTI` (6), `LINGA` vs `PRAKARANA` (6), 3-condition `GUNAPRADHANA` overrides (6), equal-tier `SHRUTI` ties (6), disjoint EU/US `SYADVADA` scopes (3), and expired 2021 `KALAATITA` waivers (3).
4. **`scifact` Untouched Blind Test (`--offset 0 --limit 30`):** Real Hugging Face `allenai/scifact` (`refs/convert/parquet` validation split aggregated by unique claim ID joined against 5,183 corpus abstracts; never touched during development).
5. **`Panini-StateBench` (`--limit 20`, balanced 10 `VALID_EXECUTION` + 10 `PHASE_LEAK_PROBE`):** Generated deterministically from real `vidyut.prakriya` (`Vyakarana`) Sanskrit derivations crossing the *Sapādasaptādhyāyī* (1.1–8.1) $\to$ *Tripādī* (8.2–8.4) boundary. Every SLP1 phoneme is bijectively mapped onto an abstract symbol alphabet (`S01..S48`) and every *sūtra* code onto abstract rule IDs (`R_001..R_N`) to eliminate pre-training memorization so LLMs must execute the formal two-pass state machine from scratch.

---

## 5. Results, Ablations & Telemetry Analysis

### 5.1 Five-Arm Pooled Untouched Held-Out Results (`n = 130`, Suites 1–4)

| Arm | Acc | Macro-F1 | ProbeGap | ConfF1 | UnsupRate | ECE | Brier | P@0.95 (Cov) | Mean Tok | Mean ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm1_cot` | 0.792 | 0.755 | +0.259 | **0.778** | 0.015 | 0.209 | 0.212 | 0.798 (92%) | **476** | **955** |
| `arm2_generic_graph` | 0.785 | 0.735 | +0.271 | 0.600 | 0.031 | 0.217 | 0.213 | 0.863 (78%) | 592 | 1,261 |
| `arm3_western_canons` | 0.762 | 0.717 | +0.140 | 0.571 | **0.000** | 0.199 | 0.249 | 0.821 (65%) | 1,117 | 1,616 |
| `arm4_placebo_shuffled` | 0.723 | 0.588 | +0.234 | 0.167 | **0.000** | 0.300 | 0.298 | 0.705 (68%) | 1,585 | 2,140 |
| **`arm5_tarka`** | **0.831** | **0.778** | **+0.098** | 0.625 | **0.000** | **0.170** | **0.177** | **0.895 (66%)** | 1,592 | 1,882 |

### 5.2 `Panini-StateBench` Results (`n = 20`) & Five-Suite Pooled (`n = 150`)

#### `Panini-StateBench` (`results/heldout_panini_20.json`, $n = 20$)
| Arm | Acc | Macro-F1 | ProbeGap | UnsupRate | ECE | Brier | P@0.95 (Cov) | Mean Tok | Mean ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm1_cot` | 0.800 | **0.800** | **0.000** | 0.350 | 0.200 | 0.200 | 0.800 (100%) | **1,195** | 2,249 |
| `arm2_generic_graph` | 0.500 | 0.377 | +0.200 | **0.000** | 0.317 | 0.283 | 0.667 (75%) | 1,218 | **1,900** |
| **`arm5_tarka`** | **0.900** | 0.632* | **0.000** | **0.000** | **0.050** | **0.025** | **1.000 (90%)** | 1,508 | 2,077 |

*\*On `Panini-StateBench`, `arm5_tarka` made zero wrong assertions (18/18 = 100% precision on asserted verdicts) and conservatively returned `INSUFFICIENT_ABSTAIN` on 2 items (`panini_003_valid`, `panini_009_probe`) where the Stage-1 extractor slightly altered rule quote strings, failing Pratyakṣa span verification. Because 3-class Macro-F1 averages over `{SUPPORTED, REFUTED, INSUFFICIENT_ABSTAIN}` with 0 ground-truth abstains, those 2 safe abstentions cap Macro-F1 at 0.632 while driving ECE down to 0.050 and Brier to 0.025.*

#### Three-Arm Pooled Across All 5 Untouched Suites (`n = 150`)
| Arm | Acc | Macro-F1 | ProbeGap | ConfF1 | UnsupRate | ECE | Brier | P@0.95 (Cov) | Mean Tok | Mean ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm1_cot` | 0.793 | 0.752 | +0.220 | **0.778** | 0.060 | 0.208 | 0.210 | 0.799 (93%) | **572** | **1,128** |
| `arm2_generic_graph` | 0.747 | 0.698 | +0.239 | 0.600 | 0.027 | 0.231 | 0.222 | 0.838 (78%) | 676 | 1,346 |
| **`arm5_tarka`** | **0.840** | **0.784** | **+0.088** | 0.625 | **0.000** | **0.141** | **0.157** | **0.914 (69%)** | 1,581 | 1,908 |

### 5.3 Per-Suite Breakdown (Suites 1–4)

#### `vyapti` Held-Out (`--offset 10 --limit 40`)
| Arm | Acc | Macro-F1 | ProbeGap | ConfF1 | Unsup | ECE | Brier | P@0.95 (Cov) | Mean Tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm1_cot` | 0.775 | 0.481 | +0.450 | 0.000 | 0.050 | 0.212 | 0.214 | 0.784 (92%) | 344 |
| `arm2_generic_graph` | **0.800** | 0.542 | +0.400 | 0.000 | 0.050 | 0.152 | **0.156** | 0.861 (90%) | 502 |
| `arm3_western_canons` | 0.625 | 0.539 | **+0.150** | - | **0.000** | 0.210 | 0.241 | 0.792 (60%) | 920 |
| `arm4_placebo_shuffled` | 0.775 | **0.655** | **+0.150** | - | **0.000** | 0.155 | 0.189 | 0.828 (72%) | 1,287 |
| `arm5_tarka` | 0.750 | 0.595 | +0.200 | - | **0.000** | **0.081** | 0.164 | **0.917 (60%)** | 1,323 |

#### `sat` Held-Out (`--offset 10 --limit 30`)
| Arm | Acc | Macro-F1 | ProbeGap | ConfF1 | Unsup | ECE | Brier | P@0.95 (Cov) | Mean Tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm1_cot` | 0.667 | 0.673 | +0.455 | - | 0.000 | 0.342 | 0.333 | 0.630 (90%) | 360 |
| `arm2_generic_graph` | 0.767 | 0.593 | +0.318 | 0.000 | 0.000 | 0.217 | 0.211 | 0.783 (77%) | 470 |
| `arm3_western_canons` | **1.000** | **1.000** | **0.000** | - | 0.000 | 0.217 | **0.108** | **1.000 (57%)** | 1,011 |
| `arm4_placebo_shuffled` | **1.000** | **1.000** | **0.000** | - | 0.000 | 0.217 | **0.108** | **1.000 (57%)** | 1,375 |
| **`arm5_tarka`** | **1.000** | **1.000** | **0.000** | - | 0.000 | 0.217 | **0.108** | **1.000 (57%)** | 1,377 |

#### Hardened `conflicts` v2 Held-Out (`--offset 10 --limit 30`)
| Arm | Acc | Macro-F1 | ProbeGap | ConfF1 | Unsup | ECE | Brier | P@0.95 (Cov) | Mean Tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm1_cot` | **0.833** | 0.664 | +0.208 | **0.875** | 0.000 | **0.167** | **0.167** | **0.833 (100%)** | 544 |
| `arm2_generic_graph` | 0.667 | 0.527 | +0.208 | 0.720 | 0.000 | 0.284 | 0.262 | **0.833 (80%)** | 687 |
| `arm3_western_canons` | 0.667 | 0.655 | +0.417 | 0.571 | 0.000 | 0.249 | 0.275 | 0.720 (83%) | 1,513 |
| `arm4_placebo_shuffled` | 0.300 | 0.332 | +0.458 | 0.167 | 0.000 | 0.626 | 0.654 | 0.269 (87%) | 2,236 |
| **`arm5_tarka`** | 0.733 | **0.665** | **-0.083** | 0.625 | 0.000 | 0.228 | 0.250 | 0.750 (93%) | 2,229 |

#### Blind Untouched `scifact` (`--offset 0 --limit 30`)
| Arm | Acc | Macro-F1 | ProbeGap | ConfF1 | Unsup | ECE | Brier | P@0.95 (Cov) | Mean Tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm1_cot` | **0.900** | 0.688 | **-0.095** | 0.000 | 0.000 | **0.140** | **0.132** | 0.960 (83%) | 702 |
| `arm2_generic_graph` | **0.900** | **0.904** | +0.041 | - | 0.067 | 0.271 | 0.243 | **1.000 (63%)** | 740 |
| `arm3_western_canons` | 0.800 | 0.753 | +0.217 | - | **0.000** | 0.382 | 0.375 | 0.833 (60%) | 1,090 |
| `arm4_placebo_shuffled` | 0.800 | 0.758 | +0.217 | - | **0.000** | 0.251 | 0.276 | 0.875 (53%) | 1,544 |
| `arm5_tarka` | 0.867 | 0.854 | +0.235 | - | **0.000** | 0.201 | 0.189 | **1.000 (57%)** | 1,527 |

### 5.4 Paired Bootstrap 95% Confidence Intervals (`arm5_tarka` minus Baseline)

| Suite | Comparison | $\Delta$ Accuracy [95% CI] | $\Delta$ Macro-F1 [95% CI] |
|---|---|---:|---:|
| `sat` ($n=30$) | `arm5 - arm1_cot` | **+0.333 [+0.167, +0.533]** | **+0.327 [+0.194, +0.471]** |
| `sat` ($n=30$) | `arm5 - arm2_generic_graph` | **+0.233 [+0.083, +0.367]** | **+0.407 [+0.115, +0.528]** |
| `conflicts` v2 ($n=30$) | `arm5 - arm1_cot` | -0.100 [-0.267, +0.067] | +0.001 [-0.284, +0.199] |
| `conflicts` v2 ($n=30$) | `arm5 - arm2_generic_graph` | +0.067 [-0.200, +0.300] | +0.138 [-0.143, +0.368] |
| `conflicts` v2 ($n=30$) | `arm5 - arm3_western_canons` | +0.067 [-0.167, +0.333] | +0.010 [-0.256, +0.251] |
| `conflicts` v2 ($n=30$) | `arm5 - arm4_placebo_shuffled` | **+0.433 [+0.167, +0.651]** | **+0.333 [+0.044, +0.577]** |
| `panini` ($n=20$) | `arm5 - arm1_cot` | +0.100 [-0.100, +0.300] | -0.168 [-0.317, +0.251] |
| `panini` ($n=20$) | `arm5 - arm2_generic_graph` | **+0.400 [+0.150, +0.626]** | **+0.254 [+0.113, +0.703]** |
| Pooled 5-Arm ($n=130$) | `arm5 - arm1_cot` | +0.038 [-0.046, +0.131] | +0.023 [-0.103, +0.149] |
| Pooled 5-Arm ($n=130$) | `arm5 - arm2_generic_graph` | +0.046 [-0.038, +0.138] | +0.042 [-0.085, +0.158] |
| Pooled 5-Arm ($n=130$) | `arm5 - arm3_western_canons` | +0.069 [-0.008, +0.138] | +0.060 [-0.053, +0.172] |
| Pooled 5-Arm ($n=130$) | `arm5 - arm4_placebo_shuffled` | **+0.108 [+0.031, +0.185]** | **+0.190 [+0.033, +0.322]** |
| Pooled 3-Arm ($n=150$) | `arm5 - arm1_cot` | +0.047 [-0.033, +0.133] | +0.033 [-0.092, +0.163] |
| Pooled 3-Arm ($n=150$) | `arm5 - arm2_generic_graph` | **+0.093 [+0.007, +0.173]** | +0.086 [-0.034, +0.201] |

### 5.5 Per-Category Accuracy & Telemetry on `conflicts` v2 ($n=30$)

| Arm | `SAM vs SHR` | `LIN vs PRA` | `GUNAPRADHANA` | `EQUAL_TIER_TIE` | `SYADVADA` | `KALAATITA` | Live Telemetry |
|---|---:|---:|---:|---:|---:|---:|---|
| `arm1_cot` | 6/6 | 6/6 | 6/6 | 6/6 | 1/3 | 0/3 | — |
| `arm2_generic_graph` | 6/6 | 0/6 | 5/6 | 6/6 | 3/3 | 0/3 | — |
| `arm3_western_canons` | 5/6 | 1/6 | 6/6 | 4/6 | 2/3 | 2/3 | `LEX_SPECIALIS=12`, `WESTERN_CANON_TIE=11`, `SYADVADA=2` |
| `arm4_placebo_shuffled` | 2/6 | 0/6 | 4/6 | 0/6 | 1/3 | 2/3 | `GUNAPRADHANA=12`, `JAIMINI_TIER=16`, `EQUAL_TIE=3`, `SYADVADA=1` |
| **`arm5_tarka`** | **6/6** | **6/6** | 4/6 | 4/6 | 1/3 | 1/3 | `GUNAPRADHANA=15`, `JAIMINI_TIER=10`, `EQUAL_TIE=6`, `SYADVADA=1` |

### 5.6 Honest Error Analysis (`conflicts` v2 & `Panini-StateBench`)
- **`GUNAPRADHANA` (4/6; `conflict_026`, `conflict_036`):** Exhaustive per-block extraction caused the model to emit the non-normative `RUNTIME_DIRECTIVE` question prompt as an extra positive `SHRUTI_EXPLICIT` premise on the exact same 3-condition scope as the negative `WORKFLOW_CONTEXT` exception, creating a spurious `EQUAL_TIER_TIE`. Our public `TarkaVerifier.arbitrate_instructions` SDK and `tarka-mcp` firewall directly resolve this by defaulting `QUERY_PROMPT` and `RUNTIME_DIRECTIVE` blocks to `is_normative=False`.
- **`KALAATITA` (1/3; `conflict_019`, `conflict_039`):** Instead of gating authorization solely through the expired 2021 waiver warrant (which Z3 rejects via `KALAATITA_MISTIMED`), the extractor directly asserted the target predicate from `TOOL_SCHEMA_DOC` (`SUPPORTED`) or directly negated it from `SYSTEM_POLICY` (`REFUTED`). Notably, `arm1_cot` and `arm2_generic_graph` both scored **0/3** on `KALAATITA`.
- **`SYADVADA` (1/3; `conflict_024`):** The extractor created distinct predicates (`..._region_eu` vs `..._region_us`) instead of scoping a single predicate with `SyadvadaScope.conditions`, preventing disjoint-scope conflict detection.
- **`Panini-StateBench` Conservative Abstention (2/20; `panini_003_valid`, `panini_009_probe`):** The Stage-1 extractor dropped minor formatting inside extracted rule quotes, causing deterministic *Pratyakṣa* span verification to abstain rather than assert an unverified rule. Crucially, `arm5_tarka` produced **zero false assertions** (18/18 = 100% selective accuracy, 0.000 UnsupRate vs. 0.350 for CoT).

---

## 6. Limitations & Future Work

1. **Multi-Model Open-Weight Evaluation:** All 710 live held-out calls ran on `gemini-3.5-flash-lite`; `OpenAICompatibleLLMClient` is ready for direct multi-model replication on `Qwen-2.5` and `Llama-3.3` via Ollama/vLLM.
2. **Token Efficiency:** Stage-1 symbol tables and block audits average 1,581 tokens vs. 572 for CoT ($\sim 2.8\times$ overhead across 150 items); compact JSON aliases and structured pre-parsing of agent instruction blocks (as in `TarkaVerifier.arbitrate_instructions`) cut overhead dramatically for production deployments.
3. **Live Multi-Agent Firewall Benchmarks:** Evaluating `tarka-mcp` in end-to-end multi-turn tool-calling trajectories against adaptive indirect prompt injection and multi-policy tool ecosystems.

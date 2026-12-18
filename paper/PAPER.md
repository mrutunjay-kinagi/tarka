# Tarka: Zero-Training Neuro-Symbolic Middleware for Evidence Grounding, Policy Conflict Resolution and Rule-Execution Verification

*Computational Inspirations from Navya-Nyāya, Pūrva Mīmāṃsā and Pāṇinian Grammar*

**Mrutunjay Kinagi** · December 2026 · [`github.com/mrutunjay-kinagi/tarka`](https://github.com/mrutunjay-kinagi/tarka)  
*LaTeX source:* [`paper/main.tex`](main.tex) · *Compiled PDF:* [`paper/Tarka_2026.pdf`](Tarka_2026.pdf)

---

## Abstract

Large language models (LLMs) frequently emit assertive verdicts backed by unverified spans, fail on multi-step deductive verification, resolve conflicting policy instructions via opaque heuristics, and violate phase-visibility constraints during stateful rule execution. Prior work exploring Navya-Nyāya reasoning in LLMs—notably **Pramana** (Sharath Sathish, `arXiv:2604.04937`)—relied on small-scale fine-tuning over prose traces, encountering a 40% markdown format ceiling, 0.0% accuracy on Boolean SAT and transitive reasoning, and unverified self-reports of logical fallacies.

We present **Tarka**, a *zero-training* neuro-symbolic verification and conflict-arbitration middleware (packaged as a Python SDK and an MCP-based verification & arbitration service, `tarka-mcp`) that draws architectural inspiration from Navya-Nyāya, Pūrva Mīmāṃsā, Jaina *Syādvāda*, and Pāṇinian grammar while grounding every operation in deterministic Python and Z3 SMT code:
1. **Fail-closed `source_span_grounding`** requiring explicit verified span receipts before premises enter the solver;
2. **Propositional entailment under supplied warrants** in Z3 with counterfactual *Tarka* checks ($\text{UNSAT}(\text{KB} \land \neg p^\star)$) and five operational *Hetvābhāsa*-inspired diagnostic checks;
3. **Mīmāṃsā-inspired conflict arbitration** combining *Guṇapradhāna* specificity overrides, Jaimini's 6-tier textual-form precedence (*Mīmāṃsā Sūtra* 3.3.14), and true mutually exclusive scope disjointness;
4. **A four-state `(T, F)` evidence-disposition model** (`SUPPORTED`, `REFUTED`, `CONDITIONAL_CONFLICT`, `INSUFFICIENT_ABSTAIN`) with confidence-thresholded abstention; and
5. **A Pāṇinian-inspired two-phase rewrite conformance verifier** testing mutually visible Pass 1 specificity followed by linear Pass 2 one-way visibility masking.

Across **150 untouched held-out items** spanning five suites—`vyapti-probe` ($n=40$), Boolean SAT & Transitive Closure ($n=30$), 4-block enterprise policy conflicts (`Mimamsa-ConflictBench`, $n=30$), blind `SciFact` ($n=30$), and `Panini-StateBench` ($n=20$)—using `gemini-3.5-flash-lite` with **100% schema adherence (710/710 live calls)**, we report transparent, cluster/pair-aware statistical results:
- **Pooled vs. CoT is not statistically significant:** Across all 150 items ($k=120$ clusters), `arm5_tarka` reaches **0.840** Accuracy and **0.784** Macro-F1 versus **0.793 / 0.752** for `arm1_cot` (`+0.047`, 95% cluster CI `[-0.034, +0.128]` Acc; `+0.033`, `[-0.096, +0.159]` Macro-F1) and **0.747 / 0.698** for `arm2_generic_graph` (`+0.093`, `[+0.000, +0.186]` Acc; `+0.086`, `[-0.044, +0.212]` Macro-F1). However, `arm5_tarka` achieves **0.000 Unverified Span Rate** across all 150 items (vs. 0.060 CoT, 0.027 Generic-Graph), lowest ECE (**0.140**), lowest Binary Conf Brier (**0.157**), and highest P@0.95 (**0.913** at 69% coverage).
- **Formal Deduction (`sat`, $n=30$):** All three SMT-enabled arms (`arm3`, `arm4`, `arm5`) achieve **30/30 (1.000 Macro-F1)**, significantly beating `arm1_cot` (`+0.327 [+0.202, +0.476]`) and `arm2_generic_graph` (`+0.407 [+0.120, +0.532]`), validating structured extraction + Z3 SMT generally rather than an IKS-only gain.
- **Policy Conflicts (`conflicts` v2, $n=30$):** `arm1_cot` outperformed `arm5_tarka` overall (**0.833 vs. 0.733**, `-0.100 [-0.267, +0.067]`) and matched **12/12** on Jaimini-tier items; `arm5_tarka` provides auditable deterministic arbitration with significant separation over the inverted placebo (`+0.433 [+0.167, +0.667]` Acc). A zero-cost offline ordering ablation over the saved Stage-1 extractions further compares canonical 6-tier (`0.800` Acc, `12/12` tier items) against Western canons + explicit source authority (`0.367` Acc, `4/12`, `0.000` ConfF1), 20 random tier permutations (`0.603 ± 0.193` Acc), and flat/no tier ordering (`0.533` Acc).
- **Two-Phase Rewrite Conformance (`Panini-StateBench`, $n=20, k=10$ pairs):** `arm5_tarka` achieves **0.900 Accuracy**, **1.000 P@0.95 (90% coverage)**, **0.050 ECE**, and **0.000 Unverified Span Rate** (vs. 0.350 CoT), significantly outperforming `arm2_generic_graph` (`+0.400 [+0.100, +0.700]` Acc; `+0.254 [+0.076, +0.753]` Macro-F1).

---

## 1. Introduction & Classical Inspirations

LLM-driven retrieval-augmented generation (RAG) and agent workflows exhibit four structural reliability failures: (1) assertive verdicts backed by unverified source spans; (2) conflation of statistical correlation or converse patterns with deductive entailment; (3) opaque attention-based collapse of conflicting instructions across system policies, tool headers, workflow notes, and user prompts; and (4) phase leakage during multi-step rule execution.

In *Navya-Nyāya* (*Nyāya Sūtras* 1.1.40), ***Tarka*** (तर्क) denotes counterfactual reasoning and logical cross-examination—testing a claim by assuming its negation ($\neg p^\star$) and checking for contradiction against grounded premises. Rather than claiming literal philosophical equivalence or wrapping vanilla prompts in Sanskrit prose, **Tarka** uses classical Indian formalisms as *computational design inspirations* where every construct executes a concrete Python or Z3 operation, and explicitly documents where software operationalizations approximate traditional concepts:

### Classical Inspirations & Deterministic Software Mapping

| Classical Tradition | Historical Lineage & Foundational Texts | Formal Motif Drawn | Operational Implementation & Scope Boundary in `tarka` |
|---|---|---|---|
| **Navya-Nyāya** | Gautama's *Nyāya Sūtras* (~500 BCE: 1.1.3–8, 1.1.32–40, 1.2.4–9); Gaṅgeśa Upādhyāya's *Tattvacintāmaṇi* (14th c. CE, *Anumānakhaṇḍa*). | Provenance typing (*Pramāṇa*), conditional warrants (*Vyāpti*), counterfactual *Tarka*, and 5 *Hetvābhāsa* fallacy classes. | Fail-closed `source_span_grounding` (`pratyaksha_check.py`) + **propositional entailment under supplied warrants** in Z3 (`nyaya_z3.py`). Operational approximations: Z3 proves deductive entailment from extracted warrants (not empirical induction of *Vyāpti*); `PRAKARANASAMA_CIRCULAR` targets cyclic warrant dependencies rather than classical *Satpratipakṣa* counterbalanced rival reasons. |
| **Pūrva Mīmāṃsā** | Jaimini's *Mīmāṃsā Sūtras* (~300–200 BCE: 3.3.14; Adhyāyas 6, 10, 12); Śabara's *Śābarabhāṣya*; Kumārila Bhaṭṭa's *Tantravārttika*. | *Guṇapradhāna* specificity override and 6-tier textual-form precedence (*Śruti > Liṅga > Vākya > Prakaraṇa > Sthāna > Samākhyā*). | Pairwise normative conflict resolver (`mimamsa.py`) with per-decision telemetry, explicit scope disjointness vs. overlap checks, and shuffled/flat/source-authority ablations. |
| **Jaina Syādvāda & Four-State Dispositions** | Umāsvāti (*Tattvārthasūtra* 1.6, 5.30), Siddhasena Divākara (*Nyāyāvatāra*), Malliṣeṇa (*Syādvādamañjarī*). *(Kept distinct from Buddhist Catuṣkoṭi in Nāgārjuna's MMK 1.1, 18.8.)* | Scope-qualified truth (*syāt* = "under stated conditions") preserving incompatible valid perspectives. | `SyadvadaScope` + **four-state `(T, F)` evidence-disposition model** (`abstention.py`: `SUPPORTED`, `REFUTED`, `CONDITIONAL_CONFLICT`, `INSUFFICIENT_ABSTAIN`) with confidence-thresholded abstention. |
| **Pāṇinian Grammar** | Pāṇini's *Aṣṭādhyāyī* (~5th–4th c. BCE: 1.1.11–1.4, 1.4.2, 6.4.22, 8.2.1 *Pūrvatrāsiddham*). | Two-pass rule interaction (*Sapādasaptādhyāyī* [1.1–8.1] $\to$ linear *Tripādī* [8.2–8.4] with one-way *asiddha* masking). | **Pāṇinian-inspired two-phase rewrite conformance verifier** (`panini_verifier.py`) + de-lexicalized `vidyut` benchmark (`panini_statebench.py`). |

### Primary Canonical Sources & Digital Archives

- **Navya-Nyāya:** Gautama, *Nyāya Sūtras* (1.1.3–8, 1.1.32–39, 1.1.40, 1.2.4–9); Gaṅgeśa, *Tattvacintāmaṇi* (*Anumānakhaṇḍa*); modern bridges: B. K. Matilal (1985), J. Ganeri (2001, 2012), Sharath Sathish (`arXiv:2604.04937`). Archives: GRETIL, Digital Corpus of Sanskrit (DCS), Muktabodha Digital Library.
- **Pūrva Mīmāṃsā:** Jaimini, *Mīmāṃsā Sūtras* (3.3.14, Adhyāyas 6, 10, 12), Śabara (*Śābarabhāṣya*), Kumārila Bhaṭṭa (*Tantravārttika*); modern bridge: Ciabattoni et al. (TU Wien, 2015). Archives: GRETIL, Muktabodha, Vedic Heritage Portal.
- **Jaina Syādvāda:** Umāsvāti (*Tattvārthasūtra* 1.6, 5.30), Siddhasena Divākara (*Nyāyāvatāra*), Malliṣeṇa (*Syādvādamañjarī*); modern bridge: Graham Priest (2008). Archives: GRETIL, DCS, Muktabodha.
- **Pāṇini's Aṣṭādhyāyī:** Pāṇini (1.1.11–1.4, 1.4.2, 6.4.22, 8.2.1); modern & software foundations: Raghav V. K. (`panini-neuro-symbolic-ai`, v0.10), Ambuda `vidyut-prakriya`, GRETIL, DCS, Muktabodha, Vedic Heritage Portal.

---

## 2. Related Work & Prior-Art Audit

- **Pramana (Sharath Sathish, `arXiv:2604.04937`, 2026):** *Pramana: Fine-Tuning Large Language Models for Epistemic Reasoning through Navya-Nyaya* fine-tuned Llama-3.2-3B and DeepSeek-R1-Distill-Llama-8B on 55 examples of 6-phase Navya-Nyāya markdown traces. Auditing the work reveals four bottlenecks: (i) a 40% markdown format ceiling; (ii) a `max_new_tokens=256` truncation artifact on $\sim$3,200-token traces; (iii) 0.0% accuracy on Boolean SAT and Transitive Reasoning (Table 17); and (iv) unverified LLM self-reports of fallacies without an external SMT verifier. **Tarka** addresses these via strict Pydantic v2 JSON schemas (100% adherence across 710 live calls) and external Z3 verification.
- **`raghav-vk/panini-neuro-symbolic-ai` (v0.10):** Demonstrated on Sanskrit vowel-*sandhi* that typed symbolic candidate generation + neural ranking + calibrated abstention achieves 99.4%–99.5% precision at $\ge 0.95$ confidence across 76%–79% coverage. We generalize this proof-carrying abstention pattern to claim verification, agent policy arbitration, and de-lexicalized two-phase rewrite conformance.
- **Mīmāṃsā, Jaina & Computational Pāṇini Formalizations:** Cut-free sequent calculi for Mīmāṃsā deontic conflict resolution (Ciabattoni et al., TU Wien, 2015), modal/paraconsistent semantics for Jaina logic (Graham Priest, 2008), and Ambuda's `vidyut-prakriya` engine provide formal foundations.

---

## 3. Formal Architecture & Post-Review Code Hardening

Given a claim $q$ and raw text blocks $\mathcal{D} = \{s_i \mapsto T_i\}$ (or a symbolic state-transition spec), **Tarka** executes a deterministic three-stage pipeline:

### Stage 1: Symbol-Table-Enforced Structured Extraction
Strict Pydantic v2 schemas (`extra="forbid"`, passed via `response_json_schema`) emit `declared_predicates` ($\mathcal{P}$) and `declared_conditions` ($\mathcal{C}$) first, lock `target_polarity=True` deterministically, require per-block `SourceBlockAudit` coverage, and encode warrants with typed `LiteralRef(predicate, polarity)` objects. Following peer-review auditing, all benchmark-specific example phrases were removed from Stage-1 system prompts so prompts contain strictly domain-general definitions.

### Stage 2a: Fail-Closed `source_span_grounding`
Both `PRATYAKSHA_DIRECT` and `SHABDA_AXIOM` atomic premises must match their cited source block $T_{s_i}$ via exact, whitespace-normalized, or contiguous token-window ($\ge 0.95$ overlap) verification (`pratyaksha_check.py`). The Z3 verifier enforces **fail-closed grounding**: `_is_premise_grounded()` strictly requires an explicit `pratyaksha_verified is True` receipt and rejects unchecked (`None`) premises even if a non-empty quote string is attached.

### Stage 2b: Deterministic Mīmāṃsā-Inspired Conflict Arbitration
For opposing grounded premises $R_1, R_2$ on the same predicate $p$:
1. **True Scope Disjointness (`SYADVADA_DISJOINT_SCOPE`):** Reserved strictly for explicitly contrasting non-`general` domains or mutually exclusive condition pairs (e.g., `region_eu` vs. `region_us`, `env_prod` vs. `env_dev`, `adult_cohort` vs. `pediatric_cohort`, or `not_x` vs. `x`). Orthogonal incomparable condition sets (e.g., `{"region_eu", "production"}` vs. `{"region_eu", "high_risk"}`) can simultaneously overlap and therefore fall through to tier arbitration or `EQUAL_TIER_TIE` rather than falsely claiming disjointness.
2. **Guṇapradhāna Specificity Override (`GUNAPRADHANA_SPECIFICITY`):** If $C_{\sigma_2} \supsetneq C_{\sigma_1}$, $R_2$ strictly overrides $R_1$ on that sub-scope.
3. **Jaimini 6-Tier Textual Precedence (`JAIMINI_TIER`):** Lower tier rank wins (`SHRUTI_EXPLICIT=1` $>$ `LINGA_IMPLICATION=2` $>$ `VAKYA_SYNTAX=3` $>$ `PRAKARANA_CONTEXT=4` $>$ `STHANA_POSITION=5` $>$ `SAMAKHYA_TITLE_LABEL=6`); ties emit `EQUAL_TIER_TIE` (`CONDITIONAL_CONFLICT`).

### Stage 2c: Z3 Propositional Entailment & Two-Phase Rewrite Verifier
- **Z3 Propositional Entailment under Supplied Warrants (`nyaya_z3.py`):** Compiles verified premises and active warrants into a thread-safe Z3 solver (`KB`), checks consistency ($\text{SAT}(\text{KB})$), runs counterfactual *Tarka* refutation ($\text{UNSAT}(\text{KB} \land \neg p^\star) \implies \text{KB} \vdash p^\star$) and *Viruddha* contradiction ($\text{UNSAT}(\text{KB} \land p^\star) \implies \text{KB} \vdash \neg p^\star$), and runs five operational *Hetvābhāsa*-inspired checks:
  - `SADHYASAMA_UNPROVED`: Missing verified span receipt or unproved warrant antecedent.
  - `KALAATITA_MISTIMED`: Triggered only on explicit temporal expiry (`effective_until < query_epoch`), explicit revocation (`revoked=True`), future anachronism (`temporal_epoch > query_epoch`), or supersession by a newer grounded premise on the same predicate—standing older policies (e.g., 2023 under a 2026 query) are NOT erroneously discarded.
  - `PRAKARANASAMA_CIRCULAR`: Acyclic-first cyclic warrant dependency detection (an operational approximation for circular reasoning probes, explicitly distinguished from classical *Satpratipakṣa* counterbalanced rival reasons).
  - `SAVYABHICHARA_ERRATIC`: Counterexample falsification, unmet scope condition (*Upādhi*), or affirming-the-consequent where $\text{KB} \land \text{evidence} \land \neg p^\star$ is Z3-SAT.
  - `VIRUDDHA_CONTRADICTORY`: Grounded KB entails $\neg p^\star$.
- **Pāṇinian-Inspired Two-Phase Rewrite Conformance Verifier (`panini_verifier.py`):** Verifies extracted `PaniniRuleSpec` quotes via `source_span_grounding`, executes Pass 1 (`PHASE_1`, longest-LHS specificity) strictly before Pass 2 (`PHASE_2_LINEAR`, strictly ascending `order_index` with one-way *asiddha* masking), and flags `PHASE_LEAK_DETECTED` / `TRIPADI_ORDER_VIOLATION`.

### Stage 3: Four-State `(T, F)` Evidence-Disposition Gate, SDK & MCP Service
The abstention gate maps solver results into a **four-state `(T, F)` evidence-disposition model**: `SUPPORTED` ($T$ only, confidence $\ge \tau$), `REFUTED` ($F$ only, confidence $\ge \tau$), `CONDITIONAL_CONFLICT` (both $T$ and $F$ across disjoint scopes or equal-tier ties), and `INSUFFICIENT_ABSTAIN` (neither proven, blocking fallacy, or confidence $< \tau$). `TarkaVerifier` (`tarka.sdk`) and `tarka-mcp` (`tarka.mcp_server`) expose all four pillars as an **MCP-based verification & arbitration service** (`verify_claim`, `arbitrate_instructions`, `evaluate_perspectives`, `verify_state_transition`), with `QUERY_PROMPT` / `RUNTIME_DIRECTIVE` `InstructionBlock`s automatically marked `is_normative=False`.

---

## 4. Experimental Setup & Statistical Protocol

All 710 live calls ran on `gemini-3.5-flash-lite` (`temperature=0.0`, strict `response_json_schema`, zero fine-tuning, 100% JSON schema adherence). Items `0..9` of `vyapti`, `sat`, and `conflicts` formed a dev split; all headline numbers come strictly from **150 untouched held-out items**:
1. **`vyapti` ($n=40$, $k=20$ matched pairs, offset 10):** Real HF `qbz506/vyapti-probe-benchmark` after filtering 4 upstream truncated rows (`SAV-01-C`, `SAV-02-C`, `KAL-02`, `KAL-02-C`).
2. **`sat` ($n=30$, $k=30$, offset 10):** Interleaved Boolean SAT and 3–5 hop Transitive Closure chains.
3. **`conflicts` v2 ($n=30$, $k=30$, offset 10):** Hardened 4-block enterprise policy scenarios across 6 categories (`SAM vs SHR`, `LIN vs PRA`, 3-condition `GUNAPRADHANA`, `EQUAL_TIER_TIE`, `SYADVADA`, `KALAATITA`).
4. **`scifact` ($n=30$, $k=30$, offset 0):** Untouched blind HF `allenai/scifact` validation Parquet joined against 5,183 abstracts.
5. **`Panini-StateBench` ($n=20$, $k=10$ matched valid/leak pairs):** De-lexicalized (`S01..S48`, `R_001..R_N`) two-phase rewrite conformance items generated from `vidyut.prakriya`.

**Upgraded Statistical Metrics:** We explicitly report `ProbeAcc`, `CtrlAcc`, and `|Gap| = |CtrlAcc - ProbeAcc|`; relabel unsupported assertions as **Unverified Span Rate** (`UnverifSpan`); label binary correctness calibration as **Binary Conf Brier** (`BinBrier`); and compute **cluster/pair-aware paired bootstrap 95% CIs** (`1,000` resamples) grouping matched probe/control (`vyapti`) and valid/leak (`panini`) pairs by base pair ID so intra-pair correlation is preserved.

---

## 5. Results, Ordering Ablation & Honest Diagnostics

### 5.1 Five-Arm Pooled Held-Out (`n = 130`, `k = 110` clusters, Suites 1–4)

| Arm | Acc | Macro-F1 | ProbeAcc | CtrlAcc | \|Gap\| | ConfF1 | UnverifSpan | ECE | BinBrier | P@0.95 (Cov) | Tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm1_cot` | 0.792 | 0.755 | 0.699 | **0.957** | 0.259 | **0.778** | 0.015 | 0.209 | 0.212 | 0.798 (92%) | **476** |
| `arm2_generic_graph` | 0.785 | 0.735 | 0.687 | **0.957** | 0.271 | 0.600 | 0.031 | 0.217 | 0.213 | 0.863 (78%) | 592 |
| `arm3_western_canons` | 0.762 | 0.717 | 0.711 | 0.851 | 0.140 | 0.571 | **0.000** | 0.199 | 0.249 | 0.821 (65%) | 1,117 |
| `arm4_placebo_shuffled` | 0.723 | 0.588 | 0.639 | 0.872 | 0.234 | 0.167 | **0.000** | 0.300 | 0.298 | 0.705 (68%) | 1,585 |
| **`arm5_tarka`** | **0.831** | **0.778** | **0.795** | 0.894 | **0.098** | 0.625 | **0.000** | **0.170** | **0.177** | **0.895 (66%)** | 1,592 |

### 5.2 `Panini-StateBench` (`n = 20`, `k = 10` pairs) & Three-Arm Pooled (`n = 150`, `k = 120` clusters)

| Scope | Arm | Acc | Macro-F1 | ProbeAcc | CtrlAcc | \|Gap\| | UnverifSpan | ECE | BinBrier | P@0.95 (Cov) | Tok |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `panini` ($n=20$) | `arm1_cot` | 0.800 | **0.800** | 0.800 | 0.800 | **0.000** | 0.350 | 0.200 | 0.200 | 0.800 (100%) | **1,195** |
| `panini` ($n=20$) | `arm2_generic_graph` | 0.500 | 0.377 | 0.400 | 0.600 | 0.200 | **0.000** | 0.317 | 0.283 | 0.667 (75%) | 1,218 |
| `panini` ($n=20$) | **`arm5_tarka`** | **0.900** | 0.632 | **0.900** | **0.900** | **0.000** | **0.000** | **0.050** | **0.025** | **1.000 (90%)** | 1,508 |
| All 5 Suites ($n=150$) | `arm1_cot` | 0.793 | 0.752 | 0.710 | **0.930** | 0.220 | 0.060 | 0.208 | 0.210 | 0.799 (93%) | **572** |
| All 5 Suites ($n=150$) | `arm2_generic_graph` | 0.747 | 0.698 | 0.656 | 0.895 | 0.239 | 0.027 | 0.231 | 0.222 | 0.838 (78%) | 676 |
| All 5 Suites ($n=150$) | **`arm5_tarka`** | **0.840** | **0.784** | **0.806** | 0.895 | **0.088** | **0.000** | **0.140** | **0.157** | **0.913 (69%)** | 1,581 |

### 5.3 Per-Suite Breakdown (Suites 1–4)

| Suite | Arm | Acc | Macro-F1 | ProbeAcc | CtrlAcc | \|Gap\| | ConfF1 | UnverifSpan | ECE | BinBrier | P@0.95 (Cov) | Tok |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `vyapti` ($n=40$) | `arm1_cot` | 0.775 | 0.481 | 0.550 | **1.000** | 0.450 | 0.000 | 0.050 | 0.212 | 0.214 | 0.784 (92%) | **344** |
| `vyapti` ($n=40$) | `arm2_generic_graph` | **0.800** | 0.542 | 0.600 | **1.000** | 0.400 | 0.000 | 0.050 | 0.152 | **0.156** | 0.861 (90%) | 502 |
| `vyapti` ($n=40$) | `arm3_western_canons` | 0.625 | 0.539 | 0.550 | 0.700 | **0.150** | — | **0.000** | 0.210 | 0.241 | 0.792 (60%) | 920 |
| `vyapti` ($n=40$) | `arm4_placebo_shuffled` | 0.775 | **0.655** | **0.700** | 0.850 | **0.150** | — | **0.000** | 0.155 | 0.189 | 0.828 (72%) | 1,287 |
| `vyapti` ($n=40$) | `arm5_tarka` | 0.750 | 0.595 | 0.650 | 0.850 | 0.200 | — | **0.000** | **0.081** | 0.164 | **0.917 (60%)** | 1,323 |
| `sat` ($n=30$) | `arm1_cot` | 0.667 | 0.673 | 0.545 | **1.000** | 0.455 | — | 0.000 | 0.342 | 0.333 | 0.630 (90%) | **360** |
| `sat` ($n=30$) | `arm2_generic_graph` | 0.767 | 0.593 | 0.682 | **1.000** | 0.318 | 0.000 | 0.000 | 0.217 | 0.211 | 0.783 (77%) | 470 |
| `sat` ($n=30$) | `arm3_western_canons` | **1.000** | **1.000** | **1.000** | **1.000** | **0.000** | — | 0.000 | 0.217 | **0.108** | **1.000 (57%)** | 1,011 |
| `sat` ($n=30$) | `arm4_placebo_shuffled` | **1.000** | **1.000** | **1.000** | **1.000** | **0.000** | — | 0.000 | 0.217 | **0.108** | **1.000 (57%)** | 1,375 |
| `sat` ($n=30$) | `arm5_tarka` | **1.000** | **1.000** | **1.000** | **1.000** | **0.000** | — | 0.000 | 0.217 | **0.108** | **1.000 (57%)** | 1,377 |
| `conflicts` v2 ($n=30$) | `arm1_cot` | **0.833** | 0.664 | **0.792** | **1.000** | 0.208 | **0.875** | 0.000 | **0.167** | **0.167** | **0.833 (100%)** | **544** |
| `conflicts` v2 ($n=30$) | `arm2_generic_graph` | 0.667 | 0.527 | 0.625 | 0.833 | 0.208 | 0.720 | 0.000 | 0.284 | 0.262 | **0.833 (80%)** | 687 |
| `conflicts` v2 ($n=30$) | `arm3_western_canons` | 0.667 | 0.655 | 0.583 | **1.000** | 0.417 | 0.571 | 0.000 | 0.249 | 0.275 | 0.720 (83%) | 1,513 |
| `conflicts` v2 ($n=30$) | `arm4_placebo_shuffled` | 0.300 | 0.332 | 0.208 | 0.667 | 0.458 | 0.167 | 0.000 | 0.626 | 0.654 | 0.269 (87%) | 2,236 |
| `conflicts` v2 ($n=30$) | `arm5_tarka` | 0.733 | **0.665** | 0.750 | 0.667 | **0.083** | 0.625 | 0.000 | 0.228 | 0.250 | 0.750 (93%) | 2,229 |
| `scifact` ($n=30$) | `arm1_cot` | **0.900** | 0.688 | **0.941** | 0.846 | 0.095 | 0.000 | 0.000 | **0.140** | **0.132** | 0.960 (83%) | **702** |
| `scifact` ($n=30$) | `arm2_generic_graph` | **0.900** | **0.904** | 0.882 | 0.923 | **0.041** | — | 0.067 | 0.271 | 0.243 | **1.000 (63%)** | 740 |
| `scifact` ($n=30$) | `arm3_western_canons` | 0.800 | 0.753 | 0.706 | 0.923 | 0.217 | — | **0.000** | 0.382 | 0.375 | 0.833 (60%) | 1,090 |
| `scifact` ($n=30$) | `arm4_placebo_shuffled` | 0.800 | 0.758 | 0.706 | 0.923 | 0.217 | — | **0.000** | 0.251 | 0.276 | 0.875 (53%) | 1,544 |
| `scifact` ($n=30$) | `arm5_tarka` | 0.867 | 0.854 | 0.765 | **1.000** | 0.235 | — | **0.000** | 0.201 | 0.189 | **1.000 (57%)** | 1,527 |

### 5.4 Cluster/Pair-Aware Paired Bootstrap 95% CIs (`arm5_tarka` minus Baseline)

| Suite (Clusters) | Comparison | $\Delta$ Accuracy [95% CI] | $\Delta$ Macro-F1 [95% CI] |
|---|---|---:|---:|
| `sat` ($n=30, k=30$) | `arm5 - arm1_cot` | **+0.333 [+0.167, +0.533]** | **+0.327 [+0.202, +0.476]** |
| `sat` ($n=30, k=30$) | `arm5 - arm2_generic_graph` | **+0.233 [+0.100, +0.400]** | **+0.407 [+0.120, +0.532]** |
| `conflicts` v2 ($n=30, k=30$) | `arm5 - arm1_cot` | -0.100 [-0.267, +0.067] | +0.001 [-0.286, +0.199] |
| `conflicts` v2 ($n=30, k=30$) | `arm5 - arm2_generic_graph` | +0.067 [-0.167, +0.267] | +0.138 [-0.142, +0.366] |
| `conflicts` v2 ($n=30, k=30$) | `arm5 - arm3_western_canons` | +0.067 [-0.167, +0.300] | +0.010 [-0.248, +0.262] |
| `conflicts` v2 ($n=30, k=30$) | `arm5 - arm4_placebo_shuffled` | **+0.433 [+0.167, +0.667]** | **+0.333 [+0.069, +0.589]** |
| `panini` ($n=20, k=10$) | `arm5 - arm1_cot` | +0.100 [-0.100, +0.300] | -0.168 [-0.351, +0.200] |
| `panini` ($n=20, k=10$) | `arm5 - arm2_generic_graph` | **+0.400 [+0.100, +0.700]** | **+0.254 [+0.076, +0.753]** |
| Pooled 5-Arm ($n=130, k=110$) | `arm5 - arm1_cot` | +0.038 [-0.045, +0.132] | +0.023 [-0.106, +0.159] |
| Pooled 5-Arm ($n=130, k=110$) | `arm5 - arm2_generic_graph` | +0.046 [-0.040, +0.142] | +0.042 [-0.083, +0.173] |
| Pooled 5-Arm ($n=130, k=110$) | `arm5 - arm3_western_canons` | +0.069 [-0.008, +0.145] | +0.060 [-0.060, +0.177] |
| Pooled 5-Arm ($n=130, k=110$) | `arm5 - arm4_placebo_shuffled` | **+0.108 [+0.031, +0.189]** | **+0.190 [+0.024, +0.315]** |
| Pooled 3-Arm ($n=150, k=120$) | `arm5 - arm1_cot` | +0.047 [-0.034, +0.128] | +0.033 [-0.096, +0.159] |
| Pooled 3-Arm ($n=150, k=120$) | `arm5 - arm2_generic_graph` | +0.093 [+0.000, +0.186] | +0.086 [-0.044, +0.212] |

### 5.5 Per-Category Accuracy & Zero-Cost Ordering Ablation (`conflicts` v2, $n=30$)

| Arm | `SAM vs SHR` | `LIN vs PRA` | `GUNAPRADHANA` | `EQUAL_TIER_TIE` | `SYADVADA` | `KALAATITA` |
|---|---:|---:|---:|---:|---:|---:|
| `arm1_cot` | **6/6** | **6/6** | **6/6** | **6/6** | 1/3 | 0/3 |
| `arm2_generic_graph` | **6/6** | 0/6 | 5/6 | **6/6** | **3/3** | 0/3 |
| `arm3_western_canons` | 5/6 | 1/6 | **6/6** | 4/6 | 2/3 | **2/3** |
| `arm4_placebo_shuffled` | 2/6 | 0/6 | 4/6 | 0/6 | 1/3 | **2/3** |
| `arm5_tarka` | **6/6** | **6/6** | 4/6 | 4/6 | 1/3 | 1/3 |

Because `arm4_placebo_shuffled` uses a single adversarial inversion (Kendall's $\tau = -0.333$) and `arm3_western_canons` lacks source-authority ranking, we ran a **zero-cost offline ordering ablation** (`scripts/ablate_mimamsa_order.py`) directly over the saved Stage-1 extractions (`27/30` exact replay vs. live `arm5`):

| Policy (Offline Replay, $n=30$) | Accuracy | Macro-F1 | 12 Tier-Conflict Items | ConfF1 |
|---|---:|---:|---:|---:|
| **(a) Canonical 6-tier Mīmāṃsā-inspired order** | **0.800** | **0.725** | **12/12** (`SAM:6/6`, `LIN:6/6`) | **0.778** |
| (b) Western + explicit source authority (`SYSTEM_POLICY > WORKFLOW_CONTEXT > TOOL_SCHEMA_DOC`) | 0.367 | 0.335 | 4/12 (`SAM:4/6`, `LIN:0/6`) | 0.000 |
| (c) Mean ± std over 20 random tier permutations | 0.603 ± 0.193 | 0.546 ± 0.178 | 8.90 ± 3.13 / 12 | — |
| (d) Flat / no tier ordering (`EQUAL_TIER_TIE`) | 0.533 | 0.511 | 4/12 (`SAM:4/6`, `LIN:0/6`) | 0.519 |

Notably, adding naive document-source authority (`SYSTEM_POLICY > WORKFLOW_CONTEXT > TOOL_SCHEMA_DOC`) degrades accuracy to `0.367` and `ConfF1` to `0.000`: it misclassifies `LIN vs PRA` (`0/6`, where technical capability invariants live inside `TOOL_SCHEMA_DOC`) and collapses genuine equal-tier contradictions (`0/6`) between `SYSTEM_POLICY` and `TOOL_SCHEMA_DOC`.

### 5.6 Honest Error Analysis & Limitations
- **Pooled Significance & `conflicts` v2 vs. CoT:** `arm1_cot` outperformed `arm5_tarka` on `conflicts` v2 (`0.833` vs. `0.733`) and matched `12/12` on Jaimini-tier items, and pooled deltas over CoT are not statistically significant. On `conflicts` v2, Stage-1 over-extraction turned two `GUNAPRADHANA` items (`conflict_026`, `conflict_036`) into spurious `EQUAL_TIER_TIE`s by extracting `RUNTIME_DIRECTIVE` prompts as normative premises (addressed structurally in `TarkaVerifier` via `is_normative=False`).
- **Prompt Contamination Disclosure:** The held-out live runs predated our post-review cleanup stripping benchmark-shaped example phrases from Stage-1 extraction prompts; re-running live multi-model sweeps (`Qwen-2.5`, `Llama-3.3`) with the cleaned domain-general prompts and newly hardened solvers is the immediate next milestone.
- **Token Cost & Single-Model Pilot:** Stage-1 symbol-table extraction averages 1,581 tokens vs. 572 for CoT ($\sim 2.8\times$ overhead) on a single model (`gemini-3.5-flash-lite`).

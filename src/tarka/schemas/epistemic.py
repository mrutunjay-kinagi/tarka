"""Strict Pydantic v2 schemas for Tarka.

Classical Indian formalism inspirations (Pramana provenance, Jaimini 6-tier
textual precedence, Jaina Syadvada contextual scope qualification, Vyapti-inspired
conditional warrants, operational Hetvabhasa diagnostics, and a four-state (T, F)
evidence-disposition model) map directly to typed fields consumed by deterministic
Python and Z3 SMT solvers.
"""

from __future__ import annotations

from enum import IntEnum, StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class PramanaType(StrEnum):
    """Epistemic source classification (Nyaya Pramana)."""

    PRATYAKSHA_DIRECT = "PRATYAKSHA_DIRECT"
    ANUMANA_INFERRED = "ANUMANA_INFERRED"
    UPAMANA_ANALOGY = "UPAMANA_ANALOGY"
    SHABDA_AXIOM = "SHABDA_AXIOM"


class JaiminiTier(IntEnum):
    """Mimamsa Sutra 3.3.14 6-tier interpretative precedence hierarchy.

    Lower integer value = strictly higher normative precedence.
    Headers/titles (SAMAKHYA = 6) never override explicit body text (SHRUTI = 1).
    """

    SHRUTI_EXPLICIT = 1
    LINGA_IMPLICATION = 2
    VAKYA_SYNTAX = 3
    PRAKARANA_CONTEXT = 4
    STHANA_POSITION = 5
    SAMAKHYA_TITLE_LABEL = 6


class DeonticModality(StrEnum):
    """Normative or factual status of a premise/rule."""

    OBLIGATORY = "OBLIGATORY"
    PERMITTED = "PERMITTED"
    FORBIDDEN = "FORBIDDEN"
    FACTUAL_CLAIM = "FACTUAL_CLAIM"


class SyadvadaScope(BaseModel):
    """Contextual validity boundary (Jaina Syadvada-inspired scope qualification).

    `exclusive_groups` encodes explicit mutually exclusive partition assignments
    (e.g. `{"region": "eu"}` vs `{"region": "us"}`). Only explicit exclusivity-group
    conflicts or explicit negation pairs (`x` vs `not_x`) establish scope disjointness.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    domain: str = Field(default="general", min_length=1)
    conditions: frozenset[str] = Field(default_factory=frozenset)
    exclusive_groups: dict[str, str] = Field(default_factory=dict)
    temporal_epoch: int | None = None
    effective_until: int | None = None
    revoked: bool = False
    supersedes_premise_ids: list[str] = Field(default_factory=list)
    authority_rank: int = 1


class Premise(BaseModel):
    """Atomic epistemic premise or normative rule with provenance and scope."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., min_length=1)
    predicate: str = Field(..., min_length=1)
    polarity: bool
    pramana: PramanaType
    jaimini_tier: JaiminiTier = JaiminiTier.SHRUTI_EXPLICIT
    scope: SyadvadaScope = Field(default_factory=SyadvadaScope)
    verbatim_quote: str | None = None
    source_id: str = Field(..., min_length=1)
    modality: DeonticModality = DeonticModality.FACTUAL_CLAIM
    pratyaksha_verified: bool | None = None
    supersedes_premise_ids: list[str] = Field(default_factory=list)


class UniversalWarrant(BaseModel):
    """Vyapti: explicit universal inference rule (antecedents ^ conditions => consequent)."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., min_length=1)
    antecedents: list[str] = Field(default_factory=list)
    consequent: str = Field(..., min_length=1)
    consequent_polarity: bool
    required_conditions: list[str] = Field(default_factory=list)
    drshtanta_example: str | None = None


class HetvabhasaFlag(StrEnum):
    """Five operational diagnostic flags inspired by Navya-Nyaya Hetvabhasa classifications."""

    SAVYABHICHARA_ERRATIC = "SAVYABHICHARA_ERRATIC"
    VIRUDDHA_CONTRADICTORY = "VIRUDDHA_CONTRADICTORY"
    PRAKARANASAMA_CIRCULAR = "PRAKARANASAMA_CIRCULAR"
    SADHYASAMA_UNPROVED = "SADHYASAMA_UNPROVED"
    KALAATITA_MISTIMED = "KALAATITA_MISTIMED"


class DiagnosticMetadata(BaseModel):
    """Structured provenance mapping an operational diagnostic to its classical inspiration."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    flag: HetvabhasaFlag
    classical_inspiration: str
    operational_definition: str
    approximation_level: Literal["direct_operational", "structural_approximation"]


class VerdictState(StrEnum):
    """Four-state (T, F) evidence-disposition model with confidence-thresholded abstention."""

    SUPPORTED = "SUPPORTED"
    REFUTED = "REFUTED"
    CONDITIONAL_CONFLICT = "CONDITIONAL_CONFLICT"
    INSUFFICIENT_ABSTAIN = "INSUFFICIENT_ABSTAIN"


# ---------------------------------------------------------------------------
# Structured Output Extraction Schemas (100% Pydantic v2 strict adherence)
# ---------------------------------------------------------------------------


class LiteralRef(BaseModel):
    """Typed propositional literal referencing a predicate in declared_predicates."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    predicate: str = Field(..., min_length=1)
    polarity: bool = True


class TypedWarrant(BaseModel):
    """Stage-1 LLM Vyapti rule using typed LiteralRef (eliminating negation-prefix ambiguity)."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., min_length=1)
    antecedents: list[LiteralRef] = Field(default_factory=list)
    consequent: LiteralRef
    required_conditions: list[str] = Field(default_factory=list)
    drshtanta_example: str | None = None


class CounterexampleObservation(BaseModel):
    """Empirical counterexample case assigning boolean values to declared predicates."""

    model_config = ConfigDict(extra="forbid")

    assignments: list[LiteralRef] = Field(default_factory=list)
    description: str = ""


class SourceBlockAudit(BaseModel):
    """Per-block coverage audit ensuring every source block's rules/headers are extracted."""

    model_config = ConfigDict(extra="forbid")

    source_id: str = Field(..., min_length=1)
    has_header_or_title_claim: bool = False
    has_operative_or_context_claim: bool = False
    extracted_premise_ids: list[str] = Field(default_factory=list)


class Stage1EpistemicExtraction(BaseModel):
    """Symbol-table-enforced Stage-1 LLM extraction schema for Arms 4 & 5.

    `declared_predicates` and `declared_conditions` are positioned FIRST so autoregressive
    generation establishes a closed symbol vocabulary before emitting `source_block_audits`,
    `premises`, `warrants`, and `counterexample_observations`. `source_block_audits` enforces
    exhaustive per-block coverage so the LLM does not silently drop conflicting headers or
    workflow notes before deterministic Mimamsa arbitration.
    """

    model_config = ConfigDict(extra="forbid")

    declared_predicates: list[str] = Field(default_factory=list)
    declared_conditions: list[str] = Field(default_factory=list)
    target_predicate: str = Field(..., min_length=1)
    query_scope: SyadvadaScope = Field(default_factory=SyadvadaScope)
    source_block_audits: list[SourceBlockAudit] = Field(default_factory=list)
    premises: list[Premise] = Field(default_factory=list)
    warrants: list[TypedWarrant] = Field(default_factory=list)
    counterexample_observations: list[CounterexampleObservation] = Field(default_factory=list)
    model_confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    rationale: str = ""


class EpistemicExtraction(BaseModel):
    """Canonicalized epistemic extraction consumed by deterministic symbolic solvers."""

    model_config = ConfigDict(extra="forbid")

    target_predicate: str = Field(..., min_length=1)
    target_polarity: bool = True
    query_scope: SyadvadaScope = Field(default_factory=SyadvadaScope)
    premises: list[Premise] = Field(default_factory=list)
    warrants: list[UniversalWarrant] = Field(default_factory=list)
    counterexample_observations: list[dict[str, bool]] = Field(default_factory=list)
    model_confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    rationale: str = ""


class CoTVerdictOutput(BaseModel):
    """Structured output for Arm 1 (Baseline Chain-of-Thought RAG)."""

    model_config = ConfigDict(extra="forbid")

    reasoning: str
    verdict: VerdictState
    confidence: float = Field(..., ge=0.0, le=1.0)
    cited_quotes: list[str] = Field(default_factory=list)


class GenericEvidenceItem(BaseModel):
    """Non-IKS evidence node for Arm 2 (Generic-Graph structural control)."""

    model_config = ConfigDict(extra="forbid")

    claim_text: str
    stance: Literal["supporting", "contradicting", "neutral"]
    source_id: str
    quote: str | None = None


class GenericGraphOutput(BaseModel):
    """Structured output for Arm 2 (Generic-Graph control)."""

    model_config = ConfigDict(extra="forbid")

    evidence_items: list[GenericEvidenceItem] = Field(default_factory=list)
    verdict: VerdictState
    confidence: float = Field(..., ge=0.0, le=1.0)
    reasoning: str = ""


class WesternRuleItem(BaseModel):
    """Rule representation for Arm 3 (Western Canons: lex specialis + lex posterior)."""

    model_config = ConfigDict(extra="forbid")

    id: str
    predicate: str
    polarity: bool
    pramana: PramanaType = PramanaType.PRATYAKSHA_DIRECT
    conditions: list[str] = Field(default_factory=list)
    exclusive_groups: dict[str, str] = Field(default_factory=dict)
    temporal_epoch: int | None = None
    effective_until: int | None = None
    revoked: bool = False
    supersedes_premise_ids: list[str] = Field(default_factory=list)
    source_id: str
    verbatim_quote: str | None = None


class WesternCanonExtraction(BaseModel):
    """Symbol-table-enforced extraction for Arm 3 (Western Canons)."""

    model_config = ConfigDict(extra="forbid")

    declared_predicates: list[str] = Field(default_factory=list)
    declared_conditions: list[str] = Field(default_factory=list)
    target_predicate: str = Field(..., min_length=1)
    query_conditions: list[str] = Field(default_factory=list)
    query_epoch: int | None = None
    source_block_audits: list[SourceBlockAudit] = Field(default_factory=list)
    rules: list[WesternRuleItem] = Field(default_factory=list)
    warrants: list[TypedWarrant] = Field(default_factory=list)
    model_confidence: float = Field(default=0.85, ge=0.0, le=1.0)


class PaniniPhase(StrEnum):
    """Two-pass Ashtadhyayi rule phase (Sapadasaptadhyayi vs. Tripadi)."""

    PHASE_1 = "PHASE_1"  # 1.1.1 - 8.1.74 (mutually visible; utsarga-apavada specificity)
    PHASE_2_LINEAR = "PHASE_2_LINEAR"  # 8.2.1 - 8.4.68 (strict linear order; asiddha masking)


class PaniniRuleSpec(BaseModel):
    """Formal state-transition rule for Panini-StateBench verification."""

    model_config = ConfigDict(extra="forbid")

    rule_id: str = Field(..., min_length=1)
    phase: PaniniPhase
    order_index: int = Field(..., ge=0)
    lhs: list[str] = Field(..., min_length=1)
    rhs: list[str] = Field(default_factory=list)
    verbatim_quote: str | None = None
    source_id: str = "RULES"


class PaniniTraceStep(BaseModel):
    """Single execution step in a Paninian derivation trace."""

    model_config = ConfigDict(extra="forbid")

    rule_id: str = Field(..., min_length=1)
    phase: PaniniPhase
    order_index: int = Field(..., ge=0)
    state_before: list[str]
    state_after: list[str]


class PaniniStateExtraction(BaseModel):
    """Strict Stage-1 structured extraction schema for Panini-StateBench."""

    model_config = ConfigDict(extra="forbid")

    initial_state: list[str] = Field(..., min_length=1)
    candidate_final_state: list[str] = Field(..., min_length=1)
    rules: list[PaniniRuleSpec] = Field(default_factory=list)
    proposed_trace: list[PaniniTraceStep] = Field(default_factory=list)
    model_confidence: float = Field(default=0.90, ge=0.0, le=1.0)
    rationale: str = ""

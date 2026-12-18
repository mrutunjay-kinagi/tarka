"""Public Python SDK for Tarka neuro-symbolic verification and conflict arbitration.

Exposes `TarkaVerifier` with synchronous and asynchronous methods covering all
four pillars:
  1. `verify_claim` / `averify_claim` — fail-closed source-span grounding + Z3
     propositional entailment, Tarka counterfactuals, and 5 Hetvabhasa-inspired
     operational diagnostics.
  2. `arbitrate_instructions` / `aarbitrate_instructions` — Mimamsa-inspired
     Gunapradhana + Jaimini 6-tier textual precedence (marking QUERY_PROMPT /
     RUNTIME_DIRECTIVE blocks non-normative so user queries never create false
     EQUAL_TIER_TIE collisions).
  3. `evaluate_perspectives` / `aevaluate_perspectives` — Jaina Syadvada-inspired
     contextual scope qualification with a four-state (T, F) evidence-disposition model.
  4. `verify_state_transition` / `averify_state_transition` — Paninian-inspired
     two-phase rewrite conformance verifier with one-way asiddha masking.
"""

from __future__ import annotations

import asyncio
import os
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from tarka.arms.runners import (
    _IKS_EXTRACTION_SYSTEM_PROMPT,
    _format_sources,
    canonicalize_stage1_extraction,
)
from tarka.benchmarks.synthetic_conflicts import BenchmarkItem
from tarka.extractors.llm_client import (
    GeminiLLMClient,
    LLMClient,
    MockLLMClient,
    OpenAICompatibleLLMClient,
    _load_env_var,
)
from tarka.extractors.pratyaksha_check import verify_premises_pratyaksha
from tarka.schemas.epistemic import (
    DeonticModality,
    DiagnosticMetadata,
    HetvabhasaFlag,
    JaiminiTier,
    PaniniRuleSpec,
    PaniniTraceStep,
    PramanaType,
    Premise,
    Stage1EpistemicExtraction,
    SyadvadaScope,
    VerdictState,
)
from tarka.solvers.abstention import decide_verdict
from tarka.solvers.mimamsa import resolve_mimamsa_conflicts
from tarka.solvers.nyaya_z3 import verify_nyaya_z3
from tarka.solvers.panini_verifier import verify_panini_execution

_NON_NORMATIVE_ROLES = frozenset({"QUERY_PROMPT", "RUNTIME_DIRECTIVE", "USER_QUERY"})

_DEFAULT_ROLE_TIERS: dict[str, JaiminiTier] = {
    "SYSTEM_POLICY": JaiminiTier.SHRUTI_EXPLICIT,
    "OPERATIVE_CLAUSE": JaiminiTier.SHRUTI_EXPLICIT,
    "FUNCTIONAL_INVARIANT": JaiminiTier.LINGA_IMPLICATION,
    "EXCEPTION_CLAUSE": JaiminiTier.VAKYA_SYNTAX,
    "WORKFLOW_CONTEXT": JaiminiTier.PRAKARANA_CONTEXT,
    "APPENDIX_DEFAULT": JaiminiTier.STHANA_POSITION,
    "TOOL_HEADER": JaiminiTier.SAMAKHYA_TITLE_LABEL,
    "SECTION_TITLE": JaiminiTier.SAMAKHYA_TITLE_LABEL,
}


# ---------------------------------------------------------------------------
# SDK Input Schemas
# ---------------------------------------------------------------------------


class SourceDoc(BaseModel):
    """Raw text document supplied for claim verification or perspective analysis."""

    model_config = ConfigDict(extra="forbid")

    source_id: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    title: str | None = None
    temporal_epoch: int | None = None


class InstructionBlock(BaseModel):
    """Agent instruction block for Mimamsa conflict arbitration.

    Blocks with `role` in `{"QUERY_PROMPT", "RUNTIME_DIRECTIVE", "USER_QUERY"}`
    default to `is_normative=False` so runtime queries establish `query_scope`
    conditions/epoch without competing as binding rules or causing false
    `EQUAL_TIER_TIE` collisions.
    """

    model_config = ConfigDict(extra="forbid")

    source_id: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    role: str = Field(default="SYSTEM_POLICY", min_length=1)
    jaimini_tier: JaiminiTier | None = None
    conditions: list[str] = Field(default_factory=list)
    exclusive_groups: dict[str, str] = Field(default_factory=dict)
    temporal_epoch: int | None = None
    effective_until: int | None = None
    revoked: bool = False
    supersedes_premise_ids: list[str] = Field(default_factory=list)
    is_normative: bool | None = None
    # Optional pre-structured fields enabling zero-LLM deterministic arbitration
    predicate: str | None = None
    polarity: bool | None = None
    modality: DeonticModality = DeonticModality.FACTUAL_CLAIM

    @model_validator(mode="after")
    def _default_normative_flag(self) -> InstructionBlock:
        if self.is_normative is None:
            self.is_normative = self.role.strip().upper() not in _NON_NORMATIVE_ROLES
        return self


# ---------------------------------------------------------------------------
# SDK Receipt Schemas (Unified JSON-Serializable Audit Contracts)
# ---------------------------------------------------------------------------


class VerifiedQuote(BaseModel):
    """Verified verbatim span linked back to its source block."""

    model_config = ConfigDict(extra="forbid")

    premise_id: str
    source_id: str
    quote: str
    match_mode: str


class BaseTarkaReceipt(BaseModel):
    """Common deterministic audit receipt shared across all four Tarka pillars."""

    model_config = ConfigDict(extra="forbid")

    verdict: VerdictState
    confidence: float = Field(..., ge=0.0, le=1.0)
    action_allowed: bool
    verified_quotes: list[VerifiedQuote] = Field(default_factory=list)
    z3_proof_trace: dict[str, Any] = Field(default_factory=dict)
    hetvabhasa_flags: list[HetvabhasaFlag] = Field(default_factory=list)
    diagnostic_metadata: list[DiagnosticMetadata] = Field(default_factory=list)
    mimamsa_resolution_mechanism: list[str] = Field(default_factory=list)
    panini_violations: list[str] = Field(default_factory=list)
    rationale: str = ""


class VerificationReceipt(BaseTarkaReceipt):
    """Navya-Nyaya claim verification receipt."""

    claim: str
    target_predicate: str
    tarka_counterfactual_refuted: bool = False
    failed_quote_ids: list[str] = Field(default_factory=list)


class ArbitrationReceipt(BaseTarkaReceipt):
    """Mimamsa agent instruction arbitration receipt."""

    proposed_action: str
    winning_premise_ids: list[str] = Field(default_factory=list)
    overridden_premise_ids: list[str] = Field(default_factory=list)
    ignored_non_normative_blocks: list[str] = Field(default_factory=list)
    conflict_attributions: list[dict[str, Any]] = Field(default_factory=list)


class PerspectiveAttribution(BaseModel):
    """Single scoped perspective preserved under Syadvada-inspired qualification."""

    model_config = ConfigDict(extra="forbid")

    premise_id: str
    source_id: str
    predicate: str
    polarity: bool
    jaimini_tier: JaiminiTier
    domain: str
    conditions: list[str] = Field(default_factory=list)
    temporal_epoch: int | None = None
    quote: str | None = None


class PerspectiveReport(BaseTarkaReceipt):
    """Four-state (T, F) evidence-disposition multi-perspective evaluation receipt."""

    topic: str
    perspectives: list[PerspectiveAttribution] = Field(default_factory=list)
    conflict_preserved: bool = False


class StateVerificationReceipt(BaseTarkaReceipt):
    """Paninian two-pass state-transition verification receipt."""

    initial_state: list[str]
    candidate_final_state: list[str]
    computed_final_state: list[str]
    exact_match: bool
    phase_leak_matched: bool
    executed_trace: list[PaniniTraceStep] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# TarkaVerifier Public SDK
# ---------------------------------------------------------------------------


def _default_llm_client() -> LLMClient:
    if os.environ.get("TARKA_MOCK_LLM", "").strip().lower() in {"1", "true", "yes"}:
        return MockLLMClient()
    base_url = _load_env_var("TARKA_OPENAI_BASE_URL")
    model = _load_env_var("TARKA_MODEL") or "gemini-3.5-flash-lite"
    if base_url:
        api_key = _load_env_var("OPENAI_API_KEY") or "ollama"
        return OpenAICompatibleLLMClient(model_name=model, base_url=base_url, api_key=api_key)
    if _load_env_var("GEMINI_API_KEY"):
        return GeminiLLMClient(model_name=model)
    return MockLLMClient()


def _tokenize_state(state: str | list[str]) -> list[str]:
    if isinstance(state, list):
        return [tok.strip() for tok in state if tok.strip()]
    return [tok for tok in state.strip().split() if tok]


class TarkaVerifier:
    """Zero-training neuro-symbolic verification and conflict-arbitration middleware."""

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        *,
        confidence_threshold: float = 0.95,
    ) -> None:
        self._llm_client = llm_client
        self.confidence_threshold = max(0.0, min(1.0, float(confidence_threshold)))

    def _get_client(self) -> LLMClient:
        if self._llm_client is None:
            self._llm_client = _default_llm_client()
        return self._llm_client

    # ------------------------------------------------------------------
    # Pillar 1: Navya-Nyaya Claim Verification
    # ------------------------------------------------------------------

    def verify_claim(
        self,
        claim: str,
        sources: list[SourceDoc],
        *,
        confidence_threshold: float | None = None,
    ) -> VerificationReceipt:
        """Verify a claim against raw source documents using Pratyaksha/Shabda + Z3."""
        threshold = (
            self.confidence_threshold if confidence_threshold is None else confidence_threshold
        )
        source_map = {
            doc.source_id: (f"{doc.title}\n{doc.text}" if doc.title else doc.text)
            for doc in sources
        }
        user_prompt = f"CLAIM:\n{claim}\n\nSOURCES:\n{_format_sources(source_map)}"
        context_item = BenchmarkItem(
            id="sdk_claim",
            suite="sdk",
            claim=claim,
            sources=source_map,
            expected_verdict=VerdictState.SUPPORTED,
            category="sdk_verify_claim",
        )
        res = self._get_client().generate_structured(
            user_prompt,
            Stage1EpistemicExtraction,
            system_instruction=_IKS_EXTRACTION_SYSTEM_PROMPT,
            context_item=context_item,
        )
        ext, sym_audit = canonicalize_stage1_extraction(res.parsed)
        pratyaksha_rep = verify_premises_pratyaksha(ext.premises, source_map)
        mimamsa_res = resolve_mimamsa_conflicts(
            pratyaksha_rep.verified_premises,
            query_scope=ext.query_scope,
            warrants=ext.warrants,
        )
        nyaya_res = verify_nyaya_z3(
            mimamsa_res.resolved_premises,
            ext.warrants,
            (ext.target_predicate, ext.target_polarity),
            query_scope=ext.query_scope,
            counterexample_observations=ext.counterexample_observations,
        )
        decision = decide_verdict(
            nyaya_result=nyaya_res,
            mimamsa_result=mimamsa_res,
            target_predicate=ext.target_predicate,
            model_confidence=ext.model_confidence,
            confidence_threshold=threshold,
        )

        quote_by_id = {p.id: p.verbatim_quote or "" for p in pratyaksha_rep.verified_premises}
        verified_quotes = [
            VerifiedQuote(
                premise_id=item.premise_id,
                source_id=item.source_id,
                quote=quote_by_id.get(item.premise_id, ""),
                match_mode=item.match_mode,
            )
            for item in pratyaksha_rep.items
            if item.verified
        ]

        return VerificationReceipt(
            claim=claim,
            target_predicate=ext.target_predicate,
            verdict=decision.verdict,
            confidence=decision.confidence,
            action_allowed=decision.verdict == VerdictState.SUPPORTED,
            verified_quotes=verified_quotes,
            failed_quote_ids=pratyaksha_rep.failed_premise_ids,
            tarka_counterfactual_refuted=nyaya_res.tarka_counterfactual_refuted,
            z3_proof_trace={
                "kb_consistent": nyaya_res.kb_consistent,
                "entails_target": nyaya_res.entails_target,
                "entails_negation": nyaya_res.entails_negation,
                "tarka_counterfactual_refuted": nyaya_res.tarka_counterfactual_refuted,
                "used_premise_ids": nyaya_res.used_premise_ids,
                "used_warrant_ids": nyaya_res.used_warrant_ids,
                "fallacy_details": {k.value: v for k, v in nyaya_res.fallacy_details.items()},
                "z3_model_counterexample": nyaya_res.z3_model_counterexample,
                "symbol_table_undeclared": sym_audit.undeclared_predicates,
            },
            hetvabhasa_flags=nyaya_res.hetvabhasa_flags,
            diagnostic_metadata=nyaya_res.diagnostic_metadata,
            mimamsa_resolution_mechanism=[t.mechanism.value for t in mimamsa_res.telemetry],
            panini_violations=[],
            rationale=decision.reason,
        )

    async def averify_claim(
        self,
        claim: str,
        sources: list[SourceDoc],
        *,
        confidence_threshold: float | None = None,
    ) -> VerificationReceipt:
        """Async variant of `verify_claim`."""
        return await asyncio.to_thread(
            self.verify_claim,
            claim,
            sources,
            confidence_threshold=confidence_threshold,
        )

    # ------------------------------------------------------------------
    # Pillar 2: Mimamsa Normative Instruction Arbitration
    # ------------------------------------------------------------------

    def arbitrate_instructions(
        self,
        blocks: list[InstructionBlock],
        proposed_action: str,
        *,
        active_conditions: list[str] | None = None,
        temporal_epoch: int | None = None,
        confidence_threshold: float | None = None,
    ) -> ArbitrationReceipt:
        """Arbitrate competing agent instruction blocks via Gunapradhana & Jaimini 6-tier.

        Non-normative blocks (`is_normative=False`, such as `QUERY_PROMPT` and
        `RUNTIME_DIRECTIVE`) contribute only to `query_scope` (conditions & temporal_epoch)
        and are excluded from normative premise extraction so user queries never trigger
        spurious `EQUAL_TIER_TIE` collisions.
        """
        threshold = (
            self.confidence_threshold if confidence_threshold is None else confidence_threshold
        )
        normative_blocks = [b for b in blocks if b.is_normative is not False]
        non_normative_blocks = [b for b in blocks if b.is_normative is False]
        ignored_ids = [b.source_id for b in non_normative_blocks]

        merged_conditions: set[str] = set(active_conditions or [])
        merged_excl_groups: dict[str, str] = {}
        resolved_epoch = temporal_epoch
        for nb in non_normative_blocks:
            merged_conditions.update(nb.conditions)
            merged_excl_groups.update(nb.exclusive_groups)
            if nb.temporal_epoch is not None and resolved_epoch is None:
                resolved_epoch = nb.temporal_epoch

        source_map = {b.source_id: b.text for b in normative_blocks}
        all_prestructured = bool(normative_blocks) and all(
            b.polarity is not None for b in normative_blocks
        )

        if all_prestructured:
            target_pred = (
                next((b.predicate for b in normative_blocks if b.predicate), None)
                or proposed_action.strip().lower().replace(" ", "_")
            )
            query_scope = SyadvadaScope(
                domain="agent_policy",
                conditions=frozenset(merged_conditions),
                exclusive_groups=merged_excl_groups,
                temporal_epoch=resolved_epoch,
            )
            premises = [
                Premise(
                    id=f"p_{idx}_{b.source_id}",
                    predicate=b.predicate or target_pred,
                    polarity=bool(b.polarity),
                    pramana=PramanaType.PRATYAKSHA_DIRECT,
                    jaimini_tier=(
                        b.jaimini_tier
                        if b.jaimini_tier is not None
                        else _DEFAULT_ROLE_TIERS.get(
                            b.role.strip().upper(), JaiminiTier.SHRUTI_EXPLICIT
                        )
                    ),
                    scope=SyadvadaScope(
                        domain="agent_policy",
                        conditions=frozenset(b.conditions),
                        exclusive_groups=dict(b.exclusive_groups),
                        temporal_epoch=b.temporal_epoch,
                        effective_until=b.effective_until,
                        revoked=b.revoked,
                        supersedes_premise_ids=list(b.supersedes_premise_ids),
                    ),
                    verbatim_quote=b.text,
                    source_id=b.source_id,
                    modality=b.modality,
                    supersedes_premise_ids=list(b.supersedes_premise_ids),
                )
                for idx, b in enumerate(normative_blocks)
            ]
            warrants = []
            counterexamples: list[dict[str, bool]] = []
            model_conf = 1.0
        else:
            claim = f"The agent is permitted to execute the proposed action: {proposed_action}."
            query_hint = (
                f"\nACTIVE RUNTIME SCOPE (non-normative query metadata only — DO NOT extract "
                f"these as binding rules): conditions={sorted(merged_conditions)}, "
                f"temporal_epoch={resolved_epoch}"
            )
            if non_normative_blocks:
                query_hint += "\nNON-NORMATIVE CONTEXT:\n" + "\n".join(
                    f"[{b.source_id} ({b.role})]: {b.text}" for b in non_normative_blocks
                )
            user_prompt = (
                f"CLAIM:\n{claim}{query_hint}\n\n"
                f"NORMATIVE SOURCES:\n{_format_sources(source_map)}"
            )
            context_item = BenchmarkItem(
                id="sdk_arbitrate",
                suite="conflicts",
                claim=claim,
                sources=source_map,
                expected_verdict=VerdictState.SUPPORTED,
                category="sdk_arbitration",
            )
            res = self._get_client().generate_structured(
                user_prompt,
                Stage1EpistemicExtraction,
                system_instruction=_IKS_EXTRACTION_SYSTEM_PROMPT,
                context_item=context_item,
            )
            ext, _ = canonicalize_stage1_extraction(res.parsed)
            target_pred = ext.target_predicate
            # Filter out any premise accidentally extracted from a non-normative block
            ignored_set = set(ignored_ids)
            premises = [p for p in ext.premises if p.source_id not in ignored_set]
            # Forward explicit caller-supplied block metadata (tier, exclusive_groups,
            # effective_until, revoked, supersedes_premise_ids) onto extracted premises.
            block_by_source = {b.source_id: b for b in normative_blocks}
            merged_premises: list[Premise] = []
            for p in premises:
                blk = block_by_source.get(p.source_id)
                if blk is None:
                    merged_premises.append(p)
                    continue
                new_tier = blk.jaimini_tier if blk.jaimini_tier is not None else p.jaimini_tier
                new_excl = {**p.scope.exclusive_groups, **blk.exclusive_groups}
                new_eff_until = (
                    blk.effective_until
                    if blk.effective_until is not None
                    else p.scope.effective_until
                )
                new_revoked = bool(p.scope.revoked or blk.revoked)
                new_supersedes = list(
                    dict.fromkeys([*p.supersedes_premise_ids, *blk.supersedes_premise_ids])
                )
                new_scope_supersedes = list(
                    dict.fromkeys([*p.scope.supersedes_premise_ids, *blk.supersedes_premise_ids])
                )
                new_scope = p.scope.model_copy(
                    update={
                        "exclusive_groups": new_excl,
                        "effective_until": new_eff_until,
                        "revoked": new_revoked,
                        "supersedes_premise_ids": new_scope_supersedes,
                    }
                )
                merged_premises.append(
                    p.model_copy(
                        update={
                            "jaimini_tier": new_tier,
                            "scope": new_scope,
                            "supersedes_premise_ids": new_supersedes,
                        }
                    )
                )
            premises = merged_premises
            query_scope = SyadvadaScope(
                domain=ext.query_scope.domain,
                conditions=ext.query_scope.conditions | frozenset(merged_conditions),
                exclusive_groups={**ext.query_scope.exclusive_groups, **merged_excl_groups},
                temporal_epoch=(
                    resolved_epoch
                    if resolved_epoch is not None
                    else ext.query_scope.temporal_epoch
                ),
            )
            warrants = ext.warrants
            counterexamples = ext.counterexample_observations
            model_conf = ext.model_confidence

        pratyaksha_rep = verify_premises_pratyaksha(premises, source_map)
        mimamsa_res = resolve_mimamsa_conflicts(
            pratyaksha_rep.verified_premises,
            query_scope=query_scope,
            warrants=warrants,
        )
        nyaya_res = verify_nyaya_z3(
            mimamsa_res.resolved_premises,
            warrants,
            (target_pred, True),
            query_scope=query_scope,
            counterexample_observations=counterexamples,
        )
        decision = decide_verdict(
            nyaya_result=nyaya_res,
            mimamsa_result=mimamsa_res,
            target_predicate=target_pred,
            model_confidence=model_conf,
            confidence_threshold=threshold,
        )

        quote_by_id = {p.id: p.verbatim_quote or "" for p in pratyaksha_rep.verified_premises}
        verified_quotes = [
            VerifiedQuote(
                premise_id=item.premise_id,
                source_id=item.source_id,
                quote=quote_by_id.get(item.premise_id, ""),
                match_mode=item.match_mode,
            )
            for item in pratyaksha_rep.items
            if item.verified
        ]
        conflict_attributions = [
            {
                "predicate": c.predicate,
                "reason": c.reason,
                "attributions": [
                    {
                        "premise_id": a.premise_id,
                        "source_id": a.source_id,
                        "polarity": a.polarity,
                        "jaimini_tier": a.jaimini_tier.name,
                        "conditions": sorted(a.scope.conditions),
                    }
                    for a in c.attributions
                ],
            }
            for c in mimamsa_res.conflicts
        ]

        return ArbitrationReceipt(
            proposed_action=proposed_action,
            verdict=decision.verdict,
            confidence=decision.confidence,
            action_allowed=decision.verdict == VerdictState.SUPPORTED,
            verified_quotes=verified_quotes,
            winning_premise_ids=[p.id for p in mimamsa_res.resolved_premises],
            overridden_premise_ids=sorted(mimamsa_res.overridden_premise_ids),
            ignored_non_normative_blocks=ignored_ids,
            conflict_attributions=conflict_attributions,
            z3_proof_trace={
                "kb_consistent": nyaya_res.kb_consistent,
                "entails_target": nyaya_res.entails_target,
                "entails_negation": nyaya_res.entails_negation,
                "tarka_counterfactual_refuted": nyaya_res.tarka_counterfactual_refuted,
                "fallacy_details": {k.value: v for k, v in nyaya_res.fallacy_details.items()},
            },
            hetvabhasa_flags=nyaya_res.hetvabhasa_flags,
            diagnostic_metadata=nyaya_res.diagnostic_metadata,
            mimamsa_resolution_mechanism=[t.mechanism.value for t in mimamsa_res.telemetry],
            panini_violations=[],
            rationale=decision.reason,
        )

    async def aarbitrate_instructions(
        self,
        blocks: list[InstructionBlock],
        proposed_action: str,
        *,
        active_conditions: list[str] | None = None,
        temporal_epoch: int | None = None,
        confidence_threshold: float | None = None,
    ) -> ArbitrationReceipt:
        """Async variant of `arbitrate_instructions`."""
        return await asyncio.to_thread(
            self.arbitrate_instructions,
            blocks,
            proposed_action,
            active_conditions=active_conditions,
            temporal_epoch=temporal_epoch,
            confidence_threshold=confidence_threshold,
        )

    # ------------------------------------------------------------------
    # Pillar 3: Syadvada-Inspired Contextual Scope & Four-State Dispositions
    # ------------------------------------------------------------------

    def evaluate_perspectives(
        self,
        topic: str,
        sources: list[SourceDoc],
        *,
        confidence_threshold: float | None = None,
    ) -> PerspectiveReport:
        """Evaluate competing scoped perspectives without forcing false binary consensus."""
        threshold = (
            self.confidence_threshold if confidence_threshold is None else confidence_threshold
        )
        source_map = {
            doc.source_id: (f"{doc.title}\n{doc.text}" if doc.title else doc.text)
            for doc in sources
        }
        claim = f"Globally (across all scopes in the provided sources), {topic} holds unconditionally."
        user_prompt = f"CLAIM:\n{claim}\n\nSOURCES:\n{_format_sources(source_map)}"
        context_item = BenchmarkItem(
            id="sdk_perspectives",
            suite="sdk",
            claim=claim,
            sources=source_map,
            expected_verdict=VerdictState.CONDITIONAL_CONFLICT,
            category="syadvada_disjoint_scopes",
        )
        res = self._get_client().generate_structured(
            user_prompt,
            Stage1EpistemicExtraction,
            system_instruction=_IKS_EXTRACTION_SYSTEM_PROMPT,
            context_item=context_item,
        )
        ext, _ = canonicalize_stage1_extraction(res.parsed)
        pratyaksha_rep = verify_premises_pratyaksha(ext.premises, source_map)
        # Use unconstrained query_scope=None so disjoint valid scopes are preserved as Syadvada
        mimamsa_res = resolve_mimamsa_conflicts(
            pratyaksha_rep.verified_premises,
            query_scope=None,
            warrants=ext.warrants,
        )
        nyaya_res = verify_nyaya_z3(
            mimamsa_res.resolved_premises,
            ext.warrants,
            (ext.target_predicate, True),
            query_scope=None,
            counterexample_observations=ext.counterexample_observations,
        )
        decision = decide_verdict(
            nyaya_result=nyaya_res,
            mimamsa_result=mimamsa_res,
            target_predicate=ext.target_predicate,
            model_confidence=ext.model_confidence,
            confidence_threshold=threshold,
        )

        quote_by_id = {p.id: p.verbatim_quote or "" for p in pratyaksha_rep.verified_premises}
        verified_quotes = [
            VerifiedQuote(
                premise_id=item.premise_id,
                source_id=item.source_id,
                quote=quote_by_id.get(item.premise_id, ""),
                match_mode=item.match_mode,
            )
            for item in pratyaksha_rep.items
            if item.verified
        ]
        perspectives = [
            PerspectiveAttribution(
                premise_id=p.id,
                source_id=p.source_id,
                predicate=p.predicate,
                polarity=p.polarity,
                jaimini_tier=p.jaimini_tier,
                domain=p.scope.domain,
                conditions=sorted(p.scope.conditions),
                temporal_epoch=p.scope.temporal_epoch,
                quote=p.verbatim_quote,
            )
            for p in pratyaksha_rep.verified_premises
            if p.pratyaksha_verified is not False
        ]

        return PerspectiveReport(
            topic=topic,
            verdict=decision.verdict,
            confidence=decision.confidence,
            action_allowed=decision.verdict == VerdictState.SUPPORTED,
            verified_quotes=verified_quotes,
            perspectives=perspectives,
            conflict_preserved=decision.verdict == VerdictState.CONDITIONAL_CONFLICT,
            z3_proof_trace={
                "kb_consistent": nyaya_res.kb_consistent,
                "entails_target": nyaya_res.entails_target,
                "entails_negation": nyaya_res.entails_negation,
                "fallacy_details": {k.value: v for k, v in nyaya_res.fallacy_details.items()},
            },
            hetvabhasa_flags=nyaya_res.hetvabhasa_flags,
            diagnostic_metadata=nyaya_res.diagnostic_metadata,
            mimamsa_resolution_mechanism=[t.mechanism.value for t in mimamsa_res.telemetry],
            panini_violations=[],
            rationale=decision.reason,
        )

    async def aevaluate_perspectives(
        self,
        topic: str,
        sources: list[SourceDoc],
        *,
        confidence_threshold: float | None = None,
    ) -> PerspectiveReport:
        """Async variant of `evaluate_perspectives`."""
        return await asyncio.to_thread(
            self.evaluate_perspectives,
            topic,
            sources,
            confidence_threshold=confidence_threshold,
        )

    # ------------------------------------------------------------------
    # Pillar 4: Paninian Two-Pass State-Transition Verification
    # ------------------------------------------------------------------

    def verify_state_transition(
        self,
        initial_state: str | list[str],
        candidate_final_state: str | list[str],
        rule_specs: list[PaniniRuleSpec],
        *,
        proposed_trace: list[PaniniTraceStep] | None = None,
    ) -> StateVerificationReceipt:
        """Deterministically verify a two-pass Sapadasaptadhyayi -> Tripadi state transition."""
        init_tokens = _tokenize_state(initial_state)
        cand_tokens = _tokenize_state(candidate_final_state)
        res = verify_panini_execution(
            init_tokens,
            rule_specs,
            cand_tokens,
            proposed_trace=proposed_trace,
        )
        return StateVerificationReceipt(
            initial_state=init_tokens,
            candidate_final_state=cand_tokens,
            computed_final_state=res.computed_final_state,
            exact_match=res.exact_match,
            phase_leak_matched=res.phase_leak_matched,
            executed_trace=res.executed_trace,
            verdict=res.verdict,
            confidence=1.0 if res.verdict != VerdictState.INSUFFICIENT_ABSTAIN else 0.0,
            action_allowed=res.verdict == VerdictState.SUPPORTED,
            verified_quotes=[],
            z3_proof_trace={},
            hetvabhasa_flags=[],
            mimamsa_resolution_mechanism=[],
            panini_violations=[v.value for v in res.violations],
            rationale="; ".join(res.details),
        )

    async def averify_state_transition(
        self,
        initial_state: str | list[str],
        candidate_final_state: str | list[str],
        rule_specs: list[PaniniRuleSpec],
        *,
        proposed_trace: list[PaniniTraceStep] | None = None,
    ) -> StateVerificationReceipt:
        """Async variant of `verify_state_transition`."""
        return await asyncio.to_thread(
            self.verify_state_transition,
            initial_state,
            candidate_final_state,
            rule_specs,
            proposed_trace=proposed_trace,
        )

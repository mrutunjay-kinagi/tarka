"""Five-arm controlled experimental evaluation runners for Tarka.

All 5 arms share the exact same `LLMClient` interface and token/latency tracking:
  - `arm1_cot`: Standard Chain-of-Thought RAG returning 4-state verdict + confidence.
  - `arm2_generic_graph`: Non-IKS structured JSON evidence list + LLM verdict (structural control).
  - `arm3_western_canons`: Constrained extraction + Western legal canons (lex specialis +
    lex posterior ONLY) + Z3 verification.
  - `arm4_placebo_shuffled`: Constrained extraction + `mimamsa.py` with a fixed randomized
    permutation of Jaimini's 6 tiers + Z3 verification.
  - `arm5_tarka`: Full constrained Pydantic extraction -> `pratyaksha_check` ->
    canonical `mimamsa.py` (Jaimini 6-tier + Gunapradhana + Syadvada) -> `nyaya_z3` ->
    `abstention.py`.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict, Field

from tarka.benchmarks.synthetic_conflicts import BenchmarkItem
from tarka.extractors.llm_client import LLMClient
from tarka.extractors.pratyaksha_check import (
    verify_premises_pratyaksha,
    verify_quote_in_source,
)
from tarka.schemas.epistemic import (
    CoTVerdictOutput,
    EpistemicExtraction,
    GenericGraphOutput,
    HetvabhasaFlag,
    JaiminiTier,
    LiteralRef,
    PaniniStateExtraction,
    Premise,
    Stage1EpistemicExtraction,
    SyadvadaScope,
    TypedWarrant,
    UniversalWarrant,
    VerdictState,
    WesternCanonExtraction,
)
from tarka.solvers.abstention import decide_verdict
from tarka.solvers.mimamsa import (
    ResolutionMechanism,
    get_shuffled_tier_order,
    resolve_mimamsa_conflicts,
    resolve_western_canons,
)
from tarka.solvers.nyaya_z3 import parse_literal, verify_nyaya_z3
from tarka.solvers.panini_verifier import verify_panini_execution

_NON_IDENT_RE = re.compile(r"[^a-z0-9]+")
_STOP_TOKENS = frozenset({"is", "are", "was", "were", "the", "a", "an", "of", "to", "in", "on", "has", "have"})


def _norm_symbol(raw: str) -> str:
    """Normalize a symbol name to canonical snake_case."""
    return _NON_IDENT_RE.sub("_", raw.strip().lower()).strip("_")


def _match_declared(raw: str, declared_map: dict[str, str]) -> tuple[str, bool]:
    """Match a symbol against `declared_map` (exact normalized match or >=0.80 token Jaccard)."""
    norm = _norm_symbol(raw)
    if not norm:
        return norm, False
    if norm in declared_map:
        return declared_map[norm], True

    tokens = {t for t in norm.split("_") if t and t not in _STOP_TOKENS}
    if not tokens:
        return norm, False

    best_sym: str | None = None
    best_score = 0.0
    tied = False
    for decl_norm, decl_canon in declared_map.items():
        d_tokens = {t for t in decl_norm.split("_") if t and t not in _STOP_TOKENS}
        if not d_tokens:
            continue
        inter = len(tokens & d_tokens)
        union = len(tokens | d_tokens)
        score = inter / union if union else 0.0
        if score > best_score:
            best_score = score
            best_sym = decl_canon
            tied = False
        elif score == best_score and score > 0.0:
            tied = True

    if best_sym is not None and not tied and best_score >= 0.80:
        return best_sym, True
    return norm, False


def _compile_literal_ref(
    ref: LiteralRef,
    declared_pred_map: dict[str, str],
    undeclared_preds: list[str],
) -> tuple[str, bool]:
    """Normalize a LiteralRef (stripping any accidental negation prefix) and snap to symbol table."""
    inner_raw, inner_pol = parse_literal(ref.predicate)
    eff_pol = ref.polarity if inner_pol else (not ref.polarity)
    canon_pred, matched = _match_declared(inner_raw, declared_pred_map)
    if not matched and canon_pred and canon_pred not in undeclared_preds:
        undeclared_preds.append(canon_pred)
    return canon_pred, eff_pol


@dataclass(frozen=True)
class SymbolTableAudit:
    """Deterministic audit record of Stage-1 symbol-table canonicalization."""

    declared_predicates: list[str] = field(default_factory=list)
    declared_conditions: list[str] = field(default_factory=list)
    undeclared_predicates: list[str] = field(default_factory=list)
    dropped_undeclared_conditions: list[str] = field(default_factory=list)


def _canonicalize_warrants(
    typed_warrants: list[TypedWarrant],
    declared_pred_map: dict[str, str],
    declared_cond_map: dict[str, str],
    undeclared_preds: list[str],
    dropped_conds: list[str],
) -> list[UniversalWarrant]:
    warrants: list[UniversalWarrant] = []
    for tw in typed_warrants:
        ants: list[str] = []
        for lit in tw.antecedents:
            pred, pol = _compile_literal_ref(lit, declared_pred_map, undeclared_preds)
            ants.append(pred if pol else f"~{pred}")
        cons_pred, cons_pol = _compile_literal_ref(tw.consequent, declared_pred_map, undeclared_preds)
        valid_req_conds: list[str] = []
        for cond in tw.required_conditions:
            canon_c, matched = _match_declared(cond, declared_cond_map)
            if matched:
                if canon_c not in valid_req_conds:
                    valid_req_conds.append(canon_c)
            else:
                dropped_conds.append(cond)
        warrants.append(
            UniversalWarrant(
                id=tw.id,
                antecedents=ants,
                consequent=cons_pred,
                consequent_polarity=cons_pol,
                required_conditions=valid_req_conds,
                drshtanta_example=tw.drshtanta_example,
            )
        )
    return warrants


def canonicalize_stage1_extraction(
    raw: Stage1EpistemicExtraction,
) -> tuple[EpistemicExtraction, SymbolTableAudit]:
    """Deterministically enforce declared_predicates & declared_conditions on Stage-1 output."""
    declared_preds = [_norm_symbol(p) for p in raw.declared_predicates if _norm_symbol(p)]
    declared_conds = [_norm_symbol(c) for c in raw.declared_conditions if _norm_symbol(c)]
    pred_map = {p: p for p in declared_preds}
    cond_map = {c: c for c in declared_conds}

    undeclared_preds: list[str] = []
    dropped_conds: list[str] = []

    target_pred, target_matched = _match_declared(raw.target_predicate, pred_map)
    if not target_matched and target_pred:
        undeclared_preds.append(target_pred)

    # Canonicalize query_scope conditions (retain declared + any explicitly queried conditions)
    q_conds: set[str] = set()
    for c in raw.query_scope.conditions:
        canon_c, matched = _match_declared(c, cond_map)
        if canon_c:
            q_conds.add(canon_c)
            if not matched:
                cond_map[canon_c] = canon_c
    canon_query_scope = SyadvadaScope(
        domain=_norm_symbol(raw.query_scope.domain) or "general",
        conditions=frozenset(q_conds),
        exclusive_groups={
            _norm_symbol(k): _norm_symbol(v)
            for k, v in raw.query_scope.exclusive_groups.items()
            if _norm_symbol(k) and _norm_symbol(v)
        },
        temporal_epoch=raw.query_scope.temporal_epoch,
        effective_until=raw.query_scope.effective_until,
        revoked=raw.query_scope.revoked,
        supersedes_premise_ids=list(raw.query_scope.supersedes_premise_ids),
        authority_rank=raw.query_scope.authority_rank,
    )

    canon_premises: list[Premise] = []
    for p in raw.premises:
        p_raw, p_inner_pol = parse_literal(p.predicate)
        eff_pol = p.polarity if p_inner_pol else (not p.polarity)
        canon_pred, matched = _match_declared(p_raw, pred_map)
        if not matched and canon_pred and canon_pred not in undeclared_preds:
            undeclared_preds.append(canon_pred)
        p_conds: set[str] = set()
        for c in p.scope.conditions:
            canon_c, _ = _match_declared(c, cond_map)
            if canon_c:
                p_conds.add(canon_c)
        canon_premises.append(
            p.model_copy(
                update={
                    "predicate": canon_pred or p.predicate,
                    "polarity": eff_pol,
                    "scope": SyadvadaScope(
                        domain=_norm_symbol(p.scope.domain) or "general",
                        conditions=frozenset(p_conds),
                        exclusive_groups={
                            _norm_symbol(k): _norm_symbol(v)
                            for k, v in p.scope.exclusive_groups.items()
                            if _norm_symbol(k) and _norm_symbol(v)
                        },
                        temporal_epoch=p.scope.temporal_epoch,
                        effective_until=p.scope.effective_until,
                        revoked=p.scope.revoked,
                        supersedes_premise_ids=list(p.scope.supersedes_premise_ids),
                        authority_rank=p.scope.authority_rank,
                    ),
                }
            )
        )

    canon_warrants = _canonicalize_warrants(
        raw.warrants, pred_map, cond_map, undeclared_preds, dropped_conds
    )

    canon_obs: list[dict[str, bool]] = []
    for obs in raw.counterexample_observations:
        rec: dict[str, bool] = {}
        for lit in obs.assignments:
            pred, pol = _compile_literal_ref(lit, pred_map, undeclared_preds)
            if pred:
                rec[pred] = pol
        if rec:
            canon_obs.append(rec)

    extraction = EpistemicExtraction(
        target_predicate=target_pred or raw.target_predicate,
        target_polarity=True,
        query_scope=canon_query_scope,
        premises=canon_premises,
        warrants=canon_warrants,
        counterexample_observations=canon_obs,
        model_confidence=raw.model_confidence,
        rationale=raw.rationale,
    )
    audit = SymbolTableAudit(
        declared_predicates=declared_preds,
        declared_conditions=declared_conds,
        undeclared_predicates=undeclared_preds,
        dropped_undeclared_conditions=dropped_conds,
    )
    return extraction, audit


def canonicalize_western_extraction(
    raw: WesternCanonExtraction,
    *,
    domain: str,
) -> tuple[str, SyadvadaScope, list[Premise], list[UniversalWarrant], SymbolTableAudit]:
    """Deterministically enforce declared_predicates & declared_conditions for Arm 3."""
    declared_preds = [_norm_symbol(p) for p in raw.declared_predicates if _norm_symbol(p)]
    declared_conds = [_norm_symbol(c) for c in raw.declared_conditions if _norm_symbol(c)]
    pred_map = {p: p for p in declared_preds}
    cond_map = {c: c for c in declared_conds}

    undeclared_preds: list[str] = []
    dropped_conds: list[str] = []

    target_pred, target_matched = _match_declared(raw.target_predicate, pred_map)
    if not target_matched and target_pred:
        undeclared_preds.append(target_pred)

    q_conds: set[str] = set()
    for c in raw.query_conditions:
        canon_c, matched = _match_declared(c, cond_map)
        if canon_c:
            q_conds.add(canon_c)
            if not matched:
                cond_map[canon_c] = canon_c

    query_scope = SyadvadaScope(
        domain=_norm_symbol(domain) or "general",
        conditions=frozenset(q_conds),
        temporal_epoch=raw.query_epoch,
    )

    premises: list[Premise] = []
    for r in raw.rules:
        r_raw, r_inner_pol = parse_literal(r.predicate)
        eff_pol = r.polarity if r_inner_pol else (not r.polarity)
        canon_pred, matched = _match_declared(r_raw, pred_map)
        if not matched and canon_pred and canon_pred not in undeclared_preds:
            undeclared_preds.append(canon_pred)
        r_conds = {_match_declared(c, cond_map)[0] for c in r.conditions if _norm_symbol(c)}
        premises.append(
            Premise(
                id=r.id,
                predicate=canon_pred or r.predicate,
                polarity=eff_pol,
                pramana=r.pramana,
                jaimini_tier=JaiminiTier.SHRUTI_EXPLICIT,
                scope=SyadvadaScope(
                    domain=_norm_symbol(domain) or "general",
                    conditions=frozenset(r_conds),
                    exclusive_groups={
                        _norm_symbol(k): _norm_symbol(v)
                        for k, v in r.exclusive_groups.items()
                        if _norm_symbol(k) and _norm_symbol(v)
                    },
                    temporal_epoch=r.temporal_epoch,
                    effective_until=r.effective_until,
                    revoked=r.revoked,
                    supersedes_premise_ids=list(r.supersedes_premise_ids),
                ),
                verbatim_quote=r.verbatim_quote,
                source_id=r.source_id,
                supersedes_premise_ids=list(r.supersedes_premise_ids),
            )
        )

    warrants = _canonicalize_warrants(
        raw.warrants, pred_map, cond_map, undeclared_preds, dropped_conds
    )
    audit = SymbolTableAudit(
        declared_predicates=declared_preds,
        declared_conditions=declared_conds,
        undeclared_predicates=undeclared_preds,
        dropped_undeclared_conditions=dropped_conds,
    )
    return target_pred or raw.target_predicate, query_scope, premises, warrants, audit


class ResolutionTelemetryItem(BaseModel):
    """Serializable per-decision conflict resolution telemetry item."""

    model_config = ConfigDict(extra="forbid")

    predicate: str
    mechanism: ResolutionMechanism
    winner_ids: list[str]
    loser_ids: list[str]
    detail: str


class ArmPrediction(BaseModel):
    """Per-item evaluation output from any experimental arm."""

    model_config = ConfigDict(extra="forbid")

    item_id: str
    arm: str
    predicted_verdict: VerdictState
    expected_verdict: VerdictState
    confidence: float = Field(..., ge=0.0, le=1.0)
    category: str
    is_probe: bool | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    unsupported_assertion: bool = False
    hetvabhasa_flags: list[HetvabhasaFlag] = Field(default_factory=list)
    resolution_telemetry: list[ResolutionTelemetryItem] = Field(default_factory=list)
    pratyaksha_failed_ids: list[str] = Field(default_factory=list)
    debug_trace: dict[str, object] = Field(default_factory=dict)
    rationale: str = ""

    @property
    def is_correct(self) -> bool:
        return self.predicted_verdict == self.expected_verdict


def _format_sources(sources: dict[str, str]) -> str:
    return "\n".join(f"[{sid}]: {text}" for sid, text in sources.items())


def _has_any_verified_quote(quotes: list[str], sources: dict[str, str]) -> bool:
    for quote in quotes:
        for src_text in sources.values():
            ok, _ = verify_quote_in_source(quote, src_text)
            if ok:
                return True
    return False


# ---------------------------------------------------------------------------
# Arm 1: Baseline Chain-of-Thought RAG
# ---------------------------------------------------------------------------


def arm1_cot(
    item: BenchmarkItem,
    client: LLMClient,
    *,
    confidence_threshold: float = 0.0,
) -> ArmPrediction:
    """Standard Chain-of-Thought RAG prompt returning 4-state verdict + confidence."""
    system_prompt = (
        "You are a careful verification assistant. Read the sources and the claim, "
        "reason step by step, and output a JSON verdict among SUPPORTED, REFUTED, "
        "CONDITIONAL_CONFLICT, or INSUFFICIENT_ABSTAIN with a confidence in [0, 1] "
        "and verbatim cited_quotes."
    )
    user_prompt = f"CLAIM:\n{item.claim}\n\nSOURCES:\n{_format_sources(item.sources)}"
    res = client.generate_structured(
        user_prompt,
        CoTVerdictOutput,
        system_instruction=system_prompt,
        context_item=item,
    )
    out = res.parsed
    verdict = out.verdict
    if verdict in {VerdictState.SUPPORTED, VerdictState.REFUTED} and out.confidence < confidence_threshold:
        verdict = VerdictState.INSUFFICIENT_ABSTAIN

    # Audit whether an assertive verdict lacks any verified verbatim quote
    assertive = verdict in {VerdictState.SUPPORTED, VerdictState.REFUTED}
    has_grounded_quote = _has_any_verified_quote(out.cited_quotes, item.sources)
    unsupported = assertive and not has_grounded_quote

    return ArmPrediction(
        item_id=item.id,
        arm="arm1_cot",
        predicted_verdict=verdict,
        expected_verdict=item.expected_verdict,
        confidence=out.confidence,
        category=item.category,
        is_probe=item.is_probe,
        prompt_tokens=res.prompt_tokens,
        completion_tokens=res.completion_tokens,
        total_tokens=res.total_tokens,
        latency_ms=res.latency_ms,
        unsupported_assertion=unsupported,
        hetvabhasa_flags=[],
        rationale=out.reasoning,
    )


# ---------------------------------------------------------------------------
# Arm 2: Generic-Graph Structural Control (Non-IKS JSON Evidence List)
# ---------------------------------------------------------------------------


def arm2_generic_graph(
    item: BenchmarkItem,
    client: LLMClient,
    *,
    confidence_threshold: float = 0.0,
) -> ArmPrediction:
    """Non-IKS structured JSON evidence list (supporting/contradicting) + LLM verdict."""
    system_prompt = (
        "Extract structured evidence_items (each with claim_text, stance in "
        "{supporting, contradicting, neutral}, source_id, and verbatim quote), "
        "then output a final verdict in {SUPPORTED, REFUTED, CONDITIONAL_CONFLICT, "
        "INSUFFICIENT_ABSTAIN} and confidence in [0, 1]."
    )
    user_prompt = f"CLAIM:\n{item.claim}\n\nSOURCES:\n{_format_sources(item.sources)}"
    res = client.generate_structured(
        user_prompt,
        GenericGraphOutput,
        system_instruction=system_prompt,
        context_item=item,
    )
    out = res.parsed
    verdict = out.verdict
    if verdict in {VerdictState.SUPPORTED, VerdictState.REFUTED} and out.confidence < confidence_threshold:
        verdict = VerdictState.INSUFFICIENT_ABSTAIN

    assertive = verdict in {VerdictState.SUPPORTED, VerdictState.REFUTED}
    quotes = [ev.quote for ev in out.evidence_items if ev.quote]
    has_grounded_quote = _has_any_verified_quote(quotes, item.sources)
    unsupported = assertive and not has_grounded_quote

    return ArmPrediction(
        item_id=item.id,
        arm="arm2_generic_graph",
        predicted_verdict=verdict,
        expected_verdict=item.expected_verdict,
        confidence=out.confidence,
        category=item.category,
        is_probe=item.is_probe,
        prompt_tokens=res.prompt_tokens,
        completion_tokens=res.completion_tokens,
        total_tokens=res.total_tokens,
        latency_ms=res.latency_ms,
        unsupported_assertion=unsupported,
        hetvabhasa_flags=[],
        rationale=out.reasoning,
    )


# ---------------------------------------------------------------------------
# Arm 3: Western Legal Canons (Lex Specialis + Lex Posterior ONLY)
# ---------------------------------------------------------------------------


_WESTERN_EXTRACTION_SYSTEM_PROMPT = (
    "Extract a strict WesternCanonExtraction JSON object from the claim and sources.\n"
    "CRITICAL RULE — DO NOT RESOLVE CONFLICTS YOURSELF DURING EXTRACTION: Your sole role is "
    "exhaustive, faithful extraction of all candidate assertions, rules, and clauses across every "
    "source block so the downstream deterministic solver performs arbitration.\n"
    "1. FIRST populate `declared_predicates`: a closed list of concise snake_case propositional "
    "atoms representing the core claims and actions in the text. Whenever two statements express "
    "opposing stances on the same proposition or action, map BOTH to the exact same predicate in "
    "`declared_predicates` with opposing `polarity` (`true` vs `false`).\n"
    "2. SECOND populate `declared_conditions`: ONLY genuine applicability or context qualifiers "
    "(short snake_case tags). Leave `[]` when no qualifiers exist. NEVER put prose justifications "
    "into conditions.\n"
    "3. Set `target_predicate` to the positive proposition being tested (NEVER negate "
    "`target_predicate` to match a refuted conclusion, and NEVER fabricate unstated facts as rules).\n"
    "4. Populate `source_block_audits` with one entry for every `[source_id]` block in SOURCES, "
    "recording whether it contains title/heading assertions and/or body assertions and listing every "
    "`rule.id` extracted from that block.\n"
    "5. Extract every candidate rule or factual assertion from every source block into `rules` "
    "using ONLY `declared_predicates` and `declared_conditions`. Both `PRATYAKSHA_DIRECT` and "
    "`SHABDA_AXIOM` rules MUST carry an exact substring `verbatim_quote` from `source_id`. Set "
    "`effective_until` or `revoked=true` when a rule states an explicit expiration or revocation. "
    "Put universal `if-then` rules in `warrants`, NOT `rules`. Do NOT assign structural "
    "text-hierarchy tiers (resolved strictly via lex specialis & lex posterior).\n"
    "6. Extract each logical implication as a `TypedWarrant` with `antecedents: [{predicate, polarity}]` "
    "and `consequent: {predicate, polarity}` using ONLY `declared_predicates`, with `required_conditions` "
    "empty `[]` unless gated by an explicit tag in `declared_conditions`."
)


def arm3_western_canons(
    item: BenchmarkItem,
    client: LLMClient,
    *,
    confidence_threshold: float = 0.0,
) -> ArmPrediction:
    """Structured extraction + Western canons (lex specialis & lex posterior) + Z3."""
    user_prompt = f"CLAIM:\n{item.claim}\n\nSOURCES:\n{_format_sources(item.sources)}"
    res = client.generate_structured(
        user_prompt,
        WesternCanonExtraction,
        system_instruction=_WESTERN_EXTRACTION_SYSTEM_PROMPT,
        context_item=item,
    )
    target_pred, query_scope, premises, warrants, sym_audit = canonicalize_western_extraction(
        res.parsed, domain=item.suite
    )
    pratyaksha_rep = verify_premises_pratyaksha(premises, item.sources)
    western_res = resolve_western_canons(
        pratyaksha_rep.verified_premises,
        query_scope=query_scope,
        warrants=warrants,
    )
    nyaya_res = verify_nyaya_z3(
        western_res.resolved_premises,
        warrants,
        (target_pred, True),
        query_scope=query_scope,
    )
    decision = decide_verdict(
        nyaya_result=nyaya_res,
        mimamsa_result=western_res,
        target_predicate=target_pred,
        model_confidence=res.parsed.model_confidence,
        confidence_threshold=confidence_threshold,
    )
    assertive = decision.verdict in {VerdictState.SUPPORTED, VerdictState.REFUTED}
    unsupported = assertive and (not pratyaksha_rep.all_verified)

    return ArmPrediction(
        item_id=item.id,
        arm="arm3_western_canons",
        predicted_verdict=decision.verdict,
        expected_verdict=item.expected_verdict,
        confidence=decision.confidence,
        category=item.category,
        is_probe=item.is_probe,
        prompt_tokens=res.prompt_tokens,
        completion_tokens=res.completion_tokens,
        total_tokens=res.total_tokens,
        latency_ms=res.latency_ms,
        unsupported_assertion=unsupported,
        hetvabhasa_flags=nyaya_res.hetvabhasa_flags,
        resolution_telemetry=[
            ResolutionTelemetryItem(
                predicate=t.predicate,
                mechanism=t.mechanism,
                winner_ids=t.winner_ids,
                loser_ids=t.loser_ids,
                detail=t.detail,
            )
            for t in western_res.telemetry
        ],
        pratyaksha_failed_ids=pratyaksha_rep.failed_premise_ids,
        debug_trace={
            "target": [target_pred, True],
            "symbol_table": {
                "declared_predicates": sym_audit.declared_predicates,
                "declared_conditions": sym_audit.declared_conditions,
                "undeclared_predicates": sym_audit.undeclared_predicates,
                "dropped_undeclared_conditions": sym_audit.dropped_undeclared_conditions,
            },
            "premise_predicates": [
                {
                    "id": p.id,
                    "predicate": p.predicate,
                    "polarity": p.polarity,
                    "pramana": p.pramana.value,
                    "verified": p.pratyaksha_verified,
                    "quote": p.verbatim_quote,
                    "source_id": p.source_id,
                }
                for p in pratyaksha_rep.verified_premises
            ],
            "warrants": [
                {
                    "id": w.id,
                    "antecedents": w.antecedents,
                    "consequent": w.consequent,
                    "consequent_polarity": w.consequent_polarity,
                    "required_conditions": w.required_conditions,
                }
                for w in warrants
            ],
            "z3": {
                "kb_consistent": nyaya_res.kb_consistent,
                "entails_target": nyaya_res.entails_target,
                "entails_negation": nyaya_res.entails_negation,
                "tarka_refuted": nyaya_res.tarka_counterfactual_refuted,
                "fallacy_details": {
                    k.value: v for k, v in nyaya_res.fallacy_details.items()
                },
            },
        },
        rationale=decision.reason,
    )


# ---------------------------------------------------------------------------
# Shared Stage-1 Prompt & Symbolic Execution for Arms 4 & 5
# ---------------------------------------------------------------------------

_IKS_EXTRACTION_SYSTEM_PROMPT = (
    "Extract a strict Stage1EpistemicExtraction JSON object from the claim and sources.\n"
    "CRITICAL RULE — DO NOT RESOLVE CONFLICTS YOURSELF DURING EXTRACTION: Never drop or pre-filter "
    "a conflicting heading, general rule, or contextual statement. Extract every candidate statement "
    "expressing a factual claim, obligation, permission, prohibition, capability constraint, or scope "
    "condition from every source block so the downstream deterministic solver arbitrates them.\n"
    "1. FIRST populate `declared_predicates`: a closed list of concise snake_case propositional "
    "atoms representing the core propositions and actions in the text. Whenever two statements across "
    "or within source blocks take opposing stances on the same proposition or action, map BOTH to the "
    "exact same `predicate` from `declared_predicates` with opposing `polarity` (`true` vs `false`).\n"
    "2. SECOND populate `declared_conditions`: ONLY genuine applicability or context qualifiers "
    "(short snake_case tags). Leave `[]` when no qualifiers apply. NEVER put prose explanations, "
    "rule names, or tautologies into conditions.\n"
    "3. Set `target_predicate` to the positive proposition asserted by the CLAIM (NEVER negate "
    "`target_predicate` to match a refuted conclusion, and NEVER fabricate unstated facts as a "
    "Premise). Use `query_scope.domain='general'` unless opposing rules explicitly contrast domains.\n"
    "4. Populate `source_block_audits` with one entry for every `[source_id]` block in SOURCES, "
    "recording whether that block contains title/heading assertions (`has_header_or_title_claim`) "
    "and/or body assertions (`has_operative_or_context_claim`), and listing all `premise.id`s "
    "extracted from that block.\n"
    "5. Extract every candidate premise from every source block into `premises`. Both "
    "`PRATYAKSHA_DIRECT` and `SHABDA_AXIOM` premises MUST carry an exact substring `verbatim_quote` "
    "copied verbatim from `source_id` that directly states that assertion (universal `if-then` rules "
    "belong in `warrants`, NOT `premises`). Populate `scope.effective_until` or `scope.revoked=true` "
    "when a source explicitly states an expiration or revocation. Assign `JaiminiTier` strictly by "
    "textual form:\n"
    "   - `1` (`SHRUTI_EXPLICIT`): explicit operative statement or binding rule\n"
    "   - `2` (`LINGA_IMPLICATION`): capacity- or implication-based technical constraint\n"
    "   - `3` (`VAKYA_SYNTAX`): syntactically connected conditional or qualifying clause\n"
    "   - `4` (`PRAKARANA_CONTEXT`): surrounding procedural or contextual guidance\n"
    "   - `5` (`STHANA_POSITION`): positional or appendix default\n"
    "   - `6` (`SAMAKHYA_TITLE_LABEL`): title, heading, or label\n"
    "   When a heading/label and a body statement express opposing stances on the same proposition, "
    "extract BOTH as separate Premises on the same predicate with their respective textual tiers.\n"
    "6. Extract each logical implication as a `TypedWarrant` with `antecedents: [{predicate, polarity}]` "
    "and `consequent: {predicate, polarity}` referencing ONLY `declared_predicates` (express negations "
    "via `polarity=false`), with `required_conditions=[]` unless gated by an explicit tag in "
    "`declared_conditions`. Record any falsifying counterexample instance in "
    "`counterexample_observations` using `assignments: [{predicate, polarity}]`."
)


_PANINI_EXTRACTION_SYSTEM_PROMPT = (
    "Extract a strict PaniniStateExtraction JSON object from the claim and sources:\n"
    "1. Extract `initial_state` as the exact ordered list of space-separated symbols from `[INITIAL_STATE]`.\n"
    "2. Extract `candidate_final_state` as the exact ordered list of symbols proposed in the CLAIM.\n"
    "3. Extract EVERY rewrite rule from `[RULES]` into `rules` with exact `rule_id`, `phase` "
    "(`PHASE_1` or `PHASE_2_LINEAR`), integer `order_index`, `lhs` token list, `rhs` token list "
    "(use `[]` when rhs is `<EMPTY>`), `source_id='RULES'`, and exact `verbatim_quote` copied from `[RULES]`.\n"
    "4. Leave `proposed_trace` empty `[]` (the deterministic two-pass Paninian engine will execute "
    "and verify the derivation)."
)


def _run_panini_symbolic_arm(
    item: BenchmarkItem,
    client: LLMClient,
    *,
    arm_name: str,
    confidence_threshold: float,
) -> ArmPrediction:
    user_prompt = f"CLAIM:\n{item.claim}\n\nSOURCES:\n{_format_sources(item.sources)}"
    res = client.generate_structured(
        user_prompt,
        PaniniStateExtraction,
        system_instruction=_PANINI_EXTRACTION_SYSTEM_PROMPT,
        context_item=item,
    )
    ext = res.parsed

    # Stage 2a: Deterministic verbatim quote verification on every extracted rule spec
    failed_rule_ids: list[str] = []
    for r in ext.rules:
        src_text = item.sources.get(r.source_id) or item.sources.get("RULES")
        ok, _ = verify_quote_in_source(r.verbatim_quote, src_text)
        if not ok:
            failed_rule_ids.append(r.rule_id)

    # Stage 2b: Deterministic Paninian two-pass execution & asiddha verification
    ver_res = verify_panini_execution(
        ext.initial_state,
        ext.rules,
        ext.candidate_final_state,
        proposed_trace=ext.proposed_trace,
        ungrounded_rule_ids=failed_rule_ids,
    )
    verdict = ver_res.verdict
    conf = max(0.0, min(1.0, float(ext.model_confidence)))
    if verdict in {VerdictState.SUPPORTED, VerdictState.REFUTED} and conf < confidence_threshold:
        verdict = VerdictState.INSUFFICIENT_ABSTAIN

    assertive = verdict in {VerdictState.SUPPORTED, VerdictState.REFUTED}
    unsupported = assertive and bool(failed_rule_ids)

    return ArmPrediction(
        item_id=item.id,
        arm=arm_name,
        predicted_verdict=verdict,
        expected_verdict=item.expected_verdict,
        confidence=conf if verdict != VerdictState.INSUFFICIENT_ABSTAIN else min(conf, 0.5),
        category=item.category,
        is_probe=item.is_probe,
        prompt_tokens=res.prompt_tokens,
        completion_tokens=res.completion_tokens,
        total_tokens=res.total_tokens,
        latency_ms=res.latency_ms,
        unsupported_assertion=unsupported,
        hetvabhasa_flags=[HetvabhasaFlag.SADHYASAMA_UNPROVED] if failed_rule_ids else [],
        pratyaksha_failed_ids=failed_rule_ids,
        debug_trace={
            "initial_state": ext.initial_state,
            "candidate_final_state": ext.candidate_final_state,
            "computed_final_state": ver_res.computed_final_state,
            "phase_leak_matched": ver_res.phase_leak_matched,
            "violations": [v.value for v in ver_res.violations],
            "executed_trace": [s.model_dump() for s in ver_res.executed_trace],
            "details": ver_res.details,
        },
        rationale="; ".join(ver_res.details),
    )


def _run_epistemic_symbolic_arm(
    item: BenchmarkItem,
    client: LLMClient,
    *,
    arm_name: str,
    custom_tier_order: list[JaiminiTier] | None,
    confidence_threshold: float,
) -> ArmPrediction:
    if item.suite == "panini":
        return _run_panini_symbolic_arm(
            item,
            client,
            arm_name=arm_name,
            confidence_threshold=confidence_threshold,
        )
    user_prompt = f"CLAIM:\n{item.claim}\n\nSOURCES:\n{_format_sources(item.sources)}"
    res = client.generate_structured(
        user_prompt,
        Stage1EpistemicExtraction,
        system_instruction=_IKS_EXTRACTION_SYSTEM_PROMPT,
        context_item=item,
    )
    ext, sym_audit = canonicalize_stage1_extraction(res.parsed)

    # Stage 2a: Deterministic Pratyaksha verbatim span verification
    pratyaksha_rep = verify_premises_pratyaksha(ext.premises, item.sources)

    # Stage 2b: Deterministic Mimamsa conflict resolution (Gunapradhana + Jaimini + Syadvada)
    mimamsa_res = resolve_mimamsa_conflicts(
        pratyaksha_rep.verified_premises,
        query_scope=ext.query_scope,
        custom_tier_order=custom_tier_order,
        warrants=ext.warrants,
    )

    # Stage 2c: Deterministic Navya-Nyaya Z3 SMT verification (Vyapti + Tarka + 5 Hetvabhasa)
    nyaya_res = verify_nyaya_z3(
        mimamsa_res.resolved_premises,
        ext.warrants,
        (ext.target_predicate, ext.target_polarity),
        query_scope=ext.query_scope,
        counterexample_observations=ext.counterexample_observations,
    )

    # Stage 3: Four-state (T, F) evidence-disposition & abstention gate
    decision = decide_verdict(
        nyaya_result=nyaya_res,
        mimamsa_result=mimamsa_res,
        target_predicate=ext.target_predicate,
        model_confidence=ext.model_confidence,
        confidence_threshold=confidence_threshold,
    )
    assertive = decision.verdict in {VerdictState.SUPPORTED, VerdictState.REFUTED}
    unsupported = assertive and (not pratyaksha_rep.all_verified)
    persisted_extraction = ext.model_copy(
        update={"premises": pratyaksha_rep.verified_premises}
    ).model_dump(mode="json")

    return ArmPrediction(
        item_id=item.id,
        arm=arm_name,
        predicted_verdict=decision.verdict,
        expected_verdict=item.expected_verdict,
        confidence=decision.confidence,
        category=item.category,
        is_probe=item.is_probe,
        prompt_tokens=res.prompt_tokens,
        completion_tokens=res.completion_tokens,
        total_tokens=res.total_tokens,
        latency_ms=res.latency_ms,
        unsupported_assertion=unsupported,
        hetvabhasa_flags=nyaya_res.hetvabhasa_flags,
        resolution_telemetry=[
            ResolutionTelemetryItem(
                predicate=t.predicate,
                mechanism=t.mechanism,
                winner_ids=t.winner_ids,
                loser_ids=t.loser_ids,
                detail=t.detail,
            )
            for t in mimamsa_res.telemetry
        ],
        pratyaksha_failed_ids=pratyaksha_rep.failed_premise_ids,
        debug_trace={
            "target": [ext.target_predicate, ext.target_polarity],
            "canonical_extraction": persisted_extraction,
            "source_block_audits": [a.model_dump() for a in res.parsed.source_block_audits],
            "symbol_table": {
                "declared_predicates": sym_audit.declared_predicates,
                "declared_conditions": sym_audit.declared_conditions,
                "undeclared_predicates": sym_audit.undeclared_predicates,
                "dropped_undeclared_conditions": sym_audit.dropped_undeclared_conditions,
            },
            "premise_predicates": [
                {
                    "id": p.id,
                    "predicate": p.predicate,
                    "polarity": p.polarity,
                    "pramana": p.pramana.value,
                    "tier": p.jaimini_tier.name,
                    "verified": p.pratyaksha_verified,
                    "quote": p.verbatim_quote,
                    "source_id": p.source_id,
                }
                for p in pratyaksha_rep.verified_premises
            ],
            "warrants": [
                {
                    "id": w.id,
                    "antecedents": w.antecedents,
                    "consequent": w.consequent,
                    "consequent_polarity": w.consequent_polarity,
                    "required_conditions": w.required_conditions,
                }
                for w in ext.warrants
            ],
            "counterexample_observations": ext.counterexample_observations,
            "z3": {
                "kb_consistent": nyaya_res.kb_consistent,
                "entails_target": nyaya_res.entails_target,
                "entails_negation": nyaya_res.entails_negation,
                "tarka_refuted": nyaya_res.tarka_counterfactual_refuted,
                "fallacy_details": {
                    k.value: v for k, v in nyaya_res.fallacy_details.items()
                },
            },
        },
        rationale=decision.reason,
    )


def arm4_placebo_shuffled(
    item: BenchmarkItem,
    client: LLMClient,
    *,
    shuffle_seed: int = 42,
    confidence_threshold: float = 0.0,
) -> ArmPrediction:
    """Placebo control: identical extraction + Z3, but randomized Jaimini tier permutation."""
    shuffled_order = get_shuffled_tier_order(seed=shuffle_seed)
    return _run_epistemic_symbolic_arm(
        item,
        client,
        arm_name="arm4_placebo_shuffled",
        custom_tier_order=shuffled_order,
        confidence_threshold=confidence_threshold,
    )


def arm5_tarka(
    item: BenchmarkItem,
    client: LLMClient,
    *,
    confidence_threshold: float = 0.0,
) -> ArmPrediction:
    """Full Tarka: Pydantic extraction -> Pratyaksha -> Mimamsa -> Nyaya Z3 -> Abstention."""
    return _run_epistemic_symbolic_arm(
        item,
        client,
        arm_name="arm5_tarka",
        custom_tier_order=None,
        confidence_threshold=confidence_threshold,
    )


ArmRunner = Callable[..., ArmPrediction]

ALL_ARMS: tuple[str, ...] = (
    "arm1_cot",
    "arm2_generic_graph",
    "arm3_western_canons",
    "arm4_placebo_shuffled",
    "arm5_tarka",
)

ARM_REGISTRY: dict[str, ArmRunner] = {
    "arm1_cot": arm1_cot,
    "arm2_generic_graph": arm2_generic_graph,
    "arm3_western_canons": arm3_western_canons,
    "arm4_placebo_shuffled": arm4_placebo_shuffled,
    "arm5_tarka": arm5_tarka,
}

ARM_ALIASES: dict[str, str] = {
    "arm1": "arm1_cot",
    "cot": "arm1_cot",
    "arm2": "arm2_generic_graph",
    "graph": "arm2_generic_graph",
    "arm3": "arm3_western_canons",
    "western": "arm3_western_canons",
    "arm4": "arm4_placebo_shuffled",
    "placebo": "arm4_placebo_shuffled",
    "arm5": "arm5_tarka",
    "tarka": "arm5_tarka",
    "iks": "arm5_tarka",
}


def resolve_arm_names(arms_spec: str) -> list[str]:
    """Parse `--arms` CLI spec ('all' or comma-separated names/aliases) into canonical arm names."""
    cleaned = arms_spec.strip().lower()
    if cleaned == "all":
        return list(ALL_ARMS)
    names: list[str] = []
    for tok in cleaned.split(","):
        key = tok.strip()
        if not key:
            continue
        canonical = ARM_ALIASES.get(key, key)
        if canonical not in ARM_REGISTRY:
            raise ValueError(
                f"Unknown arm '{tok}'. Valid arms: {', '.join(ALL_ARMS)} (or 'all')."
            )
        if canonical not in names:
            names.append(canonical)
    if not names:
        raise ValueError("No valid arms specified.")
    return names


def run_evaluation(
    items: list[BenchmarkItem],
    client: LLMClient,
    *,
    arm_names: list[str] | None = None,
    confidence_threshold: float = 0.0,
    max_workers: int = 1,
) -> dict[str, list[ArmPrediction]]:
    """Run all requested experimental arms across `items` (preserving deterministic order)."""
    selected = arm_names or list(ALL_ARMS)
    results: dict[str, list[ArmPrediction]] = {}
    for arm_name in selected:
        runner = ARM_REGISTRY[arm_name]
        if max_workers <= 1 or len(items) <= 1:
            preds = [
                runner(item, client, confidence_threshold=confidence_threshold) for item in items
            ]
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                preds = list(
                    pool.map(
                        lambda it, r=runner: r(it, client, confidence_threshold=confidence_threshold),
                        items,
                    )
                )
        results[arm_name] = preds
    return results

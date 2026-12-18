"""Four-state (T, F) evidence-disposition and confidence-thresholded abstention gate.

Combines Mimamsa-inspired conflict resolution and Z3 propositional entailment into a
deterministic four-state (T, F) evidence-disposition verdict:
  - CONDITIONAL_CONFLICT: Explicitly disjoint scopes or tied specificity/JaiminiTier.
  - REFUTED: Z3 proves Not(target) (VIRUDDHA_CONTRADICTORY) with no blocking diagnostics.
  - SUPPORTED: Z3 proves target (Tarka counterfactual UNSAT) with zero blocking diagnostics.
  - INSUFFICIENT_ABSTAIN: Any non-VIRUDDHA diagnostic flag, unproved Z3 entailment,
    inconsistent KB, or model confidence below calibrated threshold.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from tarka.schemas.epistemic import HetvabhasaFlag, VerdictState
from tarka.solvers.mimamsa import MimamsaResolutionResult
from tarka.solvers.nyaya_z3 import NyayaZ3Result


@dataclass(frozen=True)
class AbstentionDecision:
    """Final solver-backed Nirnaya verdict with confidence and audit trace."""

    verdict: VerdictState
    confidence: float
    abstained: bool
    reason: str
    blocking_flags: list[HetvabhasaFlag] = field(default_factory=list)


def decide_verdict(
    *,
    nyaya_result: NyayaZ3Result | None = None,
    mimamsa_result: MimamsaResolutionResult | None = None,
    target_predicate: str | None = None,
    model_confidence: float = 1.0,
    confidence_threshold: float = 0.0,
) -> AbstentionDecision:
    """Apply the epistemic & confidence gate to produce a deterministic 4-state verdict."""
    clamped_conf = max(0.0, min(1.0, float(model_confidence)))
    target_pred = (
        target_predicate
        if target_predicate is not None
        else (nyaya_result.target_predicate if nyaya_result is not None else None)
    )

    # 1. Calibrated confidence threshold gate applies uniformly before emitting
    #    CONDITIONAL_CONFLICT, SUPPORTED, or REFUTED.
    if clamped_conf < confidence_threshold:
        return AbstentionDecision(
            verdict=VerdictState.INSUFFICIENT_ABSTAIN,
            confidence=clamped_conf,
            abstained=True,
            reason=(
                f"Model confidence {clamped_conf:.3f} below abstention threshold "
                f"{confidence_threshold:.3f}"
            ),
            blocking_flags=[],
        )

    # 2. Conflict preservation takes precedence when opposing grounded rules survive
    #    on the target predicate (or overall when no target is specified).
    if mimamsa_result is not None and mimamsa_result.has_conditional_conflict:
        conflict_matches = (
            mimamsa_result.has_conflict_on(target_pred)
            if target_pred is not None
            else True
        )
        if conflict_matches:
            return AbstentionDecision(
                verdict=VerdictState.CONDITIONAL_CONFLICT,
                confidence=clamped_conf,
                abstained=False,
                reason="Mimamsa/Syadvada preserved irreconcilable or disjoint-scope conflict",
                blocking_flags=[],
            )

    if nyaya_result is None:
        return AbstentionDecision(
            verdict=VerdictState.INSUFFICIENT_ABSTAIN,
            confidence=min(clamped_conf, 0.5),
            abstained=True,
            reason="No Z3 verification result provided",
            blocking_flags=[],
        )

    # 3. Check for blocking Hetvabhasa flags (any flag other than VIRUDDHA_CONTRADICTORY)
    blocking_flags: list[HetvabhasaFlag] = [
        flag
        for flag in nyaya_result.hetvabhasa_flags
        if flag != HetvabhasaFlag.VIRUDDHA_CONTRADICTORY
    ]
    if blocking_flags:
        return AbstentionDecision(
            verdict=VerdictState.INSUFFICIENT_ABSTAIN,
            confidence=min(clamped_conf, 0.5),
            abstained=True,
            reason=f"Blocked by Hetvabhasa flag(s): {[f.value for f in blocking_flags]}",
            blocking_flags=blocking_flags,
        )

    # 4. Check KB consistency
    if not nyaya_result.kb_consistent:
        return AbstentionDecision(
            verdict=VerdictState.INSUFFICIENT_ABSTAIN,
            confidence=min(clamped_conf, 0.5),
            abstained=True,
            reason="Unresolved knowledge base inconsistency in Z3",
            blocking_flags=[],
        )

    # 5. Viruddha / Z3 refutation => REFUTED
    if (
        HetvabhasaFlag.VIRUDDHA_CONTRADICTORY in nyaya_result.hetvabhasa_flags
        or nyaya_result.entails_negation
    ):
        return AbstentionDecision(
            verdict=VerdictState.REFUTED,
            confidence=clamped_conf,
            abstained=False,
            reason="Z3 proved Not(target) (VIRUDDHA_CONTRADICTORY)",
            blocking_flags=[],
        )

    # 6. Z3 entailment + Tarka counterfactual UNSAT => SUPPORTED
    if nyaya_result.entails_target and nyaya_result.tarka_counterfactual_refuted:
        return AbstentionDecision(
            verdict=VerdictState.SUPPORTED,
            confidence=clamped_conf,
            abstained=False,
            reason="Z3 proved target and Tarka counterfactual Not(target) is UNSAT",
            blocking_flags=[],
        )

    # 7. Neither target nor Not(target) entailed => INSUFFICIENT_ABSTAIN
    return AbstentionDecision(
        verdict=VerdictState.INSUFFICIENT_ABSTAIN,
        confidence=min(clamped_conf, 0.5),
        abstained=True,
        reason="Z3 could prove neither target nor Not(target)",
        blocking_flags=[],
    )

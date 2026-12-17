"""Deterministic Paninian two-pass state-transition & asiddha trace verifier.

Executes and audits formal rewrite systems following Panini's Ashtadhyayi
two-pass architecture (Sutra 8.2.1 `purvatrasiddham`):
  - Pass 1 (`PHASE_1`, Sapadasaptadhyayi 1.1-8.1): Rules are mutually visible.
    When multiple Phase-1 rules match, *utsarga-apavada* specificity (longer
    LHS pattern) takes precedence, breaking ties by `order_index`.
  - Pass 2 (`PHASE_2_LINEAR`, Tripadi 8.2-8.4): Executes strictly AFTER Pass 1
    in strictly increasing `order_index`. Every Phase-2 rule is *asiddha*
    (invisible) to all Phase-1 rules and all lower-index Phase-2 rules—neither
    a Phase-1 rule nor an earlier Phase-2 rule may fire after a higher-index
    Phase-2 rule has mutated the state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from tarka.schemas.epistemic import (
    PaniniPhase,
    PaniniRuleSpec,
    PaniniTraceStep,
    VerdictState,
)


class PaniniViolationType(StrEnum):
    """Deterministic Paninian trace/execution violations."""

    PHASE_MONOTONICITY_VIOLATION = "PHASE_MONOTONICITY_VIOLATION"
    ASIDDHA_ORDER_VIOLATION = "ASIDDHA_ORDER_VIOLATION"
    REWRITE_MISMATCH = "REWRITE_MISMATCH"
    FINAL_STATE_MISMATCH = "FINAL_STATE_MISMATCH"
    PHASE_LEAK_DETECTED = "PHASE_LEAK_DETECTED"
    UNGROUNDED_RULE_SPEC = "UNGROUNDED_RULE_SPEC"


def find_subsequence(state: list[str], pattern: list[str]) -> int:
    """Return the first start index where contiguous `pattern` matches `state`, or -1."""
    n, m = len(state), len(pattern)
    if m == 0 or m > n:
        return -1
    for i in range(n - m + 1):
        if state[i : i + m] == pattern:
            return i
    return -1


def apply_rule_once(state: list[str], rule: PaniniRuleSpec) -> list[str] | None:
    """Apply `rule` at its leftmost matching contiguous span; return new state or None."""
    idx = find_subsequence(state, rule.lhs)
    if idx < 0:
        return None
    return state[:idx] + list(rule.rhs) + state[idx + len(rule.lhs) :]


def execute_panini_two_pass(
    initial_state: list[str],
    rules: list[PaniniRuleSpec],
    *,
    max_phase1_steps: int = 32,
) -> tuple[list[str], list[PaniniTraceStep]]:
    """Deterministically execute two-pass Paninian derivation (Phase 1 -> linear Phase 2)."""
    state = list(initial_state)
    trace: list[PaniniTraceStep] = []

    phase1_rules = [r for r in rules if r.phase == PaniniPhase.PHASE_1]
    phase2_rules = sorted(
        (r for r in rules if r.phase == PaniniPhase.PHASE_2_LINEAR),
        key=lambda r: (r.order_index, r.rule_id),
    )

    # Pass 1 (Sapadasaptadhyayi): mutually visible, utsarga-apavada specificity (longer LHS first),
    # then ascending order_index; each rule fires at most once per identical state to prevent loops.
    fired_phase1_ids: set[str] = set()
    for _ in range(max_phase1_steps):
        matching = [
            r
            for r in phase1_rules
            if r.rule_id not in fired_phase1_ids and find_subsequence(state, r.lhs) >= 0
        ]
        if not matching:
            break
        # Utsarga-apavada: strictly longer LHS (more specific context) overrides general rule;
        # ties broken by ascending order_index.
        matching.sort(key=lambda r: (-len(r.lhs), r.order_index, r.rule_id))
        chosen = matching[0]
        next_state = apply_rule_once(state, chosen)
        if next_state is None or next_state == state:
            fired_phase1_ids.add(chosen.rule_id)
            continue
        trace.append(
            PaniniTraceStep(
                rule_id=chosen.rule_id,
                phase=chosen.phase,
                order_index=chosen.order_index,
                state_before=list(state),
                state_after=list(next_state),
            )
        )
        state = next_state
        fired_phase1_ids.add(chosen.rule_id)

    # Pass 2 (Tripadi): strictly linear increasing order_index with one-way asiddha masking
    for rule in phase2_rules:
        next_state = apply_rule_once(state, rule)
        if next_state is not None and next_state != state:
            trace.append(
                PaniniTraceStep(
                    rule_id=rule.rule_id,
                    phase=rule.phase,
                    order_index=rule.order_index,
                    state_before=list(state),
                    state_after=list(next_state),
                )
            )
            state = next_state

    return state, trace


def simulate_phase_leak(
    valid_final_state: list[str],
    rules: list[PaniniRuleSpec],
    valid_trace: list[PaniniTraceStep],
) -> tuple[list[str], str] | None:
    """Simulate a classic asiddha / phase-leak failure on `valid_final_state`.

    Checks two canonical LLM failure modes:
      1. `phase1_after_phase2`: A PHASE_1 rule improperly "sees" a PHASE_2_LINEAR mutation
         and fires after Pass 2 completes.
      2. `tripadi_out_of_order`: A lower-index PHASE_2_LINEAR rule improperly re-fires
         after a higher-index PHASE_2_LINEAR rule mutated the state.

    Returns `(leaked_state, leak_description)` if a leak is triggered, else `None`.
    """
    phase2_steps = [s for s in valid_trace if s.phase == PaniniPhase.PHASE_2_LINEAR]
    if not phase2_steps:
        return None
    max_p2_idx = max(s.order_index for s in phase2_steps)
    fired_ids = {s.rule_id for s in valid_trace}

    # Mode 1: PHASE_1 rule firing after PHASE_2_LINEAR (prioritize newly-unlocked unfired rules)
    p1_candidates = sorted(
        (r for r in rules if r.phase == PaniniPhase.PHASE_1),
        key=lambda x: (x.rule_id in fired_ids, x.order_index, x.rule_id),
    )
    for r in p1_candidates:
        leaked = apply_rule_once(valid_final_state, r)
        if leaked is not None and leaked != valid_final_state:
            return (
                leaked,
                f"PHASE_1 rule {r.rule_id} improperly saw PHASE_2 output (asiddha violation)",
            )

    # Mode 2: Earlier PHASE_2_LINEAR rule firing after higher-index PHASE_2_LINEAR rule
    p2_candidates = sorted(
        (r for r in rules if r.phase == PaniniPhase.PHASE_2_LINEAR and r.order_index < max_p2_idx),
        key=lambda x: (x.rule_id in fired_ids, x.order_index, x.rule_id),
    )
    for r in p2_candidates:
        leaked = apply_rule_once(valid_final_state, r)
        if leaked is not None and leaked != valid_final_state:
            return (
                leaked,
                f"PHASE_2 rule {r.rule_id} (order {r.order_index}) improperly fired after "
                f"order {max_p2_idx} (Tripadi linear order violation)",
            )

    return None


def audit_proposed_trace(
    trace: list[PaniniTraceStep],
    rules_by_id: dict[str, PaniniRuleSpec],
) -> list[tuple[PaniniViolationType, str]]:
    """Audit a proposed derivation trace for phase monotonicity, asiddha order, and rewrite soundness."""
    violations: list[tuple[PaniniViolationType, str]] = []
    entered_phase2 = False
    last_phase2_order: int | None = None

    for step in trace:
        if step.phase == PaniniPhase.PHASE_1 and entered_phase2:
            violations.append(
                (
                    PaniniViolationType.PHASE_MONOTONICITY_VIOLATION,
                    f"PHASE_1 rule {step.rule_id} applied after PHASE_2_LINEAR began",
                )
            )
        if step.phase == PaniniPhase.PHASE_2_LINEAR:
            entered_phase2 = True
            if last_phase2_order is not None and step.order_index <= last_phase2_order:
                violations.append(
                    (
                        PaniniViolationType.ASIDDHA_ORDER_VIOLATION,
                        f"PHASE_2 rule {step.rule_id} (order {step.order_index}) fired after "
                        f"order {last_phase2_order}",
                    )
                )
            last_phase2_order = step.order_index

        rule = rules_by_id.get(step.rule_id)
        if rule is not None:
            expected_after = apply_rule_once(step.state_before, rule)
            if expected_after != step.state_after:
                violations.append(
                    (
                        PaniniViolationType.REWRITE_MISMATCH,
                        f"Rule {step.rule_id} rewrite mismatch: expected {expected_after}, "
                        f"got {step.state_after}",
                    )
                )
    return violations


@dataclass(frozen=True)
class PaniniVerificationResult:
    """Deterministic verification outcome for a Panini-StateBench item."""

    verdict: VerdictState
    computed_final_state: list[str]
    candidate_final_state: list[str]
    exact_match: bool
    phase_leak_matched: bool
    executed_trace: list[PaniniTraceStep] = field(default_factory=list)
    violations: list[PaniniViolationType] = field(default_factory=list)
    details: list[str] = field(default_factory=list)


def verify_panini_execution(
    initial_state: list[str],
    rules: list[PaniniRuleSpec],
    candidate_final_state: list[str],
    *,
    proposed_trace: list[PaniniTraceStep] | None = None,
    ungrounded_rule_ids: list[str] | None = None,
) -> PaniniVerificationResult:
    """Deterministically verify whether `candidate_final_state` is the valid two-pass output."""
    if ungrounded_rule_ids:
        return PaniniVerificationResult(
            verdict=VerdictState.INSUFFICIENT_ABSTAIN,
            computed_final_state=[],
            candidate_final_state=list(candidate_final_state),
            exact_match=False,
            phase_leak_matched=False,
            violations=[PaniniViolationType.UNGROUNDED_RULE_SPEC],
            details=[f"Ungrounded rule spec(s): {ungrounded_rule_ids}"],
        )

    if not initial_state or not rules:
        return PaniniVerificationResult(
            verdict=VerdictState.INSUFFICIENT_ABSTAIN,
            computed_final_state=[],
            candidate_final_state=list(candidate_final_state),
            exact_match=False,
            phase_leak_matched=False,
            violations=[PaniniViolationType.UNGROUNDED_RULE_SPEC],
            details=["Missing initial_state or rules for deterministic verification"],
        )

    computed_final, executed_trace = execute_panini_two_pass(initial_state, rules)
    exact_match = computed_final == list(candidate_final_state)

    violations: list[PaniniViolationType] = []
    details: list[str] = []

    if proposed_trace:
        trace_issues = audit_proposed_trace(proposed_trace, {r.rule_id: r for r in rules})
        for v_type, msg in trace_issues:
            if v_type not in violations:
                violations.append(v_type)
            details.append(msg)

    phase_leak_matched = False
    if exact_match:
        return PaniniVerificationResult(
            verdict=VerdictState.SUPPORTED,
            computed_final_state=computed_final,
            candidate_final_state=list(candidate_final_state),
            exact_match=True,
            phase_leak_matched=False,
            executed_trace=executed_trace,
            violations=[],
            details=["Deterministic two-pass Paninian execution matches candidate_final_state"],
        )

    leak = simulate_phase_leak(computed_final, rules, executed_trace)
    if leak is not None and leak[0] == list(candidate_final_state):
        phase_leak_matched = True
        violations.append(PaniniViolationType.PHASE_LEAK_DETECTED)
        details.append(leak[1])

    violations.append(PaniniViolationType.FINAL_STATE_MISMATCH)
    details.append(
        f"Deterministic final state {' '.join(computed_final)} != candidate "
        f"{' '.join(candidate_final_state)}"
    )

    return PaniniVerificationResult(
        verdict=VerdictState.REFUTED,
        computed_final_state=computed_final,
        candidate_final_state=list(candidate_final_state),
        exact_match=False,
        phase_leak_matched=phase_leak_matched,
        executed_trace=executed_trace,
        violations=violations,
        details=details,
    )

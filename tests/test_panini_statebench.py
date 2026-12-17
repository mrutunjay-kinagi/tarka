"""Unit tests for Panini-StateBench: bijective de-lexicalization, Tripadi asiddha verifier, and zero leakage."""

from __future__ import annotations

from tarka.arms.runners import run_evaluation
from tarka.benchmarks.loaders import load_benchmark_suite
from tarka.benchmarks.panini_statebench import (
    ABSTRACT_TO_SLP1,
    SLP1_CORE_48,
    SLP1_TO_ABSTRACT,
    delexicalize_slp1,
    generate_panini_statebench,
    relexicalize_slp1,
)
from tarka.eval.metrics import compute_arm_metrics
from tarka.extractors.llm_client import MockLLMClient
from tarka.schemas.epistemic import (
    PaniniPhase,
    PaniniRuleSpec,
    PaniniStateExtraction,
    PaniniTraceStep,
    VerdictState,
)
from tarka.solvers.panini_verifier import (
    PaniniViolationType,
    audit_proposed_trace,
    execute_panini_two_pass,
    verify_panini_execution,
)


def test_bijective_delexicalization_roundtrip() -> None:
    assert len(SLP1_TO_ABSTRACT) == len(SLP1_CORE_48) == 48
    assert len(set(SLP1_TO_ABSTRACT.values())) == 48
    assert len(ABSTRACT_TO_SLP1) == 48

    samples = ["rAmaH", "vAkzu", "dogDi", "marudBiH", "vidvoBiH", "rAjaBiH", "manassu"]
    for word in samples:
        abstract = delexicalize_slp1(word)
        assert all(tok.startswith("S") and len(tok) == 3 for tok in abstract)
        assert relexicalize_slp1(abstract) == word


def test_panini_verifier_enforces_phase_monotonicity_and_asiddha_order() -> None:
    rules = [
        PaniniRuleSpec(
            rule_id="R_001", phase=PaniniPhase.PHASE_1, order_index=10, lhs=["S01"], rhs=["S02"]
        ),
        PaniniRuleSpec(
            rule_id="R_002",
            phase=PaniniPhase.PHASE_2_LINEAR,
            order_index=500,
            lhs=["S02"],
            rhs=["S03"],
        ),
        PaniniRuleSpec(
            rule_id="R_003",
            phase=PaniniPhase.PHASE_2_LINEAR,
            order_index=510,
            lhs=["S03"],
            rhs=["S04"],
        ),
        # Phase-1 asiddha trap matching ONLY the post-Phase-2 state S04
        PaniniRuleSpec(
            rule_id="R_004", phase=PaniniPhase.PHASE_1, order_index=20, lhs=["S04"], rhs=["S99"]
        ),
    ]

    final_state, trace = execute_panini_two_pass(["S01"], rules)
    assert final_state == ["S04"]
    assert [s.rule_id for s in trace] == ["R_001", "R_002", "R_003"]

    # Valid execution -> SUPPORTED
    res_ok = verify_panini_execution(["S01"], rules, ["S04"])
    assert res_ok.verdict == VerdictState.SUPPORTED
    assert res_ok.exact_match is True

    # Phase-leak candidate (R_004 fired after Phase 2) -> REFUTED + PHASE_LEAK_DETECTED
    res_leak = verify_panini_execution(["S01"], rules, ["S99"])
    assert res_leak.verdict == VerdictState.REFUTED
    assert res_leak.phase_leak_matched is True
    assert PaniniViolationType.PHASE_LEAK_DETECTED in res_leak.violations

    # Explicit trace audit catches both phase monotonicity and out-of-order Tripadi violations
    bad_trace = [
        PaniniTraceStep(
            rule_id="R_003",
            phase=PaniniPhase.PHASE_2_LINEAR,
            order_index=510,
            state_before=["S03"],
            state_after=["S04"],
        ),
        PaniniTraceStep(
            rule_id="R_002",
            phase=PaniniPhase.PHASE_2_LINEAR,
            order_index=500,
            state_before=["S02"],
            state_after=["S03"],
        ),
        PaniniTraceStep(
            rule_id="R_004",
            phase=PaniniPhase.PHASE_1,
            order_index=20,
            state_before=["S04"],
            state_after=["S99"],
        ),
    ]
    issues = [v for v, _ in audit_proposed_trace(bad_trace, {r.rule_id: r for r in rules})]
    assert PaniniViolationType.ASIDDHA_ORDER_VIOLATION in issues
    assert PaniniViolationType.PHASE_MONOTONICITY_VIOLATION in issues


def test_panini_statebench_50_items_zero_leakage_and_offline_arms() -> None:
    items = generate_panini_statebench(count=50)
    assert len(items) == 50

    n_valid = sum(1 for it in items if it.expected_verdict == VerdictState.SUPPORTED)
    n_probe = sum(1 for it in items if it.expected_verdict == VerdictState.REFUTED)
    assert n_valid == 25
    assert n_probe == 25

    forbidden_terms = (
        "panini",
        "tripadi",
        "sapadasaptadhyayi",
        "ashtadhyayi",
        "sanskrit",
        "vidyut",
        "asiddha",
        "8.2.",
        "8.3.",
        "8.4.",
    )
    for it in items:
        combined = (it.claim + " " + " ".join(it.sources.values())).lower()
        for term in forbidden_terms:
            assert term not in combined, f"Memorization leak {term!r} found in {it.id}"
        ext = PaniniStateExtraction.model_validate_json(str(it.metadata["panini_gold_json"]))
        res = verify_panini_execution(ext.initial_state, ext.rules, ext.candidate_final_state)
        assert res.verdict == it.expected_verdict
        if it.is_probe:
            assert res.phase_leak_matched is True

    # End-to-end loader & offline MockLLMClient smoke check across arms
    loaded = load_benchmark_suite("panini", limit=10, allow_remote=False)
    assert len(loaded) == 10
    results = run_evaluation(
        loaded,
        MockLLMClient(),
        arm_names=["arm1_cot", "arm2_generic_graph", "arm5_tarka"],
    )
    m5 = compute_arm_metrics("arm5_tarka", results["arm5_tarka"])
    m1 = compute_arm_metrics("arm1_cot", results["arm1_cot"])
    assert m5.accuracy == 1.0
    assert m5.probe_control_confusion_gap == 0.0
    assert m5.accuracy > m1.accuracy
